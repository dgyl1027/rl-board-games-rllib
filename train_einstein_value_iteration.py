import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import ray

from einstein_env import EinsteinEnv
from train_einstein import (
    ENV_CONFIG,
    HISTORY_POLICY_IDS,
    SETUP_MODES,
    TRAIN_POLICY_ID,
    apply_setup_mode,
    build_ppo_config,
    checkpoint_result_path,
    clone_obs,
    evaluate_against_heuristic,
    evaluate_against_minimax,
    evaluate_against_random,
    heuristic_action,
    legal_actions_from_obs,
    minimax_action,
    model_action,
    random_action,
    sync_algorithm_weights,
    write_csv,
)


torch = __import__("torch")


ROLLIN_POLICIES = ("model", "mixed", "heuristic", "minimax", "random")
OPPONENT_RESPONSE_POLICIES = ("minimax", "value_min")


def terminal_score(env, target_player):
    if env.winner == target_player:
        return 1.0
    if env.winner is None:
        return 0.0
    return -1.0


def state_heuristic_score(env, target_player):
    opponent = "player_1" if target_player == "player_2" else "player_2"
    own = env.positions[target_player]
    opp = env.positions[opponent]

    if not own:
        return -1.0
    if not opp:
        return 1.0

    own_min_dist = min(env._goal_distance(target_player, pos) for pos in own.values())
    opp_min_dist = min(env._goal_distance(opponent, pos) for pos in opp.values())
    material = (len(own) - len(opp)) / 6.0
    race = (opp_min_dist - own_min_dist) / 4.0
    return float(np.clip(0.35 * material + 0.45 * race, -0.8, 0.8))


def set_forced_dice(env, dice_value):
    env.current_dice = int(dice_value)
    env.current_candidates = env._get_candidate_pieces(
        env.current_player,
        env.current_dice,
    )


def choose_rollin_action(algo, obs, rng, policy_name, minimax_level=1):
    legal = legal_actions_from_obs(obs)
    if not legal:
        return 0

    phase = int(np.asarray(obs.get("phase", [1])).reshape(-1)[0])
    if phase == 0:
        return int(rng.choice(legal))

    if policy_name == "random":
        return int(random_action(obs))
    if policy_name == "heuristic":
        return int(heuristic_action(obs))
    if policy_name == "minimax":
        action = int(minimax_action(obs, level=minimax_level))
        return action if action in legal else int(legal[0])
    if policy_name == "model":
        try:
            action = int(model_action(algo, obs))
        except Exception:
            action = int(heuristic_action(obs))
        return action if action in legal else int(heuristic_action(obs))

    p = rng.random()
    if p < 0.55:
        return choose_rollin_action(algo, obs, rng, "model", minimax_level)
    if p < 0.75:
        return choose_rollin_action(algo, obs, rng, "heuristic", minimax_level)
    if p < 0.92:
        return choose_rollin_action(algo, obs, rng, "minimax", minimax_level)
    return choose_rollin_action(algo, obs, rng, "random", minimax_level)


def model_values(algo, obs_list):
    if not obs_list:
        return []

    policy = algo.get_policy(TRAIN_POLICY_ID)
    model = policy.model
    device = next(model.parameters()).device
    model.eval()

    keys = ("board", "dice", "candidates", "action_mask", "phase", "setup_piece")
    obs_batch = {}
    for key in keys:
        arr = np.stack([obs[key] for obs in obs_list])
        dtype = torch.float32 if key == "action_mask" else torch.long
        obs_batch[key] = torch.as_tensor(arr, dtype=dtype, device=device)

    with torch.no_grad():
        model({"obs": obs_batch}, [], None)
        values = model.value_function().detach().cpu().numpy()
    return [float(np.clip(value, -1.0, 1.0)) for value in values]


def leaf_value(algo, env, target_player, model_leaf_weight):
    if env.done:
        return terminal_score(env, target_player)
    if env.current_player != target_player:
        return state_heuristic_score(env, target_player)

    obs = env._get_obs(target_player)
    legal = legal_actions_from_obs(obs)
    if not legal:
        return -1.0

    net_value = model_values(algo, [obs])[0]
    heuristic_value = state_heuristic_score(env, target_player)
    return float(
        np.clip(
            model_leaf_weight * net_value
            + (1.0 - model_leaf_weight) * heuristic_value,
            -1.0,
            1.0,
        )
    )


def average_target_chance_value(algo, env, target_player, model_leaf_weight):
    if env.done:
        return terminal_score(env, target_player)
    if env.current_player != target_player:
        return state_heuristic_score(env, target_player)

    obs_list = []
    envs_for_heuristic = []
    terminal_values = []
    for dice_value in range(1, 7):
        leaf_env = copy.deepcopy(env)
        set_forced_dice(leaf_env, dice_value)
        obs = leaf_env._get_obs(target_player)
        legal = legal_actions_from_obs(obs)
        if not legal:
            terminal_values.append(-1.0)
            continue
        obs_list.append(obs)
        envs_for_heuristic.append(leaf_env)

    values = terminal_values[:]
    net_values = model_values(algo, obs_list)
    for net_value, leaf_env in zip(net_values, envs_for_heuristic):
        heuristic_value = state_heuristic_score(leaf_env, target_player)
        values.append(
            float(
                np.clip(
                    model_leaf_weight * net_value
                    + (1.0 - model_leaf_weight) * heuristic_value,
                    -1.0,
                    1.0,
                )
            )
        )

    return float(np.mean(values)) if values else -1.0


def value_min_response_action(
    algo,
    env_after_action,
    opponent,
    target_player,
    model_leaf_weight,
):
    obs = env_after_action._get_obs(opponent)
    legal = legal_actions_from_obs(obs)
    if not legal:
        return 0

    best_action = int(legal[0])
    best_value_for_opponent = -float("inf")
    for action in legal:
        response_env = copy.deepcopy(env_after_action)
        _, _, terminateds, truncateds, _ = response_env.step({opponent: int(action)})
        done = terminateds["__all__"] or truncateds["__all__"]
        if done:
            target_value = terminal_score(response_env, target_player)
        else:
            target_value = average_target_chance_value(
                algo,
                response_env,
                target_player,
                model_leaf_weight,
            )
        opponent_value = -target_value
        if opponent_value > best_value_for_opponent:
            best_value_for_opponent = opponent_value
            best_action = int(action)
    return best_action


def evaluate_forced_action_q(
    root_env,
    forced_action,
    target_player,
    algo,
    opponent_level,
    opponent_response_policy,
    model_leaf_weight,
):
    env_after_action = copy.deepcopy(root_env)
    _, _, terminateds, truncateds, _ = env_after_action.step(
        {target_player: int(forced_action)}
    )
    done = terminateds["__all__"] or truncateds["__all__"]
    if done:
        return terminal_score(env_after_action, target_player)

    opponent = env_after_action.current_player
    if opponent == target_player:
        return average_target_chance_value(
            algo,
            env_after_action,
            target_player,
            model_leaf_weight,
        )

    chance_values = []
    for dice_value in range(1, 7):
        opp_env = copy.deepcopy(env_after_action)
        set_forced_dice(opp_env, dice_value)
        opp_obs = opp_env._get_obs(opponent)
        legal = legal_actions_from_obs(opp_obs)
        if not legal:
            chance_values.append(1.0)
            continue

        if opponent_response_policy == "value_min":
            response_action = value_min_response_action(
                algo,
                opp_env,
                opponent,
                target_player,
                model_leaf_weight,
            )
        else:
            response_action = int(minimax_action(opp_obs, level=opponent_level))
            if response_action not in legal:
                response_action = int(legal[0])

        _, _, terminateds, truncateds, _ = opp_env.step({opponent: response_action})
        done = terminateds["__all__"] or truncateds["__all__"]
        if done:
            chance_values.append(terminal_score(opp_env, target_player))
        else:
            chance_values.append(
                average_target_chance_value(
                    algo,
                    opp_env,
                    target_player,
                    model_leaf_weight,
                )
            )

    return float(np.mean(chance_values)) if chance_values else -1.0


def q_values_to_policy_target(q_values, legal, temperature):
    target = np.zeros(6, dtype=np.float32)
    legal_q = np.asarray([q_values[action] for action in legal], dtype=np.float32)
    if len(legal_q) == 0:
        return target
    if temperature <= 0.0:
        target[int(legal[int(np.argmax(legal_q))])] = 1.0
        return target

    logits = (legal_q - np.max(legal_q)) / max(temperature, 1e-6)
    probs = np.exp(logits)
    probs /= probs.sum()
    for action, prob in zip(legal, probs):
        target[int(action)] = float(prob)
    return target


def collect_rollin_states(
    algo,
    max_states,
    rollin_episodes,
    rng,
    rollin_policy,
    rollin_minimax_level,
    sample_prob,
):
    states = []
    episodes = 0

    while len(states) < max_states and episodes < rollin_episodes:
        env = EinsteinEnv(ENV_CONFIG)
        obs, _ = env.reset(seed=rng.randint(0, 2**31 - 1))
        episode_states = []
        done = False

        while not done:
            player = env.current_player
            current_obs = obs.get(player)
            if current_obs is None:
                current_obs = env._get_obs(player)

            phase = int(np.asarray(current_obs.get("phase", [1])).reshape(-1)[0])
            legal = legal_actions_from_obs(current_obs)
            if (
                phase == 1
                and legal
                and len(states) + len(episode_states) < max_states
                and rng.random() < sample_prob
            ):
                episode_states.append(
                    {
                        "env": copy.deepcopy(env),
                        "player": player,
                        "obs": clone_obs(current_obs),
                    }
                )

            action = choose_rollin_action(
                algo,
                current_obs,
                rng,
                rollin_policy,
                minimax_level=rollin_minimax_level,
            )
            obs, _, terminateds, truncateds, _ = env.step({player: action})
            done = terminateds["__all__"] or truncateds["__all__"]

        for item in episode_states:
            if env.winner is None:
                outcome = 0.0
            elif env.winner == item["player"]:
                outcome = 1.0
            else:
                outcome = -1.0
            item["episode_outcome"] = outcome
            states.append(item)
            if len(states) >= max_states:
                break

        episodes += 1

    return states, episodes


def collect_value_iteration_dataset(
    algo,
    states_per_cycle,
    rollin_episodes,
    rollin_policy,
    rollin_minimax_level,
    sample_prob,
    opponent_level,
    opponent_response_policy,
    model_leaf_weight,
    outcome_value_weight,
    policy_temperature,
    seed,
    progress_every,
):
    rng = random.Random(seed)
    states, episodes = collect_rollin_states(
        algo=algo,
        max_states=states_per_cycle,
        rollin_episodes=rollin_episodes,
        rng=rng,
        rollin_policy=rollin_policy,
        rollin_minimax_level=rollin_minimax_level,
        sample_prob=sample_prob,
    )

    samples = []
    started_at = time.time()
    for idx, item in enumerate(states, start=1):
        root_env = item["env"]
        target_player = item["player"]
        obs = root_env._get_obs(target_player)
        legal = legal_actions_from_obs(obs)
        q_values = np.full(6, -1.0, dtype=np.float32)

        for action in legal:
            q_values[action] = evaluate_forced_action_q(
                root_env=root_env,
                forced_action=action,
                target_player=target_player,
                algo=algo,
                opponent_level=opponent_level,
                opponent_response_policy=opponent_response_policy,
                model_leaf_weight=model_leaf_weight,
            )

        best_action = int(max(legal, key=lambda action: q_values[action]))
        search_value = float(q_values[best_action])
        outcome = float(item.get("episode_outcome", 0.0))
        value_target = float(
            np.clip(
                (1.0 - outcome_value_weight) * search_value
                + outcome_value_weight * outcome,
                -1.0,
                1.0,
            )
        )
        policy_target = q_values_to_policy_target(
            q_values,
            legal,
            policy_temperature,
        )

        samples.append(
            {
                "obs": clone_obs(obs),
                "action": best_action,
                "value": value_target,
                "search_value": search_value,
                "episode_outcome": outcome,
                "policy_target": policy_target,
                "q_values": q_values,
                "legal_count": len(legal),
            }
        )

        if progress_every > 0 and (
            idx % progress_every == 0 or idx == len(states)
        ):
            elapsed = time.time() - started_at
            print(
                "[value_collect] "
                f"states={idx}/{len(states)} | episodes={episodes} | "
                f"mean_value={np.mean([s['value'] for s in samples]):.3f} | "
                f"elapsed={elapsed / 60:.1f}min",
                flush=True,
            )

    return samples


def samples_to_torch_batch(samples, indices, device):
    keys = ("board", "dice", "candidates", "action_mask", "phase", "setup_piece")
    obs_batch = {}
    for key in keys:
        arr = np.stack([samples[i]["obs"][key] for i in indices])
        dtype = torch.float32 if key == "action_mask" else torch.long
        obs_batch[key] = torch.as_tensor(arr, dtype=dtype, device=device)

    actions = torch.as_tensor(
        [samples[i]["action"] for i in indices],
        dtype=torch.long,
        device=device,
    )
    values = torch.as_tensor(
        [samples[i]["value"] for i in indices],
        dtype=torch.float32,
        device=device,
    )
    policy_targets = torch.as_tensor(
        np.stack([samples[i]["policy_target"] for i in indices]),
        dtype=torch.float32,
        device=device,
    )
    return obs_batch, actions, values, policy_targets


def evaluate_supervised_dataset(model, samples, indices, batch_size, device, value_loss_coeff):
    if len(indices) == 0:
        return {
            "loss": None,
            "policy_loss": None,
            "value_loss": None,
            "hard_action_acc": None,
        }

    model.eval()
    totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
    correct = 0
    seen = 0
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            obs_batch, actions, values, targets = samples_to_torch_batch(
                samples,
                batch_indices,
                device,
            )
            logits, _ = model({"obs": obs_batch}, [], None)
            log_probs = torch.nn.functional.log_softmax(logits, dim=1)
            policy_loss = -(targets * log_probs).sum(dim=1).mean()
            value_pred = model.value_function()
            value_loss = torch.nn.functional.mse_loss(value_pred, values)
            loss = policy_loss + value_loss_coeff * value_loss

            batch_n = len(batch_indices)
            totals["loss"] += float(loss.item()) * batch_n
            totals["policy_loss"] += float(policy_loss.item()) * batch_n
            totals["value_loss"] += float(value_loss.item()) * batch_n
            correct += int((logits.argmax(dim=1) == actions).sum().item())
            seen += batch_n

    return {
        "loss": totals["loss"] / seen,
        "policy_loss": totals["policy_loss"] / seen,
        "value_loss": totals["value_loss"] / seen,
        "hard_action_acc": correct / seen,
    }


def train_on_value_dataset(
    algo,
    samples,
    epochs,
    batch_size,
    lr,
    value_loss_coeff,
    grad_clip,
    seed,
    phase_name,
):
    if not samples:
        return []

    policy = algo.get_policy(TRAIN_POLICY_ID)
    model = policy.model
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    rng = np.random.default_rng(seed)
    indices = np.arange(len(samples))
    rng.shuffle(indices)
    val_size = max(1, int(0.15 * len(indices))) if len(indices) >= 20 else 0
    val_indices = indices[:val_size]
    train_indices = indices[val_size:] if val_size > 0 else indices

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_indices)
        totals = {
            "loss": 0.0,
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "hard_action_acc": 0.0,
            "target_entropy": 0.0,
        }
        seen = 0

        for start in range(0, len(train_indices), batch_size):
            batch_indices = train_indices[start : start + batch_size]
            obs_batch, actions, values, targets = samples_to_torch_batch(
                samples,
                batch_indices,
                device,
            )
            logits, _ = model({"obs": obs_batch}, [], None)
            log_probs = torch.nn.functional.log_softmax(logits, dim=1)
            policy_loss = -(targets * log_probs).sum(dim=1).mean()
            value_pred = model.value_function()
            value_loss = torch.nn.functional.mse_loss(value_pred, values)
            loss = policy_loss + value_loss_coeff * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            batch_n = len(batch_indices)
            totals["loss"] += float(loss.item()) * batch_n
            totals["policy_loss"] += float(policy_loss.item()) * batch_n
            totals["value_loss"] += float(value_loss.item()) * batch_n
            totals["hard_action_acc"] += (
                float((logits.argmax(dim=1) == actions).float().mean().item())
                * batch_n
            )
            target_entropy = -(targets * torch.log(targets.clamp_min(1e-8))).sum(dim=1)
            totals["target_entropy"] += float(target_entropy.mean().item()) * batch_n
            seen += batch_n

        val_metrics = evaluate_supervised_dataset(
            model,
            samples,
            val_indices,
            batch_size,
            device,
            value_loss_coeff,
        )
        row = {
            "phase": phase_name,
            "epoch": epoch,
            "examples": len(samples),
            "train_examples": len(train_indices),
            "val_examples": len(val_indices),
            "train_loss": totals["loss"] / seen,
            "train_policy_loss": totals["policy_loss"] / seen,
            "train_value_loss": totals["value_loss"] / seen,
            "train_hard_action_acc": totals["hard_action_acc"] / seen,
            "train_target_entropy": totals["target_entropy"] / seen,
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        print(
            f"[value_train:{phase_name}:{epoch:02d}] "
            f"loss={row['train_loss']:.4f} | "
            f"acc={row['train_hard_action_acc']:.3f} | "
            f"val_acc={row.get('val_hard_action_acc')}",
            flush=True,
        )

    sync_algorithm_weights(algo, [TRAIN_POLICY_ID])
    return history


def sample_summary(samples, cycle):
    if not samples:
        return {"cycle": cycle, "examples": 0}

    margins = []
    for sample in samples:
        legal = np.flatnonzero(np.asarray(sample["obs"]["action_mask"]) > 0)
        legal_q = np.asarray([sample["q_values"][action] for action in legal])
        if len(legal_q) >= 2:
            sorted_q = np.sort(legal_q)
            margins.append(float(sorted_q[-1] - sorted_q[-2]))
        else:
            margins.append(0.0)

    return {
        "cycle": cycle,
        "examples": len(samples),
        "mean_value_target": float(np.mean([s["value"] for s in samples])),
        "mean_search_value": float(np.mean([s["search_value"] for s in samples])),
        "mean_episode_outcome": float(np.mean([s["episode_outcome"] for s in samples])),
        "min_value_target": float(np.min([s["value"] for s in samples])),
        "max_value_target": float(np.max([s["value"] for s in samples])),
        "mean_legal_count": float(np.mean([s["legal_count"] for s in samples])),
        "mean_top2_margin": float(np.mean(margins)),
    }


def eval_row(phase, checkpoint_path, stats):
    return {
        "phase": phase,
        "checkpoint_path": checkpoint_path,
        "win_rate": stats.get("win_rate"),
        "non_loss_rate": stats.get("non_loss_rate"),
        "first_win_rate": stats.get("first_win_rate"),
        "second_win_rate": stats.get("second_win_rate"),
        "worst_role_win_rate": stats.get("worst_role_win_rate"),
        "worst_role_non_loss_rate": stats.get("worst_role_non_loss_rate"),
        "avg_steps": stats.get("avg_steps"),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Value-guided Expert Iteration for Einstein."
    )
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--states-per-cycle", type=int, default=500)
    parser.add_argument("--rollin-episodes", type=int, default=300)
    parser.add_argument("--sample-prob", type=float, default=0.55)
    parser.add_argument("--train-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=7e-5)
    parser.add_argument("--value-loss-coeff", type=float, default=0.6)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--policy-temperature", type=float, default=0.18)
    parser.add_argument("--model-leaf-weight", type=float, default=0.75)
    parser.add_argument(
        "--model-leaf-weight-start",
        type=float,
        default=None,
        help="Optional first-cycle leaf value network weight; linearly annealed to --model-leaf-weight-end.",
    )
    parser.add_argument(
        "--model-leaf-weight-end",
        type=float,
        default=None,
        help="Optional final-cycle leaf value network weight for scratch training.",
    )
    parser.add_argument("--outcome-value-weight", type=float, default=0.25)
    parser.add_argument("--opponent-level", type=int, default=2)
    parser.add_argument("--rollin-minimax-level", type=int, default=1)
    parser.add_argument(
        "--rollin-policy",
        choices=ROLLIN_POLICIES,
        default="mixed",
    )
    parser.add_argument(
        "--opponent-response-policy",
        choices=OPPONENT_RESPONSE_POLICIES,
        default="minimax",
    )
    parser.add_argument("--periodic-eval-games", type=int, default=300)
    parser.add_argument("--final-eval-games", type=int, default=1200)
    parser.add_argument("--num-env-runners", type=int, default=0)
    parser.add_argument("--num-gpus", type=float, default=1)
    parser.add_argument(
        "--setup-mode",
        choices=SETUP_MODES,
        default="learned",
    )
    parser.add_argument("--seed", type=int, default=9301)
    parser.add_argument("--restore-checkpoint", default=None)
    parser.add_argument(
        "--checkpoint-root",
        default="./checkpoints_einstein_value_iteration",
    )
    parser.add_argument(
        "--output-dir",
        default="./notebook_outputs/einstein_value_iteration",
    )
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def main():
    args = parse_args()
    apply_setup_mode(args.setup_mode)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    checkpoint_root = Path(args.checkpoint_root).absolute()
    output_dir = Path(args.output_dir).absolute()
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_csv = output_dir / "value_train_history.csv"
    target_csv = output_dir / "target_summary.csv"
    eval_csv = output_dir / "eval_history.csv"
    final_json = output_dir / "final_stats.json"

    print("========================================")
    print("Value-guided Expert Iteration for Einstein")
    print(f"GPU count: {torch.cuda.device_count()} | CUDA: {torch.cuda.is_available()}")
    print(f"setup_mode: {args.setup_mode} | env_config: {ENV_CONFIG}")
    print(f"output_dir: {output_dir}")
    print(f"checkpoint_root: {checkpoint_root}")
    print("========================================")

    ray.init(ignore_reinit_error=True, include_dashboard=False)
    config = build_ppo_config(
        num_env_runners=args.num_env_runners,
        num_gpus=args.num_gpus,
        model_arch="rescnn",
        minimax_train_level=args.opponent_level,
        opponent_scheme="mixed",
        seed=args.seed,
    )

    algo = config.build_algo()
    if args.restore_checkpoint:
        print(f"Restoring checkpoint: {args.restore_checkpoint}", flush=True)
        algo.restore(args.restore_checkpoint)

    main_weights = algo.get_policy(TRAIN_POLICY_ID).get_weights()
    algo.set_weights({pid: main_weights for pid in HISTORY_POLICY_IDS})

    train_history = []
    target_summaries = []
    eval_history = []
    best_checkpoint = None
    best_score = -1.0
    final_checkpoint = None

    try:
        for cycle in range(1, args.cycles + 1):
            print(f"\n===== Value iteration cycle {cycle}/{args.cycles} =====", flush=True)
            cycle_model_leaf_weight = args.model_leaf_weight
            if (
                args.model_leaf_weight_start is not None
                and args.model_leaf_weight_end is not None
            ):
                if args.cycles <= 1:
                    progress = 0.0
                else:
                    progress = (cycle - 1) / float(args.cycles - 1)
                cycle_model_leaf_weight = (
                    args.model_leaf_weight_start
                    + progress
                    * (args.model_leaf_weight_end - args.model_leaf_weight_start)
                )
            print(
                f"cycle_model_leaf_weight={cycle_model_leaf_weight:.3f}",
                flush=True,
            )
            samples = collect_value_iteration_dataset(
                algo=algo,
                states_per_cycle=args.states_per_cycle,
                rollin_episodes=args.rollin_episodes,
                rollin_policy=args.rollin_policy,
                rollin_minimax_level=args.rollin_minimax_level,
                sample_prob=args.sample_prob,
                opponent_level=args.opponent_level,
                opponent_response_policy=args.opponent_response_policy,
                model_leaf_weight=cycle_model_leaf_weight,
                outcome_value_weight=args.outcome_value_weight,
                policy_temperature=args.policy_temperature,
                seed=args.seed + cycle * 1000,
                progress_every=args.progress_every,
            )
            summary = sample_summary(samples, cycle)
            target_summaries.append(summary)
            write_csv(target_csv, target_summaries)
            print(f"[target_summary] {summary}", flush=True)

            history = train_on_value_dataset(
                algo=algo,
                samples=samples,
                epochs=args.train_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                value_loss_coeff=args.value_loss_coeff,
                grad_clip=args.grad_clip,
                seed=args.seed + cycle * 2000,
                phase_name=f"cycle_{cycle}",
            )
            train_history.extend(history)
            write_csv(train_csv, train_history)

            ckpt_dir = checkpoint_root / f"cycle_{cycle:02d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt = checkpoint_result_path(algo.save(str(ckpt_dir)))
            stats = evaluate_against_minimax(
                algo,
                num_games=args.periodic_eval_games,
                level=args.opponent_level,
            )
            eval_history.append(eval_row(f"cycle_{cycle}", ckpt, stats))
            write_csv(eval_csv, eval_history)

            score = stats["win_rate"]
            if score > best_score:
                best_score = score
                best_checkpoint = ckpt
                print(f"New best minimax win_rate={best_score:.3f}: {best_checkpoint}", flush=True)

        final_dir = checkpoint_root / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        final_checkpoint = checkpoint_result_path(algo.save(str(final_dir)))
        if best_checkpoint is None:
            best_checkpoint = final_checkpoint

        eval_algo = algo
        if best_checkpoint != final_checkpoint:
            algo.stop()
            eval_algo = config.build_algo()
            eval_algo.restore(best_checkpoint)

        final_random = evaluate_against_random(
            eval_algo,
            num_games=args.final_eval_games,
        )
        final_heuristic = evaluate_against_heuristic(
            eval_algo,
            num_games=args.final_eval_games,
        )
        final_minimax = evaluate_against_minimax(
            eval_algo,
            num_games=args.final_eval_games,
            level=args.opponent_level,
        )

        with open(final_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "args": vars(args),
                    "env_config": ENV_CONFIG,
                    "final_checkpoint": final_checkpoint,
                    "best_checkpoint": best_checkpoint,
                    "best_periodic_minimax_win_rate": best_score,
                    "final_stats": {
                        "random_player": final_random,
                        "heuristic_player": final_heuristic,
                        "expectiminimax_player": final_minimax,
                    },
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"final_stats: {final_json}", flush=True)

        if eval_algo is not algo:
            eval_algo.stop()
    finally:
        try:
            algo.stop()
        except Exception:
            pass
        ray.shutdown()


if __name__ == "__main__":
    main()
