import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import ray

from train_einstein import (
    ENV_CONFIG,
    HEURISTIC_POLICY_ID,
    HISTORY_POLICY_IDS,
    MINIMAX_POLICY_ID,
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
    training_record,
    write_csv,
)
from einstein_env import EinsteinEnv


torch = __import__("torch")


ROLLOUT_POLICIES = ("mixed", "model", "heuristic", "minimax", "random")
OPPONENT_SCHEMES = ("mixed", "minimax_heavy", "minimax_only")


def choose_policy_action(algo, obs, rng, policy_name, minimax_level=2):
    phase = int(np.asarray(obs.get("phase", [1])).reshape(-1)[0])
    legal = legal_actions_from_obs(obs)
    if not legal:
        return 0
    if phase == 0:
        return int(rng.choice(legal))

    if policy_name == "random":
        return int(random_action(obs))
    if policy_name == "heuristic":
        return int(heuristic_action(obs))
    if policy_name == "minimax":
        return int(minimax_action(obs, level=minimax_level))
    if policy_name == "model":
        try:
            action = int(model_action(algo, obs))
        except Exception:
            action = int(heuristic_action(obs))
        return action if action in legal else int(heuristic_action(obs))

    # Mixed roll-in keeps the dataset broad: mostly current model, with
    # heuristic/minimax/random perturbations to avoid narrow state coverage.
    p = rng.random()
    if p < 0.45:
        return choose_policy_action(algo, obs, rng, "model", minimax_level)
    if p < 0.70:
        return choose_policy_action(algo, obs, rng, "heuristic", minimax_level)
    if p < 0.90:
        return choose_policy_action(algo, obs, rng, "minimax", minimax_level)
    return choose_policy_action(algo, obs, rng, "random", minimax_level)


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


def rollout_after_forced_action(
    root_env,
    forced_action,
    target_player,
    algo,
    rng,
    opponent_level,
    own_rollout_policy,
    max_rollout_steps,
):
    env = copy.deepcopy(root_env)
    if env.current_player != target_player:
        return -1.0

    obs, rewards, terminateds, truncateds, infos = env.step(
        {target_player: int(forced_action)}
    )
    done = terminateds["__all__"] or truncateds["__all__"]
    if done:
        return terminal_score(env, target_player)

    rollout_steps = 0
    while not done and rollout_steps < max_rollout_steps:
        player = env.current_player
        current_obs = obs.get(player)
        if current_obs is None:
            current_obs = env._get_obs(player)

        if player == target_player:
            action = choose_policy_action(
                algo,
                current_obs,
                rng,
                own_rollout_policy,
                minimax_level=opponent_level,
            )
        else:
            action = minimax_action(current_obs, level=opponent_level)

        obs, rewards, terminateds, truncateds, infos = env.step({player: action})
        done = terminateds["__all__"] or truncateds["__all__"]
        rollout_steps += 1

    if done:
        return terminal_score(env, target_player)
    return state_heuristic_score(env, target_player)


def evaluate_action_values(
    root_env,
    target_player,
    algo,
    rng,
    opponent_level,
    own_rollout_policy,
    rollouts_per_action,
    max_rollout_steps,
):
    obs = root_env._get_obs(target_player)
    legal = legal_actions_from_obs(obs)
    q_values = np.full(6, -1.0, dtype=np.float32)

    for action in legal:
        returns = []
        for _ in range(rollouts_per_action):
            rollout_seed = rng.randint(0, 2**31 - 1)
            random.seed(rollout_seed)
            np.random.seed(rollout_seed % (2**32 - 1))
            score = rollout_after_forced_action(
                root_env=root_env,
                forced_action=action,
                target_player=target_player,
                algo=algo,
                rng=rng,
                opponent_level=opponent_level,
                own_rollout_policy=own_rollout_policy,
                max_rollout_steps=max_rollout_steps,
            )
            returns.append(score)
        q_values[action] = float(np.mean(returns))

    best_action = int(max(legal, key=lambda action: q_values[action]))
    return obs, legal, q_values, best_action


def q_values_to_policy_target(q_values, legal, temperature):
    target = np.zeros(6, dtype=np.float32)
    legal_q = np.asarray([q_values[action] for action in legal], dtype=np.float32)
    if temperature <= 0.0:
        target[int(legal[int(np.argmax(legal_q))])] = 1.0
        return target

    logits = (legal_q - np.max(legal_q)) / max(temperature, 1e-6)
    probs = np.exp(logits)
    probs /= probs.sum()
    for action, prob in zip(legal, probs):
        target[int(action)] = float(prob)
    return target


def collect_search_states(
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
        env_seed = rng.randint(0, 2**31 - 1)
        obs, _ = env.reset(seed=env_seed)
        done = False

        while not done and len(states) < max_states:
            player = env.current_player
            current_obs = obs.get(player)
            if current_obs is None:
                current_obs = env._get_obs(player)

            phase = int(np.asarray(current_obs.get("phase", [1])).reshape(-1)[0])
            legal = legal_actions_from_obs(current_obs)
            if phase == 1 and legal and rng.random() < sample_prob:
                states.append(
                    {
                        "env": copy.deepcopy(env),
                        "player": player,
                        "obs": clone_obs(current_obs),
                    }
                )

            action = choose_policy_action(
                algo,
                current_obs,
                rng,
                rollin_policy,
                minimax_level=rollin_minimax_level,
            )
            obs, rewards, terminateds, truncateds, infos = env.step({player: action})
            done = terminateds["__all__"] or truncateds["__all__"]

        episodes += 1

    return states, episodes


def collect_search_dataset(
    algo,
    states_per_round,
    rollin_episodes,
    rollouts_per_action,
    opponent_level,
    own_rollout_policy,
    rollin_policy,
    rollin_minimax_level,
    max_rollout_steps,
    policy_temperature,
    sample_prob,
    seed,
    progress_every,
):
    rng = random.Random(seed)
    states, episodes = collect_search_states(
        algo=algo,
        max_states=states_per_round,
        rollin_episodes=rollin_episodes,
        rng=rng,
        rollin_policy=rollin_policy,
        rollin_minimax_level=rollin_minimax_level,
        sample_prob=sample_prob,
    )

    started_at = time.time()
    samples = []
    for idx, item in enumerate(states, start=1):
        obs, legal, q_values, best_action = evaluate_action_values(
            root_env=item["env"],
            target_player=item["player"],
            algo=algo,
            rng=rng,
            opponent_level=opponent_level,
            own_rollout_policy=own_rollout_policy,
            rollouts_per_action=rollouts_per_action,
            max_rollout_steps=max_rollout_steps,
        )
        policy_target = q_values_to_policy_target(q_values, legal, policy_temperature)
        best_value = float(q_values[best_action])
        samples.append(
            {
                "obs": clone_obs(obs),
                "action": best_action,
                "value": best_value,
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
                "[search_collect] "
                f"states={idx}/{len(states)} | "
                f"episodes={episodes} | "
                f"avg_legal={np.mean([s['legal_count'] for s in samples]):.2f} | "
                f"elapsed={elapsed / 60:.1f}min",
                flush=True,
            )

    return samples


def search_samples_to_torch_batch(samples, indices, device):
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


def train_on_search_dataset(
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
            obs_batch, actions, values, targets = search_samples_to_torch_batch(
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

        val_metrics = evaluate_search_dataset(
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
            f"[search_train:{phase_name}:{epoch:02d}] "
            f"loss={row['train_loss']:.4f} | "
            f"acc={row['train_hard_action_acc']:.3f} | "
            f"val_acc={row.get('val_hard_action_acc')}",
            flush=True,
        )

    sync_algorithm_weights(algo, [TRAIN_POLICY_ID])
    return history


def evaluate_search_dataset(model, samples, indices, batch_size, device, value_loss_coeff):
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
            obs_batch, actions, values, targets = search_samples_to_torch_batch(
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


def sample_summary(samples, round_idx):
    if not samples:
        return {
            "round": round_idx,
            "examples": 0,
        }
    best_values = [float(s["value"]) for s in samples]
    legal_counts = [int(s["legal_count"]) for s in samples]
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
        "round": round_idx,
        "examples": len(samples),
        "mean_best_value": float(np.mean(best_values)),
        "min_best_value": float(np.min(best_values)),
        "max_best_value": float(np.max(best_values)),
        "mean_legal_count": float(np.mean(legal_counts)),
        "mean_top2_margin": float(np.mean(margins)),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Search-improved best-response training for Einstein."
    )
    parser.add_argument("--search-rounds", type=int, default=4)
    parser.add_argument("--states-per-round", type=int, default=80)
    parser.add_argument("--rollin-episodes", type=int, default=120)
    parser.add_argument("--rollouts-per-action", type=int, default=8)
    parser.add_argument("--max-rollout-steps", type=int, default=60)
    parser.add_argument("--search-train-epochs", type=int, default=4)
    parser.add_argument("--search-batch-size", type=int, default=128)
    parser.add_argument("--search-lr", type=float, default=2e-4)
    parser.add_argument("--search-value-loss-coeff", type=float, default=0.35)
    parser.add_argument("--search-grad-clip", type=float, default=5.0)
    parser.add_argument("--policy-temperature", type=float, default=0.25)
    parser.add_argument("--sample-prob", type=float, default=0.5)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--own-rollout-policy",
        choices=ROLLOUT_POLICIES,
        default="mixed",
    )
    parser.add_argument(
        "--rollin-policy",
        choices=ROLLOUT_POLICIES,
        default="mixed",
    )
    parser.add_argument("--opponent-level", type=int, default=2)
    parser.add_argument("--rollin-minimax-level", type=int, default=1)
    parser.add_argument("--ppo-iters", type=int, default=100)
    parser.add_argument("--ppo-eval-every", type=int, default=50)
    parser.add_argument("--ppo-periodic-eval-games", type=int, default=400)
    parser.add_argument("--final-eval-games", type=int, default=1200)
    parser.add_argument("--num-env-runners", type=int, default=4)
    parser.add_argument("--num-gpus", type=float, default=1)
    parser.add_argument("--train-batch-size", type=int, default=4000)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--num-epochs", type=int, default=8)
    parser.add_argument("--ppo-lr", type=float, default=2e-5)
    parser.add_argument("--entropy-coeff", type=float, default=0.01)
    parser.add_argument(
        "--setup-mode",
        choices=SETUP_MODES,
        default="learned",
        help="Setup handling used for roll-in, PPO, and final evaluation.",
    )
    parser.add_argument(
        "--opponent-scheme",
        choices=OPPONENT_SCHEMES,
        default="minimax_heavy",
    )
    parser.add_argument("--seed", type=int, default=6101)
    parser.add_argument("--restore-checkpoint", default=None)
    parser.add_argument("--checkpoint-root", default="./checkpoints_search_br")
    parser.add_argument("--output-dir", default="./notebook_outputs/search_br")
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

    search_csv = output_dir / "search_history.csv"
    search_summary_csv = output_dir / "search_dataset_summary.csv"
    ppo_csv = output_dir / "ppo_training_history.csv"
    eval_csv = output_dir / "eval_history.csv"
    final_json = output_dir / "final_stats.json"

    print("========================================")
    print("Search-improved best-response training")
    print(f"GPU count: {torch.cuda.device_count()} | CUDA: {torch.cuda.is_available()}")
    print(f"output_dir: {output_dir}")
    print(f"checkpoint_root: {checkpoint_root}")
    print(f"setup_mode: {args.setup_mode} | env_config: {ENV_CONFIG}")
    print("========================================")

    ray.init(ignore_reinit_error=True, include_dashboard=False)
    config = build_ppo_config(
        num_env_runners=args.num_env_runners,
        num_gpus=args.num_gpus,
        train_batch_size=args.train_batch_size,
        minibatch_size=args.minibatch_size,
        num_epochs=args.num_epochs,
        lr=args.ppo_lr,
        entropy_coeff=args.entropy_coeff,
        model_arch="rescnn",
        minimax_train_level=args.opponent_level,
        opponent_scheme=args.opponent_scheme,
        seed=args.seed,
    )
    algo = config.build_algo()
    if args.restore_checkpoint:
        print(f"Restoring checkpoint: {args.restore_checkpoint}", flush=True)
        algo.restore(args.restore_checkpoint)

    main_weights = algo.get_policy(TRAIN_POLICY_ID).get_weights()
    algo.set_weights({pid: main_weights for pid in HISTORY_POLICY_IDS})

    search_history = []
    search_summaries = []
    eval_history = []
    best_checkpoint = None
    best_score = -1.0

    try:
        for round_idx in range(1, args.search_rounds + 1):
            print(f"\n===== Search round {round_idx}/{args.search_rounds} =====", flush=True)
            samples = collect_search_dataset(
                algo=algo,
                states_per_round=args.states_per_round,
                rollin_episodes=args.rollin_episodes,
                rollouts_per_action=args.rollouts_per_action,
                opponent_level=args.opponent_level,
                own_rollout_policy=args.own_rollout_policy,
                rollin_policy=args.rollin_policy,
                rollin_minimax_level=args.rollin_minimax_level,
                max_rollout_steps=args.max_rollout_steps,
                policy_temperature=args.policy_temperature,
                sample_prob=args.sample_prob,
                seed=args.seed + round_idx * 1000,
                progress_every=args.progress_every,
            )
            summary = sample_summary(samples, round_idx)
            search_summaries.append(summary)
            write_csv(search_summary_csv, search_summaries)
            print(f"[search_summary] {summary}", flush=True)

            history = train_on_search_dataset(
                algo=algo,
                samples=samples,
                epochs=args.search_train_epochs,
                batch_size=args.search_batch_size,
                lr=args.search_lr,
                value_loss_coeff=args.search_value_loss_coeff,
                grad_clip=args.search_grad_clip,
                seed=args.seed + round_idx * 2000,
                phase_name=f"round_{round_idx}",
            )
            search_history.extend(history)
            write_csv(search_csv, search_history)

            ckpt_dir = checkpoint_root / f"search_round_{round_idx:02d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt = checkpoint_result_path(algo.save(str(ckpt_dir)))
            stats = evaluate_against_minimax(
                algo,
                num_games=args.ppo_periodic_eval_games,
                level=args.opponent_level,
            )
            row = {
                "phase": f"search_round_{round_idx}",
                "checkpoint_path": ckpt,
                **{
                    key: stats.get(key)
                    for key in [
                        "win_rate",
                        "non_loss_rate",
                        "first_win_rate",
                        "second_win_rate",
                        "worst_role_win_rate",
                        "worst_role_non_loss_rate",
                        "avg_steps",
                    ]
                },
            }
            eval_history.append(row)
            write_csv(eval_csv, eval_history)
            if stats["win_rate"] > best_score:
                best_score = stats["win_rate"]
                best_checkpoint = ckpt

        ppo_history = []
        for iteration in range(1, args.ppo_iters + 1):
            result = algo.train()
            ppo_history.append(training_record(result, iteration))
            if iteration % 10 == 0:
                rec = ppo_history[-1]
                print(
                    f"[ppo:{iteration:04d}] "
                    f"return={rec['episode_return_mean']} | "
                    f"main_reward={rec['main_policy_reward_mean']}",
                    flush=True,
                )
                write_csv(ppo_csv, ppo_history)

            if iteration % args.ppo_eval_every == 0:
                ckpt_dir = checkpoint_root / f"ppo_iter_{iteration:04d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt = checkpoint_result_path(algo.save(str(ckpt_dir)))
                stats = evaluate_against_minimax(
                    algo,
                    num_games=args.ppo_periodic_eval_games,
                    level=args.opponent_level,
                )
                score = stats["win_rate"]
                if score > best_score:
                    best_score = score
                    best_checkpoint = ckpt
                eval_history.append(
                    {
                        "phase": f"ppo_iter_{iteration}",
                        "checkpoint_path": ckpt,
                        **{
                            key: stats.get(key)
                            for key in [
                                "win_rate",
                                "non_loss_rate",
                                "first_win_rate",
                                "second_win_rate",
                                "worst_role_win_rate",
                                "worst_role_non_loss_rate",
                                "avg_steps",
                            ]
                        },
                    }
                )
                write_csv(eval_csv, eval_history)

        final_ckpt_dir = checkpoint_root / "final"
        final_ckpt_dir.mkdir(parents=True, exist_ok=True)
        final_checkpoint = checkpoint_result_path(algo.save(str(final_ckpt_dir)))
        if best_checkpoint is None:
            best_checkpoint = final_checkpoint

        eval_algo = algo
        if best_checkpoint != final_checkpoint:
            # Use a fresh Algorithm for the selected best checkpoint.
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
