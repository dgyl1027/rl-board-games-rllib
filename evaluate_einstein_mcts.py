import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import ray

from einstein_env import EinsteinEnv
from evaluate_einstein_search_guided import (
    CHECKPOINT_KINDS,
    OPPONENTS,
    SETUP_POLICIES,
    checkpoint_from_args,
    direct_policy_baselines,
    opponent_action,
    selected_opponents,
    set_forced_dice,
    setup_action,
    state_heuristic_score,
    state_key,
    terminal_score,
)
from train_einstein import (
    ENV_CONFIG,
    HEURISTIC_POLICY_ID,
    MINIMAX_EVAL_LEVEL,
    MINIMAX_POLICY_ID,
    MODEL_ARCHES,
    SETUP_MODES,
    TRAIN_POLICY_ID,
    apply_setup_mode,
    build_ppo_config,
    legal_actions_from_obs,
    summarize_role_stats,
)


torch = __import__("torch")

SELECT_BY = ("visits", "q")


class MCTSNode:
    def __init__(self, legal_actions, priors):
        self.legal_actions = [int(a) for a in legal_actions]
        self.priors = np.zeros(6, dtype=np.float64)
        for action in self.legal_actions:
            self.priors[action] = float(priors[action])

        prior_sum = float(self.priors[self.legal_actions].sum())
        if prior_sum <= 0.0:
            uniform = 1.0 / max(len(self.legal_actions), 1)
            for action in self.legal_actions:
                self.priors[action] = uniform
        else:
            self.priors /= prior_sum

        self.n = np.zeros(6, dtype=np.int32)
        self.w = np.zeros(6, dtype=np.float64)

    def q(self, action):
        visits = int(self.n[action])
        if visits <= 0:
            return 0.0
        return float(self.w[action] / visits)

    def select_action(self, maximizing_for_target, c_puct):
        total_visits = int(self.n[self.legal_actions].sum())
        sqrt_total = np.sqrt(total_visits + 1.0)
        best_action = self.legal_actions[0]
        best_score = -float("inf")

        for action in self.legal_actions:
            q_target = self.q(action)
            oriented_q = q_target if maximizing_for_target else -q_target
            u = c_puct * self.priors[action] * sqrt_total / (1.0 + self.n[action])
            score = oriented_q + u
            if score > best_score:
                best_score = score
                best_action = action

        return int(best_action)

    def update(self, action, target_value):
        action = int(action)
        self.n[action] += 1
        self.w[action] += float(target_value)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an Einstein PPO checkpoint with chance-aware MCTS/PUCT "
            "at inference time. The neural policy supplies action priors and "
            "the value head evaluates search leaves."
        )
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--from-final-stats", default=None)
    parser.add_argument("--checkpoint-kind", choices=CHECKPOINT_KINDS, default="best")
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--minimax-level", type=int, default=MINIMAX_EVAL_LEVEL)
    parser.add_argument("--model-arch", choices=MODEL_ARCHES, default="rescnn")
    parser.add_argument("--setup-mode", choices=SETUP_MODES, default="learned")
    parser.add_argument("--opponents", default="minimax")
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument(
        "--max-depth",
        type=int,
        default=6,
        help="Maximum number of decision plies simulated before using the leaf value.",
    )
    parser.add_argument("--c-puct", type=float, default=1.25)
    parser.add_argument(
        "--model-leaf-weight",
        type=float,
        default=0.75,
        help="Blend neural value with a board heuristic at leaves.",
    )
    parser.add_argument("--setup-policy", choices=SETUP_POLICIES, default="model")
    parser.add_argument("--select-by", choices=SELECT_BY, default="visits")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--include-policy-baseline", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--out",
        default="./notebook_outputs/einstein_mcts/mcts_eval.json",
    )
    return parser.parse_args()


def model_policy_value(algo, obs):
    policy = algo.get_policy(TRAIN_POLICY_ID)
    model = policy.model
    device = next(model.parameters()).device
    model.eval()

    obs_batch = {}
    for key in ("board", "dice", "candidates", "action_mask", "phase", "setup_piece"):
        arr = np.asarray(obs[key])[None, ...]
        dtype = torch.float32 if key == "action_mask" else torch.long
        obs_batch[key] = torch.as_tensor(arr, dtype=dtype, device=device)

    with torch.no_grad():
        logits, _ = model({"obs": obs_batch}, [], None)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        value = float(model.value_function()[0].detach().cpu().item())

    mask = np.asarray(obs["action_mask"], dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64) * mask
    if probs.sum() <= 0.0:
        legal = legal_actions_from_obs(obs)
        probs = np.zeros(6, dtype=np.float64)
        if legal:
            probs[legal] = 1.0 / len(legal)
    else:
        probs /= probs.sum()
    return probs, float(np.clip(value, -1.0, 1.0))


def evaluate_leaf(algo, env, target_player, model_leaf_weight):
    if env.done:
        return terminal_score(env, target_player)

    heuristic_value = state_heuristic_score(env, target_player)
    if env.setup_phase:
        return heuristic_value

    obs = env._get_obs(env.current_player)
    _, current_player_value = model_policy_value(algo, obs)
    target_value = (
        current_player_value
        if env.current_player == target_player
        else -current_player_value
    )
    return float(
        np.clip(
            model_leaf_weight * target_value
            + (1.0 - model_leaf_weight) * heuristic_value,
            -1.0,
            1.0,
        )
    )


def expand_node(algo, env, nodes, remaining_depth, target_player):
    obs = env._get_obs(env.current_player)
    legal = legal_actions_from_obs(obs)
    if not legal:
        return None

    priors, _ = model_policy_value(algo, obs)
    key = state_key(env, remaining_depth, "mcts")
    node = MCTSNode(legal, priors)
    nodes[key] = node
    return node


def sample_transition(env, action, rng):
    child = copy.deepcopy(env)
    player = child.current_player

    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        _, _, terminateds, truncateds, _ = child.step({player: int(action)})
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

    if not terminateds["__all__"] and not truncateds["__all__"] and not child.setup_phase:
        set_forced_dice(child, int(rng.integers(1, 7)))
    return child


def simulate(algo, env, target_player, remaining_depth, nodes, rng, c_puct, model_leaf_weight):
    if env.done:
        return terminal_score(env, target_player)
    if remaining_depth <= 0 or env.setup_phase:
        return evaluate_leaf(algo, env, target_player, model_leaf_weight)

    key = state_key(env, remaining_depth, "mcts")
    node = nodes.get(key)
    if node is None:
        node = expand_node(algo, env, nodes, remaining_depth, target_player)
        if node is None:
            return -1.0 if env.current_player == target_player else 1.0
        return evaluate_leaf(algo, env, target_player, model_leaf_weight)

    action = node.select_action(
        maximizing_for_target=(env.current_player == target_player),
        c_puct=c_puct,
    )
    child = sample_transition(env, action, rng)
    target_value = simulate(
        algo,
        child,
        target_player,
        remaining_depth - 1,
        nodes,
        rng,
        c_puct,
        model_leaf_weight,
    )
    node.update(action, target_value)
    return target_value


def mcts_action(
    algo,
    env,
    target_player,
    simulations,
    max_depth,
    c_puct,
    model_leaf_weight,
    setup_policy,
    select_by,
    rng,
    root_dirichlet_alpha=0.0,
    root_exploration_frac=0.0,
):
    obs = env._get_obs(target_player)
    legal = legal_actions_from_obs(obs)
    if not legal:
        return 0, {}

    phase = int(np.asarray(obs.get("phase", [1])).reshape(-1)[0])
    if phase == 0:
        return setup_action(algo, obs, setup_policy), {"phase": "setup"}

    nodes = {}
    root_key = state_key(env, max_depth, "mcts")
    root = expand_node(algo, env, nodes, max_depth, target_player)
    if root is None:
        return int(legal[0]), {"phase": "no_legal"}
    if root_dirichlet_alpha > 0.0 and root_exploration_frac > 0.0:
        noise = rng.dirichlet(
            np.full(len(root.legal_actions), root_dirichlet_alpha, dtype=np.float64)
        )
        for action, noise_value in zip(root.legal_actions, noise):
            root.priors[action] = (
                (1.0 - root_exploration_frac) * root.priors[action]
                + root_exploration_frac * float(noise_value)
            )
        prior_sum = float(root.priors[root.legal_actions].sum())
        if prior_sum > 0.0:
            root.priors /= prior_sum

    for _ in range(max(simulations, 1)):
        simulate(
            algo,
            env,
            target_player,
            max_depth,
            nodes,
            rng,
            c_puct,
            model_leaf_weight,
        )

    root = nodes[root_key]
    if select_by == "q":
        scores = {
            action: (root.q(action) if root.n[action] > 0 else -float("inf"))
            for action in root.legal_actions
        }
        action = max(scores, key=scores.get)
    else:
        scores = {action: int(root.n[action]) for action in root.legal_actions}
        action = max(
            root.legal_actions,
            key=lambda a: (int(root.n[a]), root.q(a), float(root.priors[a])),
        )

    diagnostics = {
        "phase": "play",
        "nodes": len(nodes),
        "root_visits": int(root.n[root.legal_actions].sum()),
        "root_action": int(action),
        "root_visits_by_action": {str(a): int(root.n[a]) for a in root.legal_actions},
        "root_q_by_action": {str(a): root.q(a) for a in root.legal_actions},
        "root_prior_by_action": {str(a): float(root.priors[a]) for a in root.legal_actions},
        "selection_scores": {str(a): float(scores[a]) for a in scores},
    }
    return int(action), diagnostics


def evaluate_mcts_against_opponent(
    algo,
    opponent_name,
    num_games,
    minimax_level,
    simulations,
    max_depth,
    c_puct,
    model_leaf_weight,
    setup_policy,
    select_by,
    seed,
    progress_every,
):
    first_stats = {"win": 0, "draw": 0, "loss": 0}
    second_stats = {"win": 0, "draw": 0, "loss": 0}
    reason_stats = {}
    step_list = []
    search_nodes = []
    root_visits = []
    start = time.time()

    for game_idx in range(num_games):
        rng = np.random.default_rng(seed + 1009 * game_idx)
        env = EinsteinEnv(ENV_CONFIG)
        obs, _ = env.reset()
        model_player = "player_1" if game_idx % 2 == 0 else "player_2"
        role_stats = first_stats if model_player == "player_1" else second_stats

        done = False
        while not done:
            player = env.current_player
            current_obs = obs.get(player)
            if current_obs is None:
                current_obs = env._get_obs(player)

            if player == model_player:
                action, diagnostics = mcts_action(
                    algo,
                    env,
                    model_player,
                    simulations=simulations,
                    max_depth=max_depth,
                    c_puct=c_puct,
                    model_leaf_weight=model_leaf_weight,
                    setup_policy=setup_policy,
                    select_by=select_by,
                    rng=rng,
                )
                if diagnostics.get("phase") == "play":
                    search_nodes.append(diagnostics.get("nodes", 0))
                    root_visits.append(diagnostics.get("root_visits", 0))
            else:
                action = opponent_action(current_obs, opponent_name, minimax_level)

            obs, rewards, terminateds, truncateds, infos = env.step({player: action})
            done = terminateds["__all__"] or truncateds["__all__"]

        step_list.append(env.step_count)
        reason = env.win_reason or "draw_or_truncated"
        reason_stats[reason] = reason_stats.get(reason, 0) + 1

        if env.winner == model_player:
            role_stats["win"] += 1
        elif env.winner is None:
            role_stats["draw"] += 1
        else:
            role_stats["loss"] += 1

        if progress_every > 0 and (game_idx + 1) % progress_every == 0:
            elapsed = time.time() - start
            win_so_far = first_stats["win"] + second_stats["win"]
            print(
                f"[mcts:{opponent_name}] {game_idx + 1}/{num_games} games | "
                f"win_rate={win_so_far / (game_idx + 1):.3f} | "
                f"elapsed={elapsed / 60:.1f} min",
                flush=True,
            )

    win = first_stats["win"] + second_stats["win"]
    draw = first_stats["draw"] + second_stats["draw"]
    loss = first_stats["loss"] + second_stats["loss"]
    first_summary = summarize_role_stats(first_stats)
    second_summary = summarize_role_stats(second_stats)
    avg_steps = sum(step_list) / len(step_list) if step_list else 0.0
    win_rate = win / num_games
    non_loss_rate = (win + draw) / num_games
    worst_role_win_rate = min(first_summary["win_rate"], second_summary["win_rate"])
    worst_role_non_loss_rate = min(
        first_summary["non_loss_rate"],
        second_summary["non_loss_rate"],
    )

    print(f"\n================ MCTS vs {opponent_name} ================")
    print(f"games: {num_games}")
    print(f"simulations: {simulations} | max_depth: {max_depth} | c_puct: {c_puct}")
    print(f"wins/draws/losses: {win}/{draw}/{loss}")
    print(f"win_rate: {win_rate:.3f}")
    print(f"worst_role_win_rate: {worst_role_win_rate:.3f}")
    print(f"first_win_rate: {first_summary['win_rate']:.3f}")
    print(f"second_win_rate: {second_summary['win_rate']:.3f}")
    print(f"avg_steps: {avg_steps:.2f}")
    print(f"avg_search_nodes: {float(np.mean(search_nodes)) if search_nodes else 0.0:.1f}")
    print(f"avg_root_visits: {float(np.mean(root_visits)) if root_visits else 0.0:.1f}")
    print(f"reason_stats: {reason_stats}")
    print("====================================================\n")

    return {
        "wins": win,
        "draws": draw,
        "losses": loss,
        "opponent_name": opponent_name,
        "avg_steps": avg_steps,
        "avg_search_nodes": float(np.mean(search_nodes)) if search_nodes else 0.0,
        "avg_root_visits": float(np.mean(root_visits)) if root_visits else 0.0,
        "reason_stats": reason_stats,
        "first_stats": first_stats,
        "second_stats": second_stats,
        "first_win_rate": first_summary["win_rate"],
        "second_win_rate": second_summary["win_rate"],
        "first_non_loss_rate": first_summary["non_loss_rate"],
        "second_non_loss_rate": second_summary["non_loss_rate"],
        "worst_role_win_rate": worst_role_win_rate,
        "worst_role_non_loss_rate": worst_role_non_loss_rate,
        "win_rate": win_rate,
        "non_loss_rate": non_loss_rate,
    }


def main():
    args = parse_args()
    apply_setup_mode(args.setup_mode)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    checkpoint = checkpoint_from_args(args)
    opponents = selected_opponents(args.opponents)
    out_path = Path(args.out).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_policy_dir = checkpoint / "policies"
    checkpoint_policies = set()
    if checkpoint_policy_dir.exists():
        checkpoint_policies = {
            path.name for path in checkpoint_policy_dir.iterdir() if path.is_dir()
        }

    ray.init(ignore_reinit_error=True, include_dashboard=False)
    algo = None
    try:
        config = build_ppo_config(
            include_heuristic_policy=HEURISTIC_POLICY_ID in checkpoint_policies,
            include_minimax_policy=MINIMAX_POLICY_ID in checkpoint_policies,
            num_env_runners=0,
            model_arch=args.model_arch,
        )
        algo = config.build_algo()
        algo.restore(str(checkpoint))

        direct_stats = {}
        if args.include_policy_baseline:
            direct_stats = direct_policy_baselines(
                algo,
                opponents,
                args.games,
                args.minimax_level,
            )

        mcts_stats = {}
        for opponent_name in opponents:
            mcts_stats[opponent_name] = evaluate_mcts_against_opponent(
                algo,
                opponent_name=opponent_name,
                num_games=args.games,
                minimax_level=args.minimax_level,
                simulations=args.simulations,
                max_depth=args.max_depth,
                c_puct=args.c_puct,
                model_leaf_weight=args.model_leaf_weight,
                setup_policy=args.setup_policy,
                select_by=args.select_by,
                seed=args.seed,
                progress_every=args.progress_every,
            )

        result = {
            "checkpoint": str(checkpoint),
            "checkpoint_policies": sorted(checkpoint_policies),
            "games_per_opponent": args.games,
            "opponents": opponents,
            "minimax_level": args.minimax_level,
            "model_arch": args.model_arch,
            "setup_mode": args.setup_mode,
            "simulations": args.simulations,
            "max_depth": args.max_depth,
            "c_puct": args.c_puct,
            "model_leaf_weight": args.model_leaf_weight,
            "setup_policy": args.setup_policy,
            "select_by": args.select_by,
            "seed": args.seed,
            "env_config": ENV_CONFIG,
            "direct_policy_baseline": direct_stats,
            "mcts": mcts_stats,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"MCTS summary saved to: {out_path}")
    finally:
        if algo is not None:
            algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
