import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import ray

from einstein_env import EinsteinEnv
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
    evaluate_against_heuristic,
    evaluate_against_minimax,
    evaluate_against_random,
    heuristic_action,
    legal_actions_from_obs,
    minimax_action,
    model_action,
    random_action,
    summarize_role_stats,
)


torch = __import__("torch")


OPPONENTS = ("random", "heuristic", "minimax")
CHECKPOINT_KINDS = ("best", "final")
SETUP_POLICIES = ("model", "heuristic", "random")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Einstein checkpoints with search-guided action selection. "
            "The trained policy/value network is used at leaf states; the root "
            "action is selected by shallow lookahead instead of direct policy "
            "argmax."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="RLlib checkpoint directory to restore.",
    )
    parser.add_argument(
        "--from-final-stats",
        default=None,
        help="Optional final_stats.json; checkpoint is read from best/final field.",
    )
    parser.add_argument(
        "--checkpoint-kind",
        choices=CHECKPOINT_KINDS,
        default="best",
        help="Which checkpoint to read from --from-final-stats.",
    )
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--minimax-level", type=int, default=MINIMAX_EVAL_LEVEL)
    parser.add_argument("--model-arch", choices=MODEL_ARCHES, default="rescnn")
    parser.add_argument("--setup-mode", choices=SETUP_MODES, default="learned")
    parser.add_argument(
        "--search-depth",
        type=int,
        default=1,
        help=(
            "Lookahead depth after the root action. depth=1 averages the next "
            "dice state and evaluates leaves; depth=2 also models one opponent "
            "response. depth=2 is much slower."
        ),
    )
    parser.add_argument(
        "--model-leaf-weight",
        type=float,
        default=0.7,
        help="Blend neural value with a simple board heuristic at search leaves.",
    )
    parser.add_argument(
        "--setup-policy",
        choices=SETUP_POLICIES,
        default="model",
        help="Action policy during the setup phase; search is used only in play.",
    )
    parser.add_argument(
        "--opponents",
        default="minimax",
        help="Comma-separated subset of random,heuristic,minimax or 'all'.",
    )
    parser.add_argument(
        "--include-policy-baseline",
        action="store_true",
        help="Also run the ordinary direct-policy evaluator for comparison.",
    )
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument(
        "--out",
        default="./notebook_outputs/einstein_search_guided/search_guided_eval.json",
    )
    return parser.parse_args()


def checkpoint_from_args(args):
    if args.checkpoint:
        return Path(args.checkpoint).absolute()

    if not args.from_final_stats:
        raise SystemExit("Provide --checkpoint or --from-final-stats.")

    stats_path = Path(args.from_final_stats).absolute()
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    key = "best_checkpoint" if args.checkpoint_kind == "best" else "final_checkpoint"
    checkpoint = stats.get(key)
    if not checkpoint:
        raise SystemExit(f"{key} is missing in {stats_path}")
    return Path(checkpoint).absolute()


def selected_opponents(raw):
    if raw == "all":
        return list(OPPONENTS)
    values = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = [x for x in values if x not in OPPONENTS]
    if unknown:
        raise SystemExit(f"Unknown opponents: {unknown}. Use {OPPONENTS} or all.")
    return values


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

    if env._get_action_mask(env.current_player).sum() == 0:
        env.done = True
        env.winner = env.waiting_player
        env.win_reason = "no_legal_action"


def state_key(env, depth, prefix):
    return (
        prefix,
        depth,
        env.board.tobytes(),
        env.current_player,
        env.waiting_player,
        int(env.current_dice),
        tuple(0 if x is None else int(x) for x in env.current_candidates),
        bool(env.setup_phase),
        int(env.setup_piece),
        bool(env.done),
        env.winner,
    )


def safe_step(env, player, action):
    # Search should not consume the random stream used by the real game.
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        return env.step({player: int(action)})
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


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
    return [float(np.clip(v, -1.0, 1.0)) for v in values]


def leaf_value(algo, env, target_player, model_leaf_weight, cache):
    if env.done:
        return terminal_score(env, target_player)

    key = state_key(env, 0, "leaf")
    if key in cache:
        return cache[key]

    heuristic_value = state_heuristic_score(env, target_player)
    if env.setup_phase:
        cache[key] = heuristic_value
        return heuristic_value

    player = env.current_player
    obs = env._get_obs(player)
    net_value = model_values(algo, [obs])[0]
    if player != target_player:
        net_value = -net_value

    value = float(
        np.clip(
            model_leaf_weight * net_value
            + (1.0 - model_leaf_weight) * heuristic_value,
            -1.0,
            1.0,
        )
    )
    cache[key] = value
    return value


def chance_average_value(algo, env, target_player, depth, model_leaf_weight, cache):
    if env.done:
        return terminal_score(env, target_player)
    if env.setup_phase:
        return leaf_value(algo, env, target_player, model_leaf_weight, cache)

    key = state_key(env, depth, "chance")
    if key in cache:
        return cache[key]

    values = []
    for dice_value in range(1, 7):
        child = copy.deepcopy(env)
        set_forced_dice(child, dice_value)
        values.append(
            search_state_value(
                algo,
                child,
                target_player,
                depth,
                model_leaf_weight,
                cache,
            )
        )

    value = float(np.mean(values)) if values else -1.0
    cache[key] = value
    return value


def value_after_action(algo, env, target_player, action, depth, model_leaf_weight, cache):
    child = copy.deepcopy(env)
    player = child.current_player
    _, _, terminateds, truncateds, _ = safe_step(child, player, action)
    if terminateds["__all__"] or truncateds["__all__"]:
        return terminal_score(child, target_player)
    return chance_average_value(
        algo,
        child,
        target_player,
        max(depth - 1, 0),
        model_leaf_weight,
        cache,
    )


def search_state_value(algo, env, target_player, depth, model_leaf_weight, cache):
    if env.done:
        return terminal_score(env, target_player)
    if depth <= 0 or env.setup_phase:
        return leaf_value(algo, env, target_player, model_leaf_weight, cache)

    key = state_key(env, depth, "state")
    if key in cache:
        return cache[key]

    obs = env._get_obs(env.current_player)
    legal = legal_actions_from_obs(obs)
    if not legal:
        value = -1.0 if env.current_player == target_player else 1.0
        cache[key] = value
        return value

    child_values = [
        value_after_action(
            algo,
            env,
            target_player,
            action,
            depth,
            model_leaf_weight,
            cache,
        )
        for action in legal
    ]
    value = max(child_values) if env.current_player == target_player else min(child_values)
    value = float(value)
    cache[key] = value
    return value


def setup_action(algo, obs, setup_policy):
    legal = legal_actions_from_obs(obs)
    if not legal:
        return 0
    if setup_policy == "random":
        return int(random_action(obs))
    if setup_policy == "heuristic":
        return int(heuristic_action(obs))
    action = int(model_action(algo, obs))
    return action if action in legal else int(legal[0])


def search_guided_action(
    algo,
    env,
    target_player,
    search_depth,
    model_leaf_weight,
    setup_policy,
):
    obs = env._get_obs(target_player)
    legal = legal_actions_from_obs(obs)
    if not legal:
        return 0

    phase = int(np.asarray(obs.get("phase", [1])).reshape(-1)[0])
    if phase == 0:
        return setup_action(algo, obs, setup_policy)

    cache = {}
    q_values = {
        int(action): value_after_action(
            algo,
            env,
            target_player,
            int(action),
            search_depth,
            model_leaf_weight,
            cache,
        )
        for action in legal
    }
    return int(max(q_values, key=q_values.get))


def opponent_action(obs, opponent_name, minimax_level):
    if opponent_name == "random":
        return int(random_action(obs))
    if opponent_name == "heuristic":
        return int(heuristic_action(obs))
    if opponent_name == "minimax":
        return int(minimax_action(obs, level=minimax_level))
    raise ValueError(opponent_name)


def evaluate_search_guided_against_opponent(
    algo,
    opponent_name,
    num_games,
    minimax_level,
    search_depth,
    model_leaf_weight,
    setup_policy,
    progress_every,
):
    first_stats = {"win": 0, "draw": 0, "loss": 0}
    second_stats = {"win": 0, "draw": 0, "loss": 0}
    reason_stats = {}
    step_list = []
    start = time.time()

    for game_idx in range(num_games):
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
                action = search_guided_action(
                    algo,
                    env,
                    model_player,
                    search_depth=search_depth,
                    model_leaf_weight=model_leaf_weight,
                    setup_policy=setup_policy,
                )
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
            done_games = game_idx + 1
            win_so_far = first_stats["win"] + second_stats["win"]
            print(
                f"[search_eval:{opponent_name}] {done_games}/{num_games} games | "
                f"win_rate={win_so_far / done_games:.3f} | "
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

    print(f"\n================ Search-guided vs {opponent_name} ================")
    print(f"games: {num_games}")
    print(f"wins/draws/losses: {win}/{draw}/{loss}")
    print(f"win_rate: {win_rate:.3f}")
    print(f"worst_role_win_rate: {worst_role_win_rate:.3f}")
    print(f"first_win_rate: {first_summary['win_rate']:.3f}")
    print(f"second_win_rate: {second_summary['win_rate']:.3f}")
    print(f"avg_steps: {avg_steps:.2f}")
    print(f"reason_stats: {reason_stats}")
    print("====================================================\n")

    return {
        "wins": win,
        "draws": draw,
        "losses": loss,
        "opponent_name": opponent_name,
        "avg_steps": avg_steps,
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


def direct_policy_baselines(algo, opponents, games, minimax_level):
    result = {}
    if "random" in opponents:
        result["random"] = evaluate_against_random(algo, num_games=games)
    if "heuristic" in opponents:
        result["heuristic"] = evaluate_against_heuristic(algo, num_games=games)
    if "minimax" in opponents:
        result["minimax"] = evaluate_against_minimax(
            algo,
            num_games=games,
            level=minimax_level,
        )
    return result


def main():
    args = parse_args()
    apply_setup_mode(args.setup_mode)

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

        search_stats = {}
        for opponent_name in opponents:
            search_stats[opponent_name] = evaluate_search_guided_against_opponent(
                algo,
                opponent_name=opponent_name,
                num_games=args.games,
                minimax_level=args.minimax_level,
                search_depth=args.search_depth,
                model_leaf_weight=args.model_leaf_weight,
                setup_policy=args.setup_policy,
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
            "search_depth": args.search_depth,
            "model_leaf_weight": args.model_leaf_weight,
            "setup_policy": args.setup_policy,
            "env_config": ENV_CONFIG,
            "direct_policy_baseline": direct_stats,
            "search_guided": search_stats,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Search-guided summary saved to: {out_path}")
    finally:
        if algo is not None:
            algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
