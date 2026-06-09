import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import ray

from einstein_env import EinsteinEnv
from evaluate_einstein_mcts import (
    mcts_action,
    evaluate_mcts_against_opponent,
)
from evaluate_einstein_search_guided import setup_action
from train_einstein import (
    ENV_CONFIG,
    HEURISTIC_POLICY_ID,
    HISTORY_POLICY_IDS,
    MINIMAX_EVAL_LEVEL,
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
    legal_actions_from_obs,
    sync_algorithm_weights,
    write_csv,
)
from train_einstein_value_iteration import train_on_value_dataset


torch = __import__("torch")


def visits_to_policy_target(visits_by_action, legal, temperature):
    target = np.zeros(6, dtype=np.float32)
    if not legal:
        return target

    visits = np.asarray(
        [max(float(visits_by_action.get(str(action), 0.0)), 0.0) for action in legal],
        dtype=np.float64,
    )
    if visits.sum() <= 0.0:
        visits[:] = 1.0

    if temperature <= 0.0:
        target[int(legal[int(np.argmax(visits))])] = 1.0
        return target

    logits = np.log(visits + 1e-8) / max(temperature, 1e-6)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    for action, prob in zip(legal, probs):
        target[int(action)] = float(prob)
    return target


def sample_from_policy_target(policy_target, legal, rng):
    probs = np.asarray([policy_target[int(action)] for action in legal], dtype=np.float64)
    if probs.sum() <= 0.0:
        return int(rng.choice(legal))
    probs /= probs.sum()
    return int(rng.choice(legal, p=probs))


def collect_alphazero_self_play(
    algo,
    games,
    simulations,
    max_depth,
    c_puct,
    model_leaf_weight,
    policy_temperature,
    temperature_drop_step,
    root_dirichlet_alpha,
    root_exploration_frac,
    setup_policy,
    seed,
    progress_every,
):
    rng = np.random.default_rng(seed)
    samples = []
    game_rows = []
    started_at = time.time()

    for game_idx in range(1, games + 1):
        env = EinsteinEnv(ENV_CONFIG)
        obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        episode_samples = []
        done = False

        while not done:
            player = env.current_player
            current_obs = obs.get(player)
            if current_obs is None:
                current_obs = env._get_obs(player)

            legal = legal_actions_from_obs(current_obs)
            if not legal:
                action = 0
            else:
                phase = int(np.asarray(current_obs.get("phase", [1])).reshape(-1)[0])
                if phase == 0:
                    action = setup_action(algo, current_obs, setup_policy)
                else:
                    move_temperature = (
                        policy_temperature
                        if temperature_drop_step <= 0
                        or env.step_count < temperature_drop_step
                        else 0.0
                    )
                    chosen_action, diagnostics = mcts_action(
                        algo=algo,
                        env=env,
                        target_player=player,
                        simulations=simulations,
                        max_depth=max_depth,
                        c_puct=c_puct,
                        model_leaf_weight=model_leaf_weight,
                        setup_policy=setup_policy,
                        select_by="visits",
                        rng=rng,
                        root_dirichlet_alpha=root_dirichlet_alpha,
                        root_exploration_frac=root_exploration_frac,
                    )
                    policy_target = visits_to_policy_target(
                        diagnostics.get("root_visits_by_action", {}),
                        legal,
                        move_temperature,
                    )
                    if policy_target.sum() <= 0.0:
                        policy_target[int(chosen_action)] = 1.0
                    action = sample_from_policy_target(policy_target, legal, rng)
                    episode_samples.append(
                        {
                            "obs": clone_obs(current_obs),
                            "action": int(np.argmax(policy_target)),
                            "policy_target": policy_target,
                            "player": player,
                            "root_visits": diagnostics.get("root_visits", 0),
                            "search_nodes": diagnostics.get("nodes", 0),
                        }
                    )

            obs, _, terminateds, truncateds, _ = env.step({player: int(action)})
            done = terminateds["__all__"] or truncateds["__all__"]

        if env.winner is None:
            outcome_by_player = {"player_1": 0.0, "player_2": 0.0}
        else:
            outcome_by_player = {
                "player_1": 1.0 if env.winner == "player_1" else -1.0,
                "player_2": 1.0 if env.winner == "player_2" else -1.0,
            }

        for sample in episode_samples:
            sample["value"] = outcome_by_player[sample["player"]]
            samples.append(sample)

        game_rows.append(
            {
                "game": game_idx,
                "winner": env.winner,
                "win_reason": env.win_reason or "draw_or_truncated",
                "steps": env.step_count,
                "samples": len(episode_samples),
            }
        )

        if progress_every > 0 and (
            game_idx % progress_every == 0 or game_idx == games
        ):
            elapsed = time.time() - started_at
            print(
                "[az_self_play] "
                f"games={game_idx}/{games} | samples={len(samples)} | "
                f"last_steps={env.step_count} | elapsed={elapsed / 60:.1f}min",
                flush=True,
            )

    return samples, game_rows


@ray.remote(num_cpus=1, num_gpus=0)
class SelfPlayWorker:
    def __init__(self, args_dict, seed):
        torch.set_num_threads(max(1, int(args_dict.get("worker_torch_threads", 1))))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        config = build_ppo_config(
            include_heuristic_policy=True,
            include_minimax_policy=True,
            num_env_runners=0,
            num_gpus=0,
            model_arch="rescnn",
            minimax_train_level=args_dict["minimax_level"],
            opponent_scheme="mixed",
            seed=seed,
        )
        self.algo = config.build_algo()
        self.args_dict = args_dict

    def set_weights(self, train_weights):
        self.algo.get_policy(TRAIN_POLICY_ID).set_weights(train_weights)
        self.algo.set_weights({pid: train_weights for pid in HISTORY_POLICY_IDS})

    def collect_samples(self, games, seed):
        samples, game_rows = collect_alphazero_self_play(
            algo=self.algo,
            games=games,
            simulations=self.args_dict["mcts_simulations"],
            max_depth=self.args_dict["mcts_depth"],
            c_puct=self.args_dict["c_puct"],
            model_leaf_weight=self.args_dict["model_leaf_weight"],
            policy_temperature=self.args_dict["policy_temperature"],
            temperature_drop_step=self.args_dict["temperature_drop_step"],
            root_dirichlet_alpha=self.args_dict["root_dirichlet_alpha"],
            root_exploration_frac=self.args_dict["root_exploration_frac"],
            setup_policy=self.args_dict["setup_policy"],
            seed=seed,
            progress_every=0,
        )
        return samples, game_rows

    def stop(self):
        self.algo.stop()


def collect_cycle_samples(
    algo,
    workers,
    args,
    cycle,
):
    if not workers:
        return collect_alphazero_self_play(
            algo=algo,
            games=args.self_play_games,
            simulations=args.mcts_simulations,
            max_depth=args.mcts_depth,
            c_puct=args.c_puct,
            model_leaf_weight=args.model_leaf_weight,
            policy_temperature=args.policy_temperature,
            temperature_drop_step=args.temperature_drop_step,
            root_dirichlet_alpha=args.root_dirichlet_alpha,
            root_exploration_frac=args.root_exploration_frac,
            setup_policy=args.setup_policy,
            seed=args.seed + cycle * 10000,
            progress_every=args.progress_every,
        )

    current_weights = algo.get_policy(TRAIN_POLICY_ID).get_weights()
    ray.get([worker.set_weights.remote(current_weights) for worker in workers])

    num_workers = len(workers)
    games_per_worker = args.self_play_games // num_workers
    remainder = args.self_play_games % num_workers

    futures = []
    active_worker_ids = []
    for worker_idx, worker in enumerate(workers):
        worker_games = games_per_worker + (1 if worker_idx < remainder else 0)
        if worker_games <= 0:
            continue
        worker_seed = args.seed + cycle * 10000 + worker_idx * 777
        futures.append(worker.collect_samples.remote(worker_games, worker_seed))
        active_worker_ids.append(worker_idx)

    print(
        "[Parallel MCTS] "
        f"cycle={cycle} | workers={len(futures)} | games={args.self_play_games}",
        flush=True,
    )
    parallel_results = ray.get(futures)

    cycle_samples = []
    cycle_games = []
    global_game = 0
    for worker_idx, (worker_samples, worker_games) in zip(
        active_worker_ids,
        parallel_results,
    ):
        for sample in worker_samples:
            sample["worker"] = worker_idx
            cycle_samples.append(sample)
        for row in worker_games:
            global_game += 1
            row["worker"] = worker_idx
            row["global_game"] = global_game
            cycle_games.append(row)

    return cycle_samples, cycle_games


def summarize_samples(samples, cycle, replay_size):
    if not samples:
        return {"cycle": cycle, "examples": 0, "replay_examples": replay_size}

    visits = [float(s.get("root_visits", 0.0)) for s in samples]
    nodes = [float(s.get("search_nodes", 0.0)) for s in samples]
    entropy = []
    for sample in samples:
        target = np.asarray(sample["policy_target"], dtype=np.float64)
        entropy.append(float(-(target * np.log(np.clip(target, 1e-8, 1.0))).sum()))

    return {
        "cycle": cycle,
        "examples": len(samples),
        "replay_examples": replay_size,
        "mean_value_target": float(np.mean([s["value"] for s in samples])),
        "mean_root_visits": float(np.mean(visits)) if visits else 0.0,
        "mean_search_nodes": float(np.mean(nodes)) if nodes else 0.0,
        "mean_policy_target_entropy": float(np.mean(entropy)) if entropy else 0.0,
    }


def eval_row(cycle, checkpoint_path, stats):
    return {
        "cycle": cycle,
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
        description="AlphaZero-like self-play MCTS policy/value iteration for Einstein."
    )
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--self-play-games", type=int, default=120)
    parser.add_argument("--mcts-simulations", type=int, default=64)
    parser.add_argument("--mcts-depth", type=int, default=5)
    parser.add_argument("--c-puct", type=float, default=1.25)
    parser.add_argument("--model-leaf-weight", type=float, default=0.75)
    parser.add_argument("--policy-temperature", type=float, default=1.0)
    parser.add_argument("--temperature-drop-step", type=int, default=8)
    parser.add_argument("--root-dirichlet-alpha", type=float, default=0.35)
    parser.add_argument("--root-exploration-frac", type=float, default=0.25)
    parser.add_argument("--replay-buffer-size", type=int, default=6000)
    parser.add_argument("--train-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--value-loss-coeff", type=float, default=0.8)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--periodic-eval-games", type=int, default=200)
    parser.add_argument("--final-eval-games", type=int, default=1000)
    parser.add_argument("--final-mcts-games", type=int, default=200)
    parser.add_argument("--minimax-level", type=int, default=MINIMAX_EVAL_LEVEL)
    parser.add_argument("--num-env-runners", type=int, default=0)
    parser.add_argument("--num-gpus", type=float, default=1)
    parser.add_argument(
        "--self-play-workers",
        type=int,
        default=4,
        help="Parallel Ray actors used for MCTS self-play. Use 1 for serial debugging.",
    )
    parser.add_argument(
        "--worker-torch-threads",
        type=int,
        default=1,
        help="Torch CPU threads per self-play actor; keep small to avoid CPU oversubscription.",
    )
    parser.add_argument("--setup-mode", choices=SETUP_MODES, default="learned")
    parser.add_argument("--setup-policy", choices=("model", "heuristic", "random"), default="model")
    parser.add_argument("--seed", type=int, default=9701)
    parser.add_argument("--restore-checkpoint", default=None)
    parser.add_argument("--checkpoint-root", default="./checkpoints_einstein_alphazero_like")
    parser.add_argument("--output-dir", default="./notebook_outputs/einstein_alphazero_like")
    parser.add_argument("--progress-every", type=int, default=20)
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

    train_csv = output_dir / "az_train_history.csv"
    target_csv = output_dir / "az_target_summary.csv"
    games_csv = output_dir / "az_self_play_games.csv"
    eval_csv = output_dir / "az_eval_history.csv"
    final_json = output_dir / "final_stats.json"

    print("========================================")
    print("Einstein AlphaZero-like MCTS self-play pipeline")
    print(f"GPU count: {torch.cuda.device_count()} | CUDA: {torch.cuda.is_available()}")
    print(f"setup_mode: {args.setup_mode} | env_config: {ENV_CONFIG}")
    print(f"restore_checkpoint: {args.restore_checkpoint}")
    print(f"output_dir: {output_dir}")
    print(f"checkpoint_root: {checkpoint_root}")
    print("========================================")

    ray.init(ignore_reinit_error=True, include_dashboard=False)
    config = build_ppo_config(
        include_heuristic_policy=True,
        include_minimax_policy=True,
        num_env_runners=args.num_env_runners,
        num_gpus=args.num_gpus,
        model_arch="rescnn",
        minimax_train_level=args.minimax_level,
        opponent_scheme="mixed",
        seed=args.seed,
    )

    algo = config.build_algo()
    if args.restore_checkpoint:
        print(f"Restoring checkpoint: {args.restore_checkpoint}", flush=True)
        algo.restore(args.restore_checkpoint)

    main_weights = algo.get_policy(TRAIN_POLICY_ID).get_weights()
    algo.set_weights({pid: main_weights for pid in HISTORY_POLICY_IDS})
    sync_algorithm_weights(algo, [TRAIN_POLICY_ID])

    replay_buffer = []
    train_history = []
    target_summaries = []
    game_history = []
    eval_history = []
    best_checkpoint = None
    best_score = -1.0
    final_checkpoint = None
    workers = []

    try:
        if args.self_play_workers > 1:
            print(
                f"[Ray Setup] Spawning {args.self_play_workers} parallel SelfPlayWorkers...",
                flush=True,
            )
            worker_args = vars(args)
            workers = [
                SelfPlayWorker.remote(worker_args, args.seed + idx)
                for idx in range(args.self_play_workers)
            ]
        else:
            print("[Ray Setup] Using serial self-play collection.", flush=True)

        for cycle in range(1, args.cycles + 1):
            print(f"\n===== AlphaZero-like cycle {cycle}/{args.cycles} =====", flush=True)
            cycle_samples, cycle_games = collect_cycle_samples(
                algo=algo,
                workers=workers,
                args=args,
                cycle=cycle,
            )
            for sample in cycle_samples:
                sample["cycle"] = cycle
            replay_buffer.extend(cycle_samples)
            if args.replay_buffer_size > 0 and len(replay_buffer) > args.replay_buffer_size:
                replay_buffer = replay_buffer[-args.replay_buffer_size :]

            target_summaries.append(
                summarize_samples(cycle_samples, cycle, len(replay_buffer))
            )
            write_csv(target_csv, target_summaries)
            for row in cycle_games:
                row["cycle"] = cycle
            game_history.extend(cycle_games)
            write_csv(games_csv, game_history)

            history = train_on_value_dataset(
                algo=algo,
                samples=replay_buffer,
                epochs=args.train_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                value_loss_coeff=args.value_loss_coeff,
                grad_clip=args.grad_clip,
                seed=args.seed + cycle * 20000,
                phase_name=f"az_cycle_{cycle}",
            )
            train_history.extend(history)
            write_csv(train_csv, train_history)

            ckpt_dir = checkpoint_root / f"cycle_{cycle:02d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt = checkpoint_result_path(algo.save(str(ckpt_dir)))

            stats = evaluate_against_minimax(
                algo,
                num_games=args.periodic_eval_games,
                level=args.minimax_level,
            )
            eval_history.append(eval_row(cycle, ckpt, stats))
            write_csv(eval_csv, eval_history)

            score = stats["worst_role_win_rate"]
            if score > best_score:
                best_score = score
                best_checkpoint = ckpt
                print(
                    f"New best worst-role minimax win_rate={best_score:.3f}: {best_checkpoint}",
                    flush=True,
                )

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

        final_random = evaluate_against_random(eval_algo, num_games=args.final_eval_games)
        final_heuristic = evaluate_against_heuristic(eval_algo, num_games=args.final_eval_games)
        final_minimax = evaluate_against_minimax(
            eval_algo,
            num_games=args.final_eval_games,
            level=args.minimax_level,
        )
        final_mcts_minimax = evaluate_mcts_against_opponent(
            eval_algo,
            opponent_name="minimax",
            num_games=args.final_mcts_games,
            minimax_level=args.minimax_level,
            simulations=args.mcts_simulations,
            max_depth=args.mcts_depth,
            c_puct=args.c_puct,
            model_leaf_weight=args.model_leaf_weight,
            setup_policy=args.setup_policy,
            select_by="visits",
            seed=args.seed + 909000,
            progress_every=max(10, args.progress_every),
        )

        with open(final_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "args": vars(args),
                    "env_config": ENV_CONFIG,
                    "final_checkpoint": final_checkpoint,
                    "best_checkpoint": best_checkpoint,
                    "best_periodic_minimax_worst_role_win_rate": best_score,
                    "final_stats": {
                        "direct_policy": {
                            "random_player": final_random,
                            "heuristic_player": final_heuristic,
                            "expectiminimax_player": final_minimax,
                        },
                        "mcts_inference": {
                            "expectiminimax_player": final_mcts_minimax,
                        },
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
        print("[Shutdown] Cleaning up parallel workers...", flush=True)
        for worker in workers:
            try:
                ray.get(worker.stop.remote(), timeout=10)
            except Exception:
                pass
        try:
            algo.stop()
        except Exception:
            pass
        ray.shutdown()


if __name__ == "__main__":
    main()
