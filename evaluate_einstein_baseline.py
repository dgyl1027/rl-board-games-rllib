import argparse
import json
from pathlib import Path

import ray

from train_einstein import (
    ENV_CONFIG,
    HEURISTIC_POLICY_ID,
    MINIMAX_EVAL_LEVEL,
    MINIMAX_POLICY_ID,
    SETUP_MODES,
    apply_setup_mode,
    build_ppo_config,
    evaluate_against_heuristic,
    evaluate_against_minimax,
    evaluate_against_random,
    MODEL_ARCHES,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Einstein PPO checkpoint against baseline opponents."
    )
    parser.add_argument(
        "--checkpoint",
        default="./checkpoints_einstein_setup",
        help="RLlib checkpoint directory to restore.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=1000,
        help="Number of games per opponent.",
    )
    parser.add_argument(
        "--minimax-level",
        type=int,
        default=MINIMAX_EVAL_LEVEL,
        help="Expectiminimax search depth in half-moves.",
    )
    parser.add_argument(
        "--model-arch",
        choices=MODEL_ARCHES,
        default="mlp",
        help="Model architecture used by the checkpoint.",
    )
    parser.add_argument(
        "--setup-mode",
        choices=SETUP_MODES,
        default="learned",
        help="Evaluation setup mode: learned, fixed, or random.",
    )
    parser.add_argument(
        "--out",
        default="./notebook_outputs/einstein/baseline_eval.json",
        help="Where to write the JSON summary.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    apply_setup_mode(args.setup_mode)
    checkpoint = Path(args.checkpoint).absolute()
    out_path = Path(args.out).absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_policy_dir = checkpoint / "policies"
    checkpoint_policies = set()
    if checkpoint_policy_dir.exists():
        checkpoint_policies = {
            path.name for path in checkpoint_policy_dir.iterdir()
            if path.is_dir()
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

        random_stats = evaluate_against_random(algo, num_games=args.games)
        heuristic_stats = evaluate_against_heuristic(algo, num_games=args.games)
        minimax_stats = evaluate_against_minimax(
            algo,
            num_games=args.games,
            level=args.minimax_level,
        )

        result = {
            "checkpoint": str(checkpoint),
            "checkpoint_policies": sorted(checkpoint_policies),
            "games_per_opponent": args.games,
            "minimax_level": args.minimax_level,
            "model_arch": args.model_arch,
            "setup_mode": args.setup_mode,
            "env_config": ENV_CONFIG,
            "random_player": random_stats,
            "heuristic_player": heuristic_stats,
            "expectiminimax_player": minimax_stats,
        }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"Baseline summary saved to: {out_path}")
    finally:
        if algo is not None:
            algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
