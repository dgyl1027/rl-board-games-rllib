import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


PYTHON = Path("/home/daiganyile/miniconda3/envs/RL/bin/python")
ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "notebook_outputs" / "einstein_setup_ablation"
LOG_DIR = OUT_ROOT / "logs"
SUMMARY_CSV = OUT_ROOT / "summary.csv"
BEST_RESCNN_CHECKPOINT = ROOT / "checkpoints_einstein_rescnn_main_500" / "iter_0175"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Einstein setup ablations: learned setup vs fixed setup vs random automatic setup."
    )
    parser.add_argument(
        "--only",
        choices=("eval", "train", "all"),
        default="all",
        help="Run only checkpoint evaluations, only training ablations, or both.",
    )
    parser.add_argument("--eval-games", type=int, default=600)
    parser.add_argument("--train-iters", type=int, default=300)
    parser.add_argument("--periodic-eval-games", type=int, default=300)
    parser.add_argument("--final-eval-games", type=int, default=800)
    parser.add_argument("--num-env-runners", type=int, default=4)
    parser.add_argument("--num-gpus", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument(
        "--checkpoint",
        default=str(BEST_RESCNN_CHECKPOINT),
        help="Checkpoint used for setup-mode evaluation.",
    )
    return parser.parse_args()


def eval_experiments(args):
    checkpoint = Path(args.checkpoint)
    return [
        {
            "kind": "eval",
            "name": f"best_eval_{setup_mode}",
            "setup_mode": setup_mode,
            "checkpoint": checkpoint,
        }
        for setup_mode in ("learned", "fixed", "random")
    ]


def train_experiments(args):
    base = {
        "kind": "train",
        "train_iters": args.train_iters,
        "periodic_eval_games": args.periodic_eval_games,
        "final_eval_games": args.final_eval_games,
    }
    return [
        {
            **base,
            "name": f"fixedsetup_play_rescnn_{args.train_iters}_seed{args.seed}",
            "setup_mode": "fixed",
            "seed": args.seed,
        },
        {
            **base,
            "name": f"randomautosetup_play_rescnn_{args.train_iters}_seed{args.seed + 1}",
            "setup_mode": "random",
            "seed": args.seed + 1,
        },
        {
            **base,
            "name": f"learnedsetup_full_rescnn_{args.train_iters}_seed{args.seed + 2}",
            "setup_mode": "learned",
            "seed": args.seed + 2,
        },
    ]


def build_command(exp, args):
    if exp["kind"] == "eval":
        out_path = OUT_ROOT / exp["name"] / "baseline_eval.json"
        return [
            str(PYTHON),
            "evaluate_einstein_baseline.py",
            "--checkpoint",
            str(exp["checkpoint"]),
            "--games",
            str(args.eval_games),
            "--minimax-level",
            "2",
            "--model-arch",
            "rescnn",
            "--setup-mode",
            exp["setup_mode"],
            "--out",
            str(out_path),
        ], out_path

    out_dir = OUT_ROOT / exp["name"]
    checkpoint_root = ROOT / "checkpoints_einstein_setup_ablation" / exp["name"]
    return [
        str(PYTHON),
        "train_einstein.py",
        "--setup-mode",
        exp["setup_mode"],
        "--train-iters",
        str(exp["train_iters"]),
        "--eval-every",
        "50",
        "--periodic-eval-games",
        str(exp["periodic_eval_games"]),
        "--periodic-eval-opponents",
        "minimax",
        "--eval-games",
        str(exp["final_eval_games"]),
        "--num-env-runners",
        str(args.num_env_runners),
        "--num-gpus",
        str(args.num_gpus),
        "--model-arch",
        "rescnn",
        "--minimax-train-level",
        "1",
        "--minimax-eval-level",
        "2",
        "--opponent-scheme",
        "minimax_heavy",
        "--history-update-mode",
        "best",
        "--best-selection",
        "minimax_win",
        "--lr",
        "3e-5",
        "--entropy-coeff",
        "0.015",
        "--train-batch-size",
        "4000",
        "--minibatch-size",
        "256",
        "--num-epochs",
        "8",
        "--seed",
        str(exp["seed"]),
        "--checkpoint-root",
        str(checkpoint_root),
        "--output-dir",
        str(out_dir),
    ], out_dir / "final_stats.json"


def load_metrics(path):
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "final_stats" in data:
        stats = data["final_stats"]
    else:
        stats = {
            "random_player": data.get("random_player", {}),
            "heuristic_player": data.get("heuristic_player", {}),
            "expectiminimax_player": data.get("expectiminimax_player", {}),
        }

    out = {}
    for prefix, key in [
        ("random", "random_player"),
        ("heuristic", "heuristic_player"),
        ("minimax", "expectiminimax_player"),
    ]:
        opponent = stats.get(key, {})
        out[f"{prefix}_win_rate"] = opponent.get("win_rate")
        out[f"{prefix}_worst_role_win_rate"] = opponent.get("worst_role_win_rate")
        out[f"{prefix}_non_loss_rate"] = opponent.get("non_loss_rate")
    if "best_checkpoint" in data:
        out["best_checkpoint"] = data.get("best_checkpoint")
    if "best_periodic_minimax_win_rate" in data:
        out["best_periodic_minimax_win_rate"] = data.get(
            "best_periodic_minimax_win_rate"
        )
    return out


def write_summary(rows):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    experiments = []
    if args.only in ("eval", "all"):
        experiments.extend(eval_experiments(args))
    if args.only in ("train", "all"):
        experiments.extend(train_experiments(args))

    rows = []
    for idx, exp in enumerate(experiments, start=1):
        name = exp["name"]
        cmd, result_path = build_command(exp, args)
        log_path = LOG_DIR / f"{idx:02d}_{name}.log"
        start = time.time()
        row = {
            "name": name,
            "kind": exp["kind"],
            "setup_mode": exp["setup_mode"],
            "status": "running",
            "result_path": str(result_path),
            "log_path": str(log_path),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        rows.append(row)
        write_summary(rows)

        result_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as log:
            log.write("COMMAND " + " ".join(cmd) + "\n\n")
            log.flush()
            result = subprocess.run(
                cmd,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )

        row["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        row["duration_min"] = round((time.time() - start) / 60.0, 2)
        row["returncode"] = result.returncode
        row["status"] = "ok" if result.returncode == 0 else "failed"
        row.update(load_metrics(result_path))
        write_summary(rows)

    print(f"summary: {SUMMARY_CSV}")
    return 0 if all(row.get("returncode") == 0 for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
