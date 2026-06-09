import json
import subprocess
import sys
import time
from pathlib import Path


PYTHON = Path("/home/daiganyile/miniconda3/envs/RL/bin/python")
ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "notebook_outputs" / "einstein_overnight_batch"
LOG_DIR = OUT_ROOT / "logs"
SUMMARY_PATH = OUT_ROOT / "run_summary.json"


EXPERIMENTS = [
    {
        "name": "baseline_seed101_500",
        "train_iters": 500,
        "seed": 101,
        "minimax_train_level": 1,
        "train_batch_size": 4000,
        "minibatch_size": 256,
        "eval_every": 50,
        "periodic_eval_games": 300,
        "eval_games": 1000,
    },
    {
        "name": "baseline_seed202_500",
        "train_iters": 500,
        "seed": 202,
        "minimax_train_level": 1,
        "train_batch_size": 4000,
        "minibatch_size": 256,
        "eval_every": 50,
        "periodic_eval_games": 300,
        "eval_games": 1000,
    },
    {
        "name": "baseline_seed303_500",
        "train_iters": 500,
        "seed": 303,
        "minimax_train_level": 1,
        "train_batch_size": 4000,
        "minibatch_size": 256,
        "eval_every": 50,
        "periodic_eval_games": 300,
        "eval_games": 1000,
    },
    {
        "name": "level2_seed101_500",
        "train_iters": 500,
        "seed": 101,
        "minimax_train_level": 2,
        "train_batch_size": 4000,
        "minibatch_size": 256,
        "eval_every": 50,
        "periodic_eval_games": 300,
        "eval_games": 1000,
    },
    {
        "name": "batch8000_seed101_500",
        "train_iters": 500,
        "seed": 101,
        "minimax_train_level": 1,
        "train_batch_size": 8000,
        "minibatch_size": 512,
        "eval_every": 50,
        "periodic_eval_games": 300,
        "eval_games": 1000,
    },
    {
        "name": "baseline_seed404_1000",
        "train_iters": 1000,
        "seed": 404,
        "minimax_train_level": 1,
        "train_batch_size": 4000,
        "minibatch_size": 256,
        "eval_every": 50,
        "periodic_eval_games": 300,
        "eval_games": 1500,
    },
]


def build_command(exp):
    checkpoint_root = ROOT / "checkpoints_einstein_overnight_batch" / exp["name"]
    output_dir = OUT_ROOT / exp["name"]
    return [
        str(PYTHON),
        "train_einstein.py",
        "--train-iters",
        str(exp["train_iters"]),
        "--eval-every",
        str(exp["eval_every"]),
        "--periodic-eval-games",
        str(exp["periodic_eval_games"]),
        "--eval-games",
        str(exp["eval_games"]),
        "--num-env-runners",
        "4",
        "--minimax-train-level",
        str(exp["minimax_train_level"]),
        "--minimax-eval-level",
        "2",
        "--train-batch-size",
        str(exp["train_batch_size"]),
        "--minibatch-size",
        str(exp["minibatch_size"]),
        "--seed",
        str(exp["seed"]),
        "--checkpoint-root",
        str(checkpoint_root),
        "--output-dir",
        str(output_dir),
    ]


def write_summary(records):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "started_at": STARTED_AT,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "records": records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    for idx, exp in enumerate(EXPERIMENTS, start=1):
        name = exp["name"]
        log_path = LOG_DIR / f"{idx:02d}_{name}.log"
        cmd = build_command(exp)
        start = time.time()
        record = {
            "name": name,
            "command": cmd,
            "log_path": str(log_path),
            "status": "running",
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        records.append(record)
        write_summary(records)

        with open(log_path, "w", encoding="utf-8") as log:
            log.write(f"START {record['started_at']}\n")
            log.write("COMMAND " + " ".join(cmd) + "\n\n")
            log.flush()
            result = subprocess.run(
                cmd,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )

        record["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        record["duration_s"] = round(time.time() - start, 2)
        record["returncode"] = result.returncode
        record["status"] = "completed" if result.returncode == 0 else "failed"
        write_summary(records)

    return 0 if all(r.get("returncode") == 0 for r in records) else 1


STARTED_AT = time.strftime("%Y-%m-%d %H:%M:%S")


if __name__ == "__main__":
    sys.exit(main())
