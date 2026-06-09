import json
import subprocess
import sys
import time
from pathlib import Path


PYTHON = Path("/home/daiganyile/miniconda3/envs/RL/bin/python")
ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "notebook_outputs" / "einstein_rescnn_batch"
LOG_DIR = OUT_ROOT / "logs"
SUMMARY_PATH = OUT_ROOT / "run_summary.json"


EXPERIMENTS = [
    {
        "name": "rescnn_mixed_seed909_300_gpu",
        "opponent_scheme": "mixed",
        "history_update_mode": "current",
        "train_iters": 300,
        "seed": 909,
        "lr": 5e-5,
        "entropy_coeff": 0.02,
    },
    {
        "name": "rescnn_heavy_seed909_300_gpu",
        "opponent_scheme": "minimax_heavy",
        "history_update_mode": "current",
        "train_iters": 300,
        "seed": 909,
        "lr": 5e-5,
        "entropy_coeff": 0.02,
    },
    {
        "name": "rescnn_besthist_seed909_300_gpu",
        "opponent_scheme": "mixed",
        "history_update_mode": "best",
        "train_iters": 300,
        "seed": 909,
        "lr": 5e-5,
        "entropy_coeff": 0.02,
    },
    {
        "name": "rescnn_heavy_seed1001_500_gpu",
        "opponent_scheme": "minimax_heavy",
        "history_update_mode": "best",
        "train_iters": 500,
        "seed": 1001,
        "lr": 3e-5,
        "entropy_coeff": 0.015,
    },
]


def build_command(exp):
    checkpoint_root = ROOT / "checkpoints_einstein_rescnn_batch" / exp["name"]
    output_dir = OUT_ROOT / exp["name"]
    return [
        str(PYTHON),
        "train_einstein.py",
        "--train-iters",
        str(exp["train_iters"]),
        "--eval-every",
        "25",
        "--periodic-eval-games",
        "300",
        "--eval-games",
        "1000",
        "--num-env-runners",
        "4",
        "--num-gpus",
        "1",
        "--model-arch",
        "rescnn",
        "--minimax-train-level",
        "1",
        "--minimax-eval-level",
        "2",
        "--opponent-scheme",
        exp["opponent_scheme"],
        "--history-update-mode",
        exp["history_update_mode"],
        "--best-selection",
        "minimax_win",
        "--lr",
        str(exp["lr"]),
        "--entropy-coeff",
        str(exp["entropy_coeff"]),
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
