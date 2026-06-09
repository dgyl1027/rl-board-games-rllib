import csv
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/home/daiganyile/RL")
PYTHON = "/home/daiganyile/miniconda3/envs/RL/bin/python"
OUT_ROOT = ROOT / "notebook_outputs"
SUMMARY_PATH = OUT_ROOT / "einstein_overnight_league_summary.csv"
DRY_RUN = "--dry-run" in sys.argv


def run_command(name, cmd):
    print("\n" + "=" * 80, flush=True)
    print(f"START {name}", flush=True)
    print(" ".join(str(x) for x in cmd), flush=True)
    print("=" * 80, flush=True)
    if DRY_RUN:
        print(f"DRY RUN: skipped {name}", flush=True)
        return
    started_at = time.time()
    proc = subprocess.run(cmd, cwd=ROOT)
    elapsed = time.time() - started_at
    print(f"END {name} | returncode={proc.returncode} | elapsed={elapsed / 60:.1f}min", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def best_checkpoint(output_dir):
    eval_csv = output_dir / "eval_history.csv"
    if not eval_csv.exists():
        raise FileNotFoundError(f"No eval_history.csv in {output_dir}")

    best_row = None
    with open(eval_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if "expectiminimax" not in row["opponent_name"]:
                continue
            if not row.get("checkpoint_path"):
                continue
            score = (
                float(row["win_rate"]),
                float(row["worst_role_win_rate"]),
            )
            if best_row is None or score > best_row[0]:
                best_row = (score, row)

    if best_row is None:
        raise RuntimeError(f"No minimax checkpoint rows in {eval_csv}")

    return best_row[1]["checkpoint_path"], best_row[1]


def final_stats_row(tag):
    stats_path = OUT_ROOT / tag / "final_stats.json"
    if not stats_path.exists():
        return {"tag": tag, "final_stats": "missing"}

    with open(stats_path, encoding="utf-8") as f:
        data = json.load(f)

    row = {
        "tag": tag,
        "best_checkpoint": data.get("best_checkpoint"),
        "best_score": data.get("best_score"),
        "final_eval_skipped": data.get("final_eval_skipped", False),
    }
    final = data.get("final_stats") or {}
    for key, prefix in [
        ("random_player", "random"),
        ("heuristic_player", "heuristic"),
        ("expectiminimax_player", "minimax"),
    ]:
        stats = final.get(key) or {}
        row[f"{prefix}_win_rate"] = stats.get("win_rate")
        row[f"{prefix}_worst_role_win_rate"] = stats.get("worst_role_win_rate")
        row[f"{prefix}_non_loss_rate"] = stats.get("non_loss_rate")
    return row


def append_summary(rows):
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(SUMMARY_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"summary: {SUMMARY_PATH}", flush=True)


def train_cmd(
    tag,
    train_iters,
    seed,
    opponent_scheme,
    minimax_train_level,
    lr,
    entropy_coeff,
    eval_games,
    periodic_eval_games,
    restore_checkpoint=None,
    skip_final_eval=False,
    expert_episodes=0,
    expert_epochs=0,
):
    cmd = [
        PYTHON,
        "train_einstein.py",
        "--train-iters",
        str(train_iters),
        "--eval-every",
        "50",
        "--periodic-eval-games",
        str(periodic_eval_games),
        "--periodic-eval-opponents",
        "minimax",
        "--eval-games",
        str(eval_games),
        "--num-env-runners",
        "4",
        "--num-gpus",
        "1",
        "--model-arch",
        "rescnn",
        "--opponent-scheme",
        opponent_scheme,
        "--history-update-mode",
        "best",
        "--best-selection",
        "minimax_win",
        "--minimax-train-level",
        str(minimax_train_level),
        "--minimax-eval-level",
        "2",
        "--lr",
        str(lr),
        "--entropy-coeff",
        str(entropy_coeff),
        "--train-batch-size",
        "4000",
        "--minibatch-size",
        "256",
        "--num-epochs",
        "8",
        "--save-train-every",
        "10",
        "--seed",
        str(seed),
        "--checkpoint-root",
        str(ROOT / f"checkpoints_{tag}"),
        "--output-dir",
        str(OUT_ROOT / tag),
    ]

    if restore_checkpoint:
        cmd.extend(["--restore-checkpoint", str(restore_checkpoint)])
    if skip_final_eval:
        cmd.append("--skip-final-eval")
    if expert_episodes > 0 and expert_epochs > 0:
        cmd.extend(
            [
                "--expert-pretrain-episodes",
                str(expert_episodes),
                "--expert-pretrain-epochs",
                str(expert_epochs),
                "--expert-pretrain-level",
                "1",
                "--expert-pretrain-lr",
                "2e-4",
                "--expert-progress-every",
                "25",
            ]
        )
    return cmd


def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        print(
            "Run the full overnight Einstein league experiment.\n\n"
            "Usage:\n"
            "  python run_einstein_overnight_league.py\n"
            "  python run_einstein_overnight_league.py --dry-run\n\n"
            "Outputs:\n"
            "  notebook_outputs/overnight_*\n"
            "  checkpoints_overnight_*\n"
            "  notebook_outputs/einstein_overnight_league_summary.csv"
        )
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    rows = []

    # Arm A: best-known stable baseline, kept as the overnight control.
    control_tag = "overnight_control_mixed_besthist_seed5101"
    run_command(
        control_tag,
        train_cmd(
            tag=control_tag,
            train_iters=350,
            seed=5101,
            opponent_scheme="mixed",
            minimax_train_level=1,
            lr=3e-5,
            entropy_coeff=0.015,
            eval_games=1200,
            periodic_eval_games=500,
            skip_final_eval=False,
        ),
    )
    if not DRY_RUN:
        rows.append(final_stats_row(control_tag))
        append_summary(rows)

    # Arm B: league curriculum. Warm up on the mixed distribution, then exploit
    # the target minimax with level-2 opponents while random/heuristic/history
    # remain in the pool as anti-overfitting pressure.
    warm_tag = "overnight_league_warm_mixed_seed5201"
    run_command(
        warm_tag,
        train_cmd(
            tag=warm_tag,
            train_iters=250,
            seed=5201,
            opponent_scheme="mixed",
            minimax_train_level=1,
            lr=3e-5,
            entropy_coeff=0.015,
            eval_games=200,
            periodic_eval_games=500,
            skip_final_eval=True,
        ),
    )
    if DRY_RUN:
        print("DRY RUN complete.", flush=True)
        return

    warm_best, warm_best_row = best_checkpoint(OUT_ROOT / warm_tag)
    rows.append(
        {
            "tag": warm_tag,
            "best_checkpoint": warm_best,
            "periodic_minimax_win_rate": warm_best_row["win_rate"],
            "periodic_minimax_worst_role_win_rate": warm_best_row[
                "worst_role_win_rate"
            ],
            "final_eval_skipped": True,
        }
    )
    append_summary(rows)

    exploit_tag = "overnight_league_exploit_l2_seed5201"
    run_command(
        exploit_tag,
        train_cmd(
            tag=exploit_tag,
            train_iters=300,
            seed=5201,
            opponent_scheme="minimax_heavy",
            minimax_train_level=2,
            lr=2e-5,
            entropy_coeff=0.005,
            eval_games=1500,
            periodic_eval_games=500,
            restore_checkpoint=warm_best,
            skip_final_eval=False,
        ),
    )
    rows.append(final_stats_row(exploit_tag))
    append_summary(rows)

    # Arm C: short imitation only as a small control, not as the main bet.
    # It tests whether a light expert warm-start helps without overfitting.
    light_expert_tag = "overnight_light_expert_mixed_seed5301"
    run_command(
        light_expert_tag,
        train_cmd(
            tag=light_expert_tag,
            train_iters=250,
            seed=5301,
            opponent_scheme="mixed",
            minimax_train_level=1,
            lr=3e-5,
            entropy_coeff=0.015,
            eval_games=1000,
            periodic_eval_games=400,
            skip_final_eval=False,
            expert_episodes=300,
            expert_epochs=4,
        ),
    )
    rows.append(final_stats_row(light_expert_tag))
    append_summary(rows)


if __name__ == "__main__":
    main()
