import csv
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/home/daiganyile/RL")
PYTHON = "/home/daiganyile/miniconda3/envs/RL/bin/python"
OUT_ROOT = ROOT / "notebook_outputs"
SUMMARY_PATH = OUT_ROOT / "einstein_search_br_overnight_summary.csv"
TIME_BUDGET_SECONDS = 7.5 * 60 * 60
DRY_RUN = "--dry-run" in sys.argv


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_best_existing_checkpoint():
    best = None
    for eval_csv in OUT_ROOT.glob("*/eval_history.csv"):
        # Avoid choosing checkpoints from a half-finished search-BR overnight.
        if eval_csv.parent.name.startswith("searchbr_overnight_"):
            continue
        try:
            rows = read_csv_rows(eval_csv)
        except Exception:
            continue
        for row in rows:
            if "expectiminimax" not in row.get("opponent_name", ""):
                continue
            checkpoint = row.get("checkpoint_path")
            if not checkpoint or not checkpoint.startswith("/"):
                continue
            source_text = f"{checkpoint} {eval_csv}".lower()
            if "rescnn" not in source_text:
                continue
            try:
                total_games = (
                    int(float(row.get("wins") or 0))
                    + int(float(row.get("draws") or 0))
                    + int(float(row.get("losses") or 0))
                )
            except ValueError:
                total_games = 0
            if total_games < 200:
                continue
            try:
                if not Path(checkpoint).exists():
                    continue
            except OSError:
                continue
            try:
                score = (
                    float(row.get("win_rate") or 0.0),
                    float(row.get("worst_role_win_rate") or 0.0),
                )
            except ValueError:
                continue
            if best is None or score > best[0]:
                best = (score, checkpoint, str(eval_csv), row)
    return best


def final_stats_row(tag):
    stats_path = OUT_ROOT / tag / "final_stats.json"
    row = {"tag": tag, "final_stats_path": str(stats_path)}
    if not stats_path.exists():
        row["status"] = "missing_final_stats"
        return row
    with open(stats_path, encoding="utf-8") as f:
        data = json.load(f)
    row["status"] = "ok"
    row["best_checkpoint"] = data.get("best_checkpoint")
    row["best_periodic_minimax_win_rate"] = data.get(
        "best_periodic_minimax_win_rate"
    )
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


def write_summary(rows):
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"summary: {SUMMARY_PATH}", flush=True)


def command_for_experiment(exp, restore_checkpoint):
    tag = exp["tag"]
    cmd = [
        PYTHON,
        "train_einstein_search_br.py",
        "--search-rounds",
        str(exp["search_rounds"]),
        "--states-per-round",
        str(exp["states_per_round"]),
        "--rollin-episodes",
        str(exp["rollin_episodes"]),
        "--rollouts-per-action",
        str(exp["rollouts_per_action"]),
        "--max-rollout-steps",
        str(exp["max_rollout_steps"]),
        "--search-train-epochs",
        str(exp["search_train_epochs"]),
        "--search-batch-size",
        str(exp["search_batch_size"]),
        "--search-lr",
        str(exp["search_lr"]),
        "--search-value-loss-coeff",
        str(exp["value_loss_coeff"]),
        "--policy-temperature",
        str(exp["policy_temperature"]),
        "--own-rollout-policy",
        exp["own_rollout_policy"],
        "--rollin-policy",
        exp["rollin_policy"],
        "--opponent-level",
        "2",
        "--rollin-minimax-level",
        "1",
        "--ppo-iters",
        str(exp["ppo_iters"]),
        "--ppo-eval-every",
        "50",
        "--ppo-periodic-eval-games",
        str(exp["periodic_eval_games"]),
        "--final-eval-games",
        str(exp["final_eval_games"]),
        "--num-env-runners",
        "4",
        "--num-gpus",
        "1",
        "--opponent-scheme",
        exp["opponent_scheme"],
        "--ppo-lr",
        str(exp["ppo_lr"]),
        "--entropy-coeff",
        str(exp["entropy_coeff"]),
        "--seed",
        str(exp["seed"]),
        "--checkpoint-root",
        str(ROOT / f"checkpoints_{tag}"),
        "--output-dir",
        str(OUT_ROOT / tag),
    ]
    if restore_checkpoint:
        cmd.extend(["--restore-checkpoint", restore_checkpoint])
    return cmd


def run_experiment(exp, restore_checkpoint):
    cmd = command_for_experiment(exp, restore_checkpoint)
    print("\n" + "=" * 88, flush=True)
    print(f"START {exp['tag']}", flush=True)
    print(" ".join(str(part) for part in cmd), flush=True)
    print("=" * 88, flush=True)
    if DRY_RUN:
        print("DRY RUN: skipped", flush=True)
        return
    started_at = time.time()
    proc = subprocess.run(cmd, cwd=ROOT)
    elapsed = time.time() - started_at
    print(
        f"END {exp['tag']} | returncode={proc.returncode} | "
        f"elapsed={elapsed / 60:.1f}min",
        flush=True,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        print(
            "Run overnight search-improved best-response experiments.\n\n"
            "Usage:\n"
            "  python run_einstein_search_br_overnight.py\n"
            "  python run_einstein_search_br_overnight.py --dry-run\n\n"
            "Outputs:\n"
            "  notebook_outputs/searchbr_overnight_*\n"
            "  checkpoints_searchbr_overnight_*\n"
            "  notebook_outputs/einstein_search_br_overnight_summary.csv"
        )
        return

    best = find_best_existing_checkpoint()
    restore_checkpoint = None
    if best is not None:
        score, checkpoint, source_csv, row = best
        restore_checkpoint = checkpoint
        print(
            "Best existing checkpoint found:\n"
            f"  checkpoint={checkpoint}\n"
            f"  score={score}\n"
            f"  source={source_csv}",
            flush=True,
        )
    else:
        print("No existing checkpoint found; restore-based arms will start fresh.", flush=True)

    experiments = [
        {
            "tag": "searchbr_overnight_frombest_balanced_seed6201",
            "use_restore": True,
            "seed": 6201,
            "search_rounds": 5,
            "states_per_round": 100,
            "rollin_episodes": 140,
            "rollouts_per_action": 6,
            "max_rollout_steps": 55,
            "search_train_epochs": 4,
            "search_batch_size": 128,
            "search_lr": 2e-4,
            "value_loss_coeff": 0.35,
            "policy_temperature": 0.25,
            "own_rollout_policy": "mixed",
            "rollin_policy": "mixed",
            "ppo_iters": 90,
            "periodic_eval_games": 500,
            "final_eval_games": 1200,
            "opponent_scheme": "minimax_heavy",
            "ppo_lr": 2e-5,
            "entropy_coeff": 0.008,
        },
        {
            "tag": "searchbr_overnight_frombest_deeper_seed6202",
            "use_restore": True,
            "seed": 6202,
            "search_rounds": 4,
            "states_per_round": 80,
            "rollin_episodes": 120,
            "rollouts_per_action": 10,
            "max_rollout_steps": 75,
            "search_train_epochs": 4,
            "search_batch_size": 128,
            "search_lr": 1.5e-4,
            "value_loss_coeff": 0.45,
            "policy_temperature": 0.18,
            "own_rollout_policy": "model",
            "rollin_policy": "mixed",
            "ppo_iters": 90,
            "periodic_eval_games": 500,
            "final_eval_games": 1200,
            "opponent_scheme": "minimax_heavy",
            "ppo_lr": 1.5e-5,
            "entropy_coeff": 0.006,
        },
        {
            "tag": "searchbr_overnight_scratch_hard_seed6203",
            "use_restore": False,
            "seed": 6203,
            "search_rounds": 5,
            "states_per_round": 100,
            "rollin_episodes": 140,
            "rollouts_per_action": 8,
            "max_rollout_steps": 60,
            "search_train_epochs": 4,
            "search_batch_size": 128,
            "search_lr": 2e-4,
            "value_loss_coeff": 0.35,
            "policy_temperature": 0.08,
            "own_rollout_policy": "mixed",
            "rollin_policy": "mixed",
            "ppo_iters": 100,
            "periodic_eval_games": 500,
            "final_eval_games": 1000,
            "opponent_scheme": "mixed",
            "ppo_lr": 2e-5,
            "entropy_coeff": 0.012,
        },
        {
            "tag": "searchbr_overnight_frombest_searchonly_seed6204",
            "use_restore": True,
            "seed": 6204,
            "search_rounds": 6,
            "states_per_round": 100,
            "rollin_episodes": 140,
            "rollouts_per_action": 8,
            "max_rollout_steps": 60,
            "search_train_epochs": 4,
            "search_batch_size": 128,
            "search_lr": 1.5e-4,
            "value_loss_coeff": 0.45,
            "policy_temperature": 0.20,
            "own_rollout_policy": "mixed",
            "rollin_policy": "mixed",
            "ppo_iters": 0,
            "periodic_eval_games": 500,
            "final_eval_games": 1200,
            "opponent_scheme": "minimax_heavy",
            "ppo_lr": 2e-5,
            "entropy_coeff": 0.008,
        },
    ]

    rows = []
    started_all = time.time()
    for exp in experiments:
        elapsed_all = time.time() - started_all
        if elapsed_all > TIME_BUDGET_SECONDS:
            print(
                f"Time budget reached after {elapsed_all / 3600:.2f}h; "
                f"skipping {exp['tag']}",
                flush=True,
            )
            rows.append({"tag": exp["tag"], "status": "skipped_time_budget"})
            write_summary(rows)
            continue

        restore = restore_checkpoint if exp["use_restore"] else None
        if exp["use_restore"] and restore is None:
            print(f"{exp['tag']}: restore requested but unavailable; starting fresh.")
        run_experiment(exp, restore)
        if not DRY_RUN:
            rows.append(final_stats_row(exp["tag"]))
            write_summary(rows)

    if DRY_RUN:
        print("DRY RUN complete.", flush=True)


if __name__ == "__main__":
    main()
