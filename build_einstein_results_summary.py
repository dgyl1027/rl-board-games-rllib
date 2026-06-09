import csv
import json
import re
from datetime import datetime
from pathlib import Path


ROOT = Path("/home/daiganyile/RL")
OUT_MD = ROOT / "EINSTEIN_RESULTS_SUMMARY.md"
OUT_CSV = ROOT / "EINSTEIN_RESULTS_SUMMARY.csv"

INCLUDE_BATCHES = {
    "einstein_300",
    "einstein_300_v2",
    "einstein_300_v3",
    "einstein_overnight_batch",
    "einstein_two_hour_batch",
    "einstein_cnn_batch",
}


def load_run_summaries():
    summaries = {}
    for summary in (ROOT / "notebook_outputs").glob("*/run_summary.json"):
        batch = summary.parent.name
        try:
            data = json.load(open(summary, encoding="utf-8"))
        except Exception:
            continue
        for rec in data.get("records", []):
            summaries[(batch, rec.get("name"))] = rec
    return summaries


def arg_value(command, flag, default=""):
    if not isinstance(command, list):
        return default
    try:
        idx = command.index(flag)
        return command[idx + 1]
    except (ValueError, IndexError):
        return default


def pct(value):
    if value is None or value == "":
        return ""
    return f"{100 * float(value):.1f}%"


def stat(stats, key, default=None):
    return stats.get(key, default) if isinstance(stats, dict) else default


def collect_rows():
    run_summaries = load_run_summaries()
    rows = []

    for path in sorted((ROOT / "notebook_outputs").glob("*/**/final_stats.json")):
        rel = path.relative_to(ROOT / "notebook_outputs")
        batch = rel.parts[0]
        if batch not in INCLUDE_BATCHES:
            continue

        run = path.parent.name if len(rel.parts) > 1 else batch
        try:
            data = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue

        final_stats = data.get("final_stats", {})
        rec = run_summaries.get((batch, run), {})
        command = rec.get("command", [])

        random_stats = final_stats.get("random_player", {})
        heuristic_stats = final_stats.get("heuristic_player", {})
        minimax_stats = final_stats.get("expectiminimax_player", {})

        train_iters = arg_value(command, "--train-iters", "")
        if not train_iters:
            match = re.search(r"_(\d+)$", run)
            train_iters = match.group(1) if match else ""

        rows.append(
            {
                "batch": batch,
                "run": run,
                "model_arch": data.get("model_arch")
                or arg_value(command, "--model-arch", "mlp"),
                "opponent_scheme": data.get("opponent_scheme")
                or arg_value(command, "--opponent-scheme", "mixed/default"),
                "history_update_mode": data.get("history_update_mode")
                or arg_value(command, "--history-update-mode", "current/default"),
                "best_selection": data.get("best_selection")
                or arg_value(command, "--best-selection", "robust/default"),
                "seed": arg_value(command, "--seed", ""),
                "train_iters": train_iters,
                "num_gpus": arg_value(command, "--num-gpus", ""),
                "minimax_train_level": arg_value(command, "--minimax-train-level", ""),
                "minimax_eval_level": arg_value(command, "--minimax-eval-level", "2"),
                "best_checkpoint": data.get("best_checkpoint", ""),
                "random_win_rate": stat(random_stats, "win_rate"),
                "heuristic_win_rate": stat(heuristic_stats, "win_rate"),
                "minimax_win_rate": stat(minimax_stats, "win_rate"),
                "minimax_first_win_rate": stat(minimax_stats, "first_win_rate"),
                "minimax_second_win_rate": stat(minimax_stats, "second_win_rate"),
                "minimax_worst_role_win_rate": stat(
                    minimax_stats, "worst_role_win_rate"
                ),
                "duration_s": rec.get("duration_s", ""),
                "status": rec.get("status", "completed"),
            }
        )

    rows.sort(
        key=lambda row: (
            float(row["minimax_win_rate"] or 0),
            float(row["minimax_worst_role_win_rate"] or 0),
        ),
        reverse=True,
    )
    return rows


def write_csv(rows):
    if not rows:
        return

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows):
    lines = [
        "# Einstein Experiment Results Summary",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "The table reports final evaluation of the selected best checkpoint for each completed Einstein experiment. Win rates are evaluated against random, heuristic, and expectiminimax/minimax-style opponents. Experiments marked smoke/test are excluded.",
        "",
        "## Summary Table",
        "",
    ]

    headers = [
        "Batch",
        "Run",
        "Arch",
        "Opponent pool",
        "History",
        "Selection",
        "Seed",
        "Iters",
        "GPU",
        "Random",
        "Heuristic",
        "Minimax",
        "Minimax first",
        "Minimax second",
        "Minimax worst role",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")

    for row in rows:
        values = [
            row["batch"],
            row["run"],
            row["model_arch"],
            row["opponent_scheme"],
            row["history_update_mode"],
            row["best_selection"],
            row["seed"],
            row["train_iters"],
            row["num_gpus"],
            pct(row["random_win_rate"]),
            pct(row["heuristic_win_rate"]),
            pct(row["minimax_win_rate"]),
            pct(row["minimax_first_win_rate"]),
            pct(row["minimax_second_win_rate"]),
            pct(row["minimax_worst_role_win_rate"]),
        ]
        values = [str(value).replace("|", "/") for value in values]
        lines.append("| " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "## Current Best Runs By Minimax Win Rate",
            "",
        ]
    )
    for idx, row in enumerate(rows[:5], 1):
        lines.append(
            f"{idx}. {row['run']} ({row['batch']}): minimax {pct(row['minimax_win_rate'])}, "
            f"worst-role {pct(row['minimax_worst_role_win_rate'])}, "
            f"random {pct(row['random_win_rate'])}, heuristic {pct(row['heuristic_win_rate'])}."
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- minimax here refers to the teacher deterministic expectiminimax-style bot through einstein_minimax_utils.py.",
            "- No checkpoints or large output directories are included in the code zip; this file and the CSV are compact summaries of the completed runs.",
            "- Some older runs predate the model_arch and best_selection command-line arguments; they are labeled with default/inferred values.",
        ]
    )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    rows = collect_rows()
    write_csv(rows)
    write_markdown(rows)

    print(OUT_MD)
    print(OUT_CSV)
    print(f"rows={len(rows)}")
    print("top rows:")
    for row in rows[:8]:
        print(
            row["run"],
            pct(row["minimax_win_rate"]),
            pct(row["minimax_worst_role_win_rate"]),
            row["batch"],
        )


if __name__ == "__main__":
    main()
