from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_figures" / "einstein_experiments"


COLORS = {
    "blue": "#2F6F9F",
    "green": "#3A8F6A",
    "orange": "#C47A31",
    "red": "#B85C5C",
    "purple": "#7566A0",
    "gray": "#6F7782",
    "yellow": "#C9A227",
}


def pct(values):
    return np.asarray(values, dtype=float) * 100.0


def read_json(path):
    with open(ROOT / path, "r", encoding="utf-8") as f:
        return json.load(f)


def final_stats(path):
    data = read_json(path)
    if "final_stats" in data:
        return data["final_stats"]
    return {
        "random_player": data["random_player"],
        "heuristic_player": data["heuristic_player"],
        "expectiminimax_player": data["expectiminimax_player"],
    }


def stat_row(label, path):
    stats = final_stats(path)
    return {
        "method": label,
        "random": stats["random_player"]["win_rate"],
        "heuristic": stats["heuristic_player"]["win_rate"],
        "minimax": stats["expectiminimax_player"]["win_rate"],
        "random_worst_role": stats["random_player"]["worst_role_win_rate"],
        "heuristic_worst_role": stats["heuristic_player"]["worst_role_win_rate"],
        "minimax_worst_role": stats["expectiminimax_player"]["worst_role_win_rate"],
    }


def alphazero_direct_row(label, path):
    stats = read_json(path)["final_stats"]["direct_policy"]
    return {
        "method": label,
        "random": stats["random_player"]["win_rate"],
        "heuristic": stats["heuristic_player"]["win_rate"],
        "minimax": stats["expectiminimax_player"]["win_rate"],
        "random_worst_role": stats["random_player"]["worst_role_win_rate"],
        "heuristic_worst_role": stats["heuristic_player"]["worst_role_win_rate"],
        "minimax_worst_role": stats["expectiminimax_player"]["worst_role_win_rate"],
    }


def alphazero_mcts_stats():
    return read_json(
        "notebook_outputs/alphazero_like_2w_36x160_64sims_seed9711/"
        "mcts/mcts_best_64sims_depth5_1000games.json"
    )["mcts"]["minimax"]


def savefig(name):
    OUT.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=220, bbox_inches="tight")
    plt.close()


def style_axes(ax, ylabel="Win rate, %"):
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_minimax_learning_curves():
    paths = [
        (
            "ResCNN PPO (3000)",
            "notebook_outputs/rescnn_pure_3000_seed7301/eval_history.csv",
            COLORS["blue"],
        ),
        (
            "BC + PPO",
            "notebook_outputs/bcppo_rescnn_3000_seed9601/eval_history.csv",
            COLORS["orange"],
        ),
    ]
    plt.figure(figsize=(8.4, 4.7))
    ax = plt.gca()
    for label, path, color in paths:
        df = pd.read_csv(ROOT / path)
        df = df[df["opponent_name"].astype(str).str.contains("expectiminimax")]
        ax.plot(
            df["iteration"],
            pct(df["win_rate"]),
            marker="o",
            markersize=3.8,
            linewidth=1.9,
            label=label,
            color=color,
        )
    ax.axhline(50, color=COLORS["gray"], linestyle="--", linewidth=1.1, label="50%")
    ax.set_xlabel("Training iteration")
    ax.set_title("Periodic evaluation against expectiminimax(level=2)")
    ax.set_ylim(20, 58)
    style_axes(ax)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    savefig("figure_1_minimax_learning_curves.png")


def plot_final_method_comparison(summary):
    methods = [
        "MLP PPO",
        "CNN PPO",
        "ResCNN PPO (3000)",
        "Value-guided EI",
        "BC + PPO",
        "Expert-anchored PPO",
        "AlphaZero-like direct",
    ]
    opponents = ["random", "heuristic", "minimax"]
    x = np.arange(len(methods))
    width = 0.25
    plt.figure(figsize=(10.4, 5.0))
    ax = plt.gca()
    for i, opponent in enumerate(opponents):
        ax.bar(
            x + (i - 1) * width,
            pct(summary.set_index("method").loc[methods, opponent]),
            width,
            label=opponent,
            color=[COLORS["green"], COLORS["yellow"], COLORS["red"]][i],
        )
    ax.axhline(50, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=18, ha="right")
    ax.set_ylim(30, 85)
    ax.set_title("Final win rate by opponent")
    style_axes(ax)
    ax.legend(frameon=False, ncol=3)
    savefig("figure_2_final_method_comparison.png")


def plot_architecture_comparison(summary):
    rows = summary[
        summary["method"].isin(
            [
                "MLP PPO",
                "CNN PPO",
                "CNN heavy",
                "CNN best-history",
                "ResCNN PPO (3000)",
            ]
        )
    ].copy()
    plt.figure(figsize=(8.6, 4.4))
    ax = plt.gca()
    ax.bar(rows["method"], pct(rows["minimax"]), color=COLORS["blue"], label="overall")
    ax.scatter(
        rows["method"],
        pct(rows["minimax_worst_role"]),
        color=COLORS["red"],
        zorder=4,
        label="worst role",
    )
    ax.axhline(50, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels(rows["method"], rotation=18, ha="right")
    ax.set_ylim(30, 52)
    ax.set_title("Architecture and opponent-pool variants vs minimax(level=2)")
    style_axes(ax)
    ax.legend(frameon=False)
    savefig("figure_3_architecture_comparison.png")


def plot_setup_ablation():
    df = pd.read_csv(ROOT / "notebook_outputs/einstein_setup_ablation/summary.csv")
    label_map = {
        "fixed": "fixed setup",
        "random": "random setup",
        "learned": "learned setup",
    }
    df["label"] = df["setup_mode"].map(label_map)
    opponents = [
        ("random_win_rate", "random", COLORS["green"]),
        ("heuristic_win_rate", "heuristic", COLORS["yellow"]),
        ("minimax_win_rate", "minimax", COLORS["red"]),
    ]
    x = np.arange(len(df))
    width = 0.25
    plt.figure(figsize=(8.2, 4.7))
    ax = plt.gca()
    for i, (col, label, color) in enumerate(opponents):
        ax.bar(x + (i - 1) * width, pct(df[col]), width, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], rotation=12, ha="right")
    ax.set_ylim(30, 82)
    ax.set_title("Setup-mode ablation")
    style_axes(ax)
    ax.legend(frameon=False, ncol=3)
    savefig("figure_4_setup_ablation.png")


def plot_value_iteration():
    eval_df = pd.read_csv(ROOT / "notebook_outputs/einstein_value_iter_scratch_10x600/eval_history.csv")
    target_df = pd.read_csv(ROOT / "notebook_outputs/einstein_value_iter_scratch_10x600/target_summary.csv")
    cycles = np.arange(1, len(eval_df) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    axes[0].plot(cycles, pct(eval_df["win_rate"]), marker="o", color=COLORS["red"])
    axes[0].axhline(50, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    axes[0].set_title("Evaluation win rate")
    axes[0].set_xlabel("Expert-iteration cycle")
    axes[0].set_ylim(30, 52)
    style_axes(axes[0])

    axes[1].plot(
        target_df["cycle"],
        target_df["mean_search_value"],
        marker="o",
        color=COLORS["purple"],
        label="search value",
    )
    axes[1].plot(
        target_df["cycle"],
        target_df["mean_episode_outcome"],
        marker="s",
        color=COLORS["green"],
        label="episode outcome",
    )
    axes[1].set_title("Training targets")
    axes[1].set_xlabel("Expert-iteration cycle")
    style_axes(axes[1], ylabel="Mean target")
    axes[1].legend(frameon=False)
    savefig("figure_5_value_guided_iteration.png")


def plot_minimax_level_gap():
    level1 = final_stats("notebook_outputs/bcppo_rescnn_3000_seed9601/final_stats_minimax_level1.json")[
        "expectiminimax_player"
    ]
    level2 = final_stats("notebook_outputs/bcppo_rescnn_3000_seed9601/final_stats.json")[
        "expectiminimax_player"
    ]
    labels = ["level=1", "level=2"]
    overall = [level1["win_rate"], level2["win_rate"]]
    first = [level1["first_win_rate"], level2["first_win_rate"]]
    second = [level1["second_win_rate"], level2["second_win_rate"]]
    x = np.arange(len(labels))
    width = 0.25
    plt.figure(figsize=(6.9, 4.4))
    ax = plt.gca()
    ax.bar(x - width, pct(overall), width, label="overall", color=COLORS["blue"])
    ax.bar(x, pct(first), width, label="first", color=COLORS["green"])
    ax.bar(x + width, pct(second), width, label="second", color=COLORS["orange"])
    ax.axhline(50, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(35, 55)
    ax.set_title("Control evaluation against weaker minimax")
    style_axes(ax)
    ax.legend(frameon=False, ncol=3)
    savefig("figure_6_minimax_level_gap.png")


def phase_to_x(phase):
    if phase == "initial":
        return 0
    match = re.search(r"(\d+)", str(phase))
    return int(match.group(1)) if match else 0


def plot_expert_accuracy():
    df = pd.read_csv(ROOT / "notebook_outputs/bcppo_rescnn_3000_seed9601/expert_pretrain_history.csv")
    last_epoch = df.sort_values(["phase", "epoch"]).groupby("phase").tail(1).copy()
    last_epoch["x"] = last_epoch["phase"].map(phase_to_x)
    last_epoch = last_epoch.sort_values("x")
    plt.figure(figsize=(8.5, 4.5))
    ax = plt.gca()
    ax.plot(
        last_epoch["x"],
        pct(last_epoch["val_action_acc"]),
        marker="o",
        linewidth=1.8,
        color=COLORS["purple"],
    )
    ax.set_xlabel("PPO iteration of DAgger refresh (0 = initial BC)")
    ax.set_ylim(42, 62)
    ax.set_title("Minimax imitation validation accuracy")
    style_axes(ax, ylabel="Action accuracy, %")
    savefig("figure_7_expert_imitation_accuracy.png")


def plot_rolewise_bcppo():
    stats = final_stats("notebook_outputs/bcppo_rescnn_3000_seed9601/final_stats.json")
    labels = ["random", "heuristic", "minimax L2"]
    keys = ["random_player", "heuristic_player", "expectiminimax_player"]
    first = [stats[k]["first_win_rate"] for k in keys]
    second = [stats[k]["second_win_rate"] for k in keys]
    x = np.arange(len(labels))
    width = 0.34
    plt.figure(figsize=(7.5, 4.6))
    ax = plt.gca()
    ax.bar(x - width / 2, pct(first), width, label="first", color=COLORS["green"])
    ax.bar(x + width / 2, pct(second), width, label="second", color=COLORS["orange"])
    ax.axhline(50, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(35, 85)
    ax.set_title("BC + PPO final role-wise evaluation")
    style_axes(ax)
    ax.legend(frameon=False)
    savefig("figure_8_bcppo_rolewise.png")


def plot_expert_anchored_suite():
    df = pd.read_csv(ROOT / "notebook_outputs/expert_anchored_overnight_980x/summary.csv")
    df["label"] = df["variant"].map(
        {
            "cnn_teacher_conservative": "CNN teacher",
            "cnn_mixedrollin_conservative": "CNN mixed roll-in",
            "rescnn_teacher_tight": "ResCNN teacher",
        }
    ).fillna(df["variant"])
    x = np.arange(len(df))
    width = 0.28
    plt.figure(figsize=(8.8, 4.7))
    ax = plt.gca()
    ax.bar(
        x - width,
        pct(df["random_win_rate"]),
        width,
        label="random",
        color=COLORS["green"],
    )
    ax.bar(
        x,
        pct(df["heuristic_win_rate"]),
        width,
        label="heuristic",
        color=COLORS["yellow"],
    )
    ax.bar(
        x + width,
        pct(df["minimax_win_rate"]),
        width,
        label="minimax L2",
        color=COLORS["red"],
    )
    ax.scatter(
        x + width,
        pct(df["minimax_worst_role"]),
        color="#3A3A3A",
        zorder=5,
        label="minimax worst role",
    )
    ax.axhline(50, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], rotation=12, ha="right")
    ax.set_ylim(30, 82)
    ax.set_title("Expert-anchored PPO variants")
    style_axes(ax)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    savefig("figure_9_expert_anchored_ppo.png")


def plot_alphazero_learning_curve():
    df = pd.read_csv(
        ROOT
        / "notebook_outputs/alphazero_like_2w_36x160_64sims_seed9711/az_eval_history.csv"
    )
    plt.figure(figsize=(8.6, 4.6))
    ax = plt.gca()
    ax.plot(
        df["cycle"],
        pct(df["win_rate"]),
        marker="o",
        markersize=3.8,
        linewidth=1.9,
        color=COLORS["blue"],
        label="overall",
    )
    ax.plot(
        df["cycle"],
        pct(df["worst_role_win_rate"]),
        marker="s",
        markersize=3.4,
        linewidth=1.6,
        color=COLORS["red"],
        label="worst role",
    )
    best_overall = df.loc[df["win_rate"].astype(float).idxmax()]
    best_worst = df.loc[df["worst_role_win_rate"].astype(float).idxmax()]
    ax.scatter(
        [best_overall["cycle"]],
        [best_overall["win_rate"] * 100.0],
        s=58,
        color=COLORS["green"],
        zorder=5,
        label=f"best overall: c{int(best_overall['cycle'])}",
    )
    ax.scatter(
        [best_worst["cycle"]],
        [best_worst["worst_role_win_rate"] * 100.0],
        s=58,
        color=COLORS["orange"],
        zorder=5,
        label=f"best robust: c{int(best_worst['cycle'])}",
    )
    ax.axhline(50, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.set_xlabel("AlphaZero-like cycle")
    ax.set_ylim(30, 58)
    ax.set_title("AlphaZero-like periodic evaluation vs expectiminimax(level=2)")
    style_axes(ax)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    savefig("figure_10_alphazero_learning_curve.png")


def plot_alphazero_mcts_comparison(summary):
    alpha_direct = alphazero_direct_row(
        "AlphaZero-like direct",
        "notebook_outputs/alphazero_like_2w_36x160_64sims_seed9711/final_stats.json",
    )
    alpha_mcts = alphazero_mcts_stats()
    rows = [
        (
            "ResCNN PPO\npolicy",
            summary.set_index("method").loc["ResCNN PPO (3000)", "minimax"],
            summary.set_index("method").loc["ResCNN PPO (3000)", "minimax_worst_role"],
        ),
        (
            "BC + PPO\npolicy",
            summary.set_index("method").loc["BC + PPO", "minimax"],
            summary.set_index("method").loc["BC + PPO", "minimax_worst_role"],
        ),
        (
            "AlphaZero-like\npolicy",
            alpha_direct["minimax"],
            alpha_direct["minimax_worst_role"],
        ),
        (
            "AlphaZero-like\n+ MCTS",
            alpha_mcts["win_rate"],
            alpha_mcts["worst_role_win_rate"],
        ),
    ]
    labels = [row[0] for row in rows]
    overall = [row[1] for row in rows]
    worst = [row[2] for row in rows]
    x = np.arange(len(labels))
    width = 0.34
    plt.figure(figsize=(8.6, 4.8))
    ax = plt.gca()
    ax.bar(
        x - width / 2,
        pct(overall),
        width,
        label="overall",
        color=COLORS["blue"],
    )
    ax.bar(
        x + width / 2,
        pct(worst),
        width,
        label="worst role",
        color=COLORS["red"],
    )
    ax.axhline(50, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(35, 60)
    ax.set_title("Policy-only agents vs neural-guided MCTS inference")
    style_axes(ax)
    ax.legend(frameon=False, ncol=2)

    for xpos, value in zip(x - width / 2, pct(overall)):
        ax.text(xpos, value + 0.7, f"{value:.1f}", ha="center", va="bottom", fontsize=8.7)
    for xpos, value in zip(x + width / 2, pct(worst)):
        ax.text(xpos, value + 0.7, f"{value:.1f}", ha="center", va="bottom", fontsize=8.7)

    savefig("figure_11_alphazero_mcts_comparison.png")


def plot_alphazero_training_diagnostics():
    train_df = pd.read_csv(
        ROOT
        / "notebook_outputs/alphazero_like_2w_36x160_64sims_seed9711/az_train_history.csv"
    )
    target_df = pd.read_csv(
        ROOT
        / "notebook_outputs/alphazero_like_2w_36x160_64sims_seed9711/az_target_summary.csv"
    )
    last_epoch = train_df.sort_values(["phase", "epoch"]).groupby("phase").tail(1).copy()
    last_epoch["cycle"] = last_epoch["phase"].map(phase_to_x)
    last_epoch = last_epoch.sort_values("cycle")
    target_df = target_df.sort_values("cycle")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    axes[0].plot(
        last_epoch["cycle"],
        pct(last_epoch["train_hard_action_acc"]),
        marker="o",
        color=COLORS["purple"],
        label="train",
    )
    axes[0].plot(
        last_epoch["cycle"],
        pct(last_epoch["val_hard_action_acc"]),
        marker="s",
        color=COLORS["green"],
        label="validation",
    )
    axes[0].set_title("MCTS policy-target fitting")
    axes[0].set_xlabel("Cycle")
    axes[0].set_ylim(50, 82)
    style_axes(axes[0], ylabel="Hard-action accuracy, %")
    axes[0].legend(frameon=False)

    axes[1].plot(
        target_df["cycle"],
        target_df["mean_policy_target_entropy"],
        marker="o",
        color=COLORS["orange"],
    )
    axes[1].set_title("MCTS target entropy")
    axes[1].set_xlabel("Cycle")
    style_axes(axes[1], ylabel="Entropy")
    savefig("figure_12_alphazero_training_diagnostics.png")


def build_summary():
    rows = [
        stat_row(
            "MLP PPO",
            "notebook_outputs/einstein_cnn_batch/mlp_mixed_seed808_300_cpu/final_stats.json",
        ),
        stat_row(
            "CNN PPO",
            "notebook_outputs/einstein_cnn_batch/cnn_mixed_seed808_300_gpu/final_stats.json",
        ),
        stat_row(
            "CNN heavy",
            "notebook_outputs/einstein_cnn_batch/cnn_heavy_seed808_300_gpu/final_stats.json",
        ),
        stat_row(
            "CNN best-history",
            "notebook_outputs/einstein_cnn_batch/cnn_besthist_seed808_300_gpu/final_stats.json",
        ),
        stat_row(
            "ResCNN PPO (3000)",
            "notebook_outputs/rescnn_pure_3000_seed7301/final_stats.json",
        ),
        stat_row(
            "Value-guided EI",
            "notebook_outputs/einstein_value_iter_scratch_10x600/final_stats.json",
        ),
        stat_row(
            "BC + PPO",
            "notebook_outputs/bcppo_rescnn_3000_seed9601/final_stats.json",
        ),
        stat_row(
            "Expert-anchored PPO",
            "notebook_outputs/expert_anchored_overnight_980x/rescnn_teacher_tight/final_stats.json",
        ),
        alphazero_direct_row(
            "AlphaZero-like direct",
            "notebook_outputs/alphazero_like_2w_36x160_64sims_seed9711/final_stats.json",
        ),
    ]
    summary = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "einstein_experiment_summary.csv", index=False)
    return summary


def main():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
        }
    )
    summary = build_summary()
    plot_minimax_learning_curves()
    plot_final_method_comparison(summary)
    plot_architecture_comparison(summary)
    plot_setup_ablation()
    plot_value_iteration()
    plot_minimax_level_gap()
    plot_expert_accuracy()
    plot_rolewise_bcppo()
    plot_expert_anchored_suite()
    plot_alphazero_learning_curve()
    plot_alphazero_mcts_comparison(summary)
    plot_alphazero_training_diagnostics()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
