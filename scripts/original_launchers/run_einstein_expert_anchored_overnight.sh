#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
SUITE_TAG="${1:-expert_anchored_overnight_980x}"
LOG_DIR="/home/daiganyile/RL/logs"
OUT_ROOT="/home/daiganyile/RL/notebook_outputs/${SUITE_TAG}"
CKPT_ROOT="/home/daiganyile/RL/checkpoints_${SUITE_TAG}"
SUITE_LOG="${LOG_DIR}/${SUITE_TAG}.log"
SUMMARY_CSV="${OUT_ROOT}/summary.csv"

mkdir -p "${LOG_DIR}" "${OUT_ROOT}" "${CKPT_ROOT}"

echo "========================================"
echo "Einstein Expert-anchored PPO overnight suite"
echo "Research question:"
echo "  Can expectiminimax behavior cloning stabilize PPO in a stochastic board game?"
echo "Agent goal:"
echo "  Select the checkpoint with the best minimax worst-role win rate."
echo "suite_tag=${SUITE_TAG}"
echo "output_root=${OUT_ROOT}"
echo "checkpoint_root=${CKPT_ROOT}"
echo "log=${SUITE_LOG}"
echo "========================================"

while pgrep -f "/home/daiganyile/miniconda3/envs/RL/bin/python train_einstein.py" >/dev/null; do
  echo "[wait] another train_einstein.py process is still running; checking again in 60s..."
  sleep 60
done

run_variant() {
  local name="$1"
  local arch="$2"
  local seed="$3"
  local iters="$4"
  local expert_episodes="$5"
  local rollin_policy="$6"
  local teacher_prob="$7"
  local refresh_every="$8"
  local refresh_episodes="$9"
  local lr="${10}"
  local entropy="${11}"
  local clip="${12}"
  local kl_coeff="${13}"
  local kl_target="${14}"
  local vf_loss="${15}"
  local epochs="${16}"

  local tag="${SUITE_TAG}_${name}"
  local out_dir="${OUT_ROOT}/${name}"
  local ckpt_dir="${CKPT_ROOT}/${name}"
  local log_path="${LOG_DIR}/${tag}.log"

  mkdir -p "${out_dir}" "${ckpt_dir}"

  echo ""
  echo "========================================"
  echo "START VARIANT ${name}"
  echo "arch=${arch} seed=${seed} iters=${iters}"
  echo "expert_episodes=${expert_episodes} rollin=${rollin_policy} teacher_prob=${teacher_prob}"
  echo "refresh_every=${refresh_every} refresh_episodes=${refresh_episodes}"
  echo "lr=${lr} entropy=${entropy} clip=${clip} kl_coeff=${kl_coeff} kl_target=${kl_target} vf_loss=${vf_loss}"
  echo "out_dir=${out_dir}"
  echo "ckpt_dir=${ckpt_dir}"
  echo "log=${log_path}"
  echo "========================================"

  "${PYTHON_BIN}" train_einstein.py \
    --setup-mode learned \
    --train-iters "${iters}" \
    --eval-every 100 \
    --periodic-eval-games 500 \
    --periodic-eval-opponents minimax \
    --eval-games 1500 \
    --save-train-every 25 \
    --num-env-runners 6 \
    --num-gpus 1 \
    --model-arch "${arch}" \
    --opponent-scheme minimax_heavy \
    --history-update-mode best \
    --best-selection minimax_worst \
    --early-stop-patience-evals 5 \
    --early-stop-min-iters 500 \
    --minimax-train-level 1 \
    --minimax-eval-level 2 \
    --lr "${lr}" \
    --entropy-coeff "${entropy}" \
    --clip-param "${clip}" \
    --use-kl-loss \
    --kl-coeff "${kl_coeff}" \
    --kl-target "${kl_target}" \
    --vf-loss-coeff "${vf_loss}" \
    --vf-clip-param 5.0 \
    --grad-clip 0.5 \
    --train-batch-size 4000 \
    --minibatch-size 512 \
    --num-epochs "${epochs}" \
    --expert-pretrain-episodes "${expert_episodes}" \
    --expert-pretrain-epochs 12 \
    --expert-pretrain-batch-size 512 \
    --expert-pretrain-lr 2e-4 \
    --expert-pretrain-level 2 \
    --expert-rollin-policy "${rollin_policy}" \
    --expert-rollin-teacher-prob "${teacher_prob}" \
    --expert-value-loss-coeff 0.25 \
    --expert-label-smoothing 0.03 \
    --expert-progress-every 25 \
    --expert-refresh-every "${refresh_every}" \
    --expert-refresh-episodes "${refresh_episodes}" \
    --expert-refresh-epochs 2 \
    --expert-refresh-rollin-policy mixed \
    --seed "${seed}" \
    --checkpoint-root "${ckpt_dir}" \
    --output-dir "${out_dir}" \
    2>&1 | tee "${log_path}"
}

{
  echo "===== SUITE START $(date '+%F %T') ====="

  # Most promising final-result family from previous experiments:
  # CNN + best-history, now anchored by minimax behavior cloning and conservative PPO.
  run_variant "cnn_teacher_conservative" "cnn" 9801 1600 2200 "teacher" 0.80 100 160 2e-5 0.006 0.08 0.30 0.010 0.70 6

  # Same architecture, broader roll-in states for imitation. This checks whether
  # the expert warm start overfits teacher-vs-teacher positions.
  run_variant "cnn_mixedrollin_conservative" "cnn" 9802 1600 2200 "mixed" 0.70 100 160 2e-5 0.006 0.08 0.30 0.010 0.70 6

  # Larger spatial model. Previous long ResCNN PPO drifted; here it is anchored
  # and clipped more tightly.
  run_variant "rescnn_teacher_tight" "rescnn" 9803 1400 1800 "teacher" 0.80 100 140 1.5e-5 0.005 0.06 0.40 0.008 0.80 5

  echo "===== BUILD SUMMARY $(date '+%F %T') ====="
  "${PYTHON_BIN}" - "${OUT_ROOT}" "${SUMMARY_CSV}" <<'PY'
import csv
import json
import sys
from pathlib import Path

out_root = Path(sys.argv[1])
summary_csv = Path(sys.argv[2])

rows = []
for final_stats in sorted(out_root.glob("*/final_stats.json")):
    with open(final_stats, "r", encoding="utf-8") as f:
        data = json.load(f)
    final = data.get("final_stats", {})
    mm = final.get("expectiminimax_player", {})
    rnd = final.get("random_player", {})
    heu = final.get("heuristic_player", {})
    expert = data.get("expert_pretrain", {})
    ppo = data.get("ppo_constraints", {})
    early = data.get("early_stopping", {})
    rows.append({
        "variant": final_stats.parent.name,
        "model_arch": data.get("model_arch"),
        "random_win_rate": rnd.get("win_rate"),
        "heuristic_win_rate": heu.get("win_rate"),
        "minimax_win_rate": mm.get("win_rate"),
        "minimax_worst_role": mm.get("worst_role_win_rate"),
        "best_score": data.get("best_score"),
        "best_win_rate_tiebreak": data.get("best_win_rate"),
        "best_checkpoint": data.get("best_checkpoint"),
        "early_stop_triggered": early.get("triggered"),
        "early_stop_iteration": early.get("iteration"),
        "expert_episodes": expert.get("episodes"),
        "expert_rollin": expert.get("rollin_policy"),
        "lr": data.get("lr"),
        "entropy_coeff": data.get("entropy_coeff"),
        "clip_param": ppo.get("clip_param"),
        "kl_coeff": ppo.get("kl_coeff"),
        "kl_target": ppo.get("kl_target"),
    })

summary_csv.parent.mkdir(parents=True, exist_ok=True)
fields = [
    "variant",
    "model_arch",
    "random_win_rate",
    "heuristic_win_rate",
    "minimax_win_rate",
    "minimax_worst_role",
    "best_score",
    "best_win_rate_tiebreak",
    "best_checkpoint",
    "early_stop_triggered",
    "early_stop_iteration",
    "expert_episodes",
    "expert_rollin",
    "lr",
    "entropy_coeff",
    "clip_param",
    "kl_coeff",
    "kl_target",
]
with open(summary_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print(f"summary saved to {summary_csv}")
for row in sorted(rows, key=lambda x: (x["minimax_worst_role"] or -1), reverse=True):
    print(row)
PY

  echo "===== SUITE END $(date '+%F %T') ====="
} 2>&1 | tee -a "${SUITE_LOG}"
