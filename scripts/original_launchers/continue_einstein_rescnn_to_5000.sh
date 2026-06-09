#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
FROM_TAG="${1:-rescnn_pure_3000_seed7301}"
EXTRA_ITERS="${2:-2000}"
SEED="${3:-7301}"
CHECKPOINT_KIND="${4:-final}"
TAG="${5:-rescnn_pure_5000_from_${FROM_TAG}_${CHECKPOINT_KIND}}"
LOG_DIR="/home/daiganyile/RL/logs"
LOG_PATH="${LOG_DIR}/${TAG}.log"

FINAL_STATS="/home/daiganyile/RL/notebook_outputs/${FROM_TAG}/final_stats.json"

if [[ ! -f "${FINAL_STATS}" ]]; then
  echo "Cannot find final_stats.json: ${FINAL_STATS}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

RESTORE_CHECKPOINT="$("${PYTHON_BIN}" - "${FINAL_STATS}" "${CHECKPOINT_KIND}" <<'PY'
import json
import sys

path = sys.argv[1]
kind = sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

if kind == "best":
    checkpoint = data.get("best_checkpoint")
elif kind == "final":
    checkpoint = data.get("final_checkpoint")
else:
    raise SystemExit("CHECKPOINT_KIND must be 'final' or 'best'")

if not checkpoint:
    raise SystemExit(f"No {kind}_checkpoint found in {path}")
print(checkpoint)
PY
)"

echo "========================================"
echo "Einstein pure ResCNN PPO continuation"
echo "from_tag=${FROM_TAG}"
echo "restore_kind=${CHECKPOINT_KIND}"
echo "restore_checkpoint=${RESTORE_CHECKPOINT}"
echo "extra_iters=${EXTRA_ITERS}"
echo "seed=${SEED}"
echo "new_tag=${TAG}"
echo "log=${LOG_PATH}"
echo "========================================"

"${PYTHON_BIN}" train_einstein.py \
  --setup-mode learned \
  --restore-checkpoint "${RESTORE_CHECKPOINT}" \
  --train-iters "${EXTRA_ITERS}" \
  --eval-every 100 \
  --periodic-eval-games 400 \
  --periodic-eval-opponents minimax \
  --eval-games 1500 \
  --save-train-every 25 \
  --num-env-runners 6 \
  --num-gpus 1 \
  --model-arch rescnn \
  --opponent-scheme minimax_heavy \
  --history-update-mode best \
  --best-selection minimax_worst \
  --minimax-train-level 1 \
  --minimax-eval-level 2 \
  --lr 2e-5 \
  --entropy-coeff 0.012 \
  --train-batch-size 4000 \
  --minibatch-size 512 \
  --num-epochs 8 \
  --seed "${SEED}" \
  --checkpoint-root "/home/daiganyile/RL/checkpoints_${TAG}" \
  --output-dir "/home/daiganyile/RL/notebook_outputs/${TAG}"
