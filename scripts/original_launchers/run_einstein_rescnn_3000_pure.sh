#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
ITERS="${1:-3000}"
SEED="${2:-7301}"
TAG="${3:-rescnn_sched_${ITERS}_seed${SEED}}"
LOG_DIR="/home/daiganyile/RL/logs"
LOG_PATH="${LOG_DIR}/${TAG}.log"
ENTROPY_SCHEDULE="${ENTROPY_SCHEDULE:-0:0.005,500000:0.001,1500000:0.0}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "========================================"
echo "Einstein ResCNN PPO run with entropy schedule"
echo "iters=${ITERS}"
echo "seed=${SEED}"
echo "tag=${TAG}"
echo "log=${LOG_PATH}"
echo "entropy_schedule=${ENTROPY_SCHEDULE}"
echo "========================================"

"${PYTHON_BIN}" train_einstein.py \
  --setup-mode learned \
  --train-iters "${ITERS}" \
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
  --lr 3e-5 \
  --entropy-coeff 0.005 \
  --entropy-coeff-schedule "${ENTROPY_SCHEDULE}" \
  --train-batch-size 4000 \
  --minibatch-size 512 \
  --num-epochs 8 \
  --seed "${SEED}" \
  --checkpoint-root "/home/daiganyile/RL/checkpoints_${TAG}" \
  --output-dir "/home/daiganyile/RL/notebook_outputs/${TAG}"
