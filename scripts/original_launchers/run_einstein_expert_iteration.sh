#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
ITERS="${1:-500}"
SEED="${2:-2026}"
TAG="${3:-expert_rescnn_${ITERS}_seed${SEED}}"
EXPERT_EPISODES="${4:-400}"
EXPERT_LEVEL="${5:-2}"

"${PYTHON_BIN}" train_einstein.py \
  --train-iters "${ITERS}" \
  --eval-every 50 \
  --periodic-eval-games 500 \
  --periodic-eval-opponents minimax \
  --eval-games 1500 \
  --num-env-runners 4 \
  --num-gpus 1 \
  --model-arch rescnn \
  --opponent-scheme mixed \
  --history-update-mode best \
  --best-selection minimax_win \
  --minimax-train-level 1 \
  --minimax-eval-level 2 \
  --lr 3e-5 \
  --entropy-coeff 0.02 \
  --train-batch-size 4000 \
  --minibatch-size 256 \
  --num-epochs 8 \
  --expert-pretrain-episodes "${EXPERT_EPISODES}" \
  --expert-pretrain-epochs 8 \
  --expert-pretrain-batch-size 512 \
  --expert-pretrain-lr 3e-4 \
  --expert-pretrain-level "${EXPERT_LEVEL}" \
  --expert-rollin-policy teacher \
  --expert-rollin-teacher-prob 0.5 \
  --expert-value-loss-coeff 0.25 \
  --expert-label-smoothing 0.05 \
  --expert-progress-every 25 \
  --expert-refresh-every 50 \
  --expert-refresh-episodes 150 \
  --expert-refresh-epochs 2 \
  --expert-refresh-rollin-policy mixed \
  --seed "${SEED}" \
  --checkpoint-root "/home/daiganyile/RL/checkpoints_${TAG}" \
  --output-dir "/home/daiganyile/RL/notebook_outputs/${TAG}"
