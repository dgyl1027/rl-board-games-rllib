#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
ITERS="${1:-3000}"
SEED="${2:-9601}"
TAG="${3:-bcppo_rescnn_${ITERS}_seed${SEED}}"
EXPERT_EPISODES="${4:-1500}"
REFRESH_EVERY="${5:-100}"
REFRESH_EPISODES="${6:-200}"

echo "========================================"
echo "Einstein BC -> PPO long run"
echo "iters=${ITERS}"
echo "seed=${SEED}"
echo "tag=${TAG}"
echo "expert_episodes=${EXPERT_EPISODES}"
echo "refresh_every=${REFRESH_EVERY}"
echo "refresh_episodes=${REFRESH_EPISODES}"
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
  --entropy-coeff 0.012 \
  --train-batch-size 4000 \
  --minibatch-size 512 \
  --num-epochs 8 \
  --expert-pretrain-episodes "${EXPERT_EPISODES}" \
  --expert-pretrain-epochs 10 \
  --expert-pretrain-batch-size 512 \
  --expert-pretrain-lr 2e-4 \
  --expert-pretrain-level 2 \
  --expert-rollin-policy teacher \
  --expert-rollin-teacher-prob 0.5 \
  --expert-value-loss-coeff 0.2 \
  --expert-label-smoothing 0.03 \
  --expert-progress-every 25 \
  --expert-refresh-every "${REFRESH_EVERY}" \
  --expert-refresh-episodes "${REFRESH_EPISODES}" \
  --expert-refresh-epochs 2 \
  --expert-refresh-rollin-policy mixed \
  --seed "${SEED}" \
  --checkpoint-root "/home/daiganyile/RL/checkpoints_${TAG}" \
  --output-dir "/home/daiganyile/RL/notebook_outputs/${TAG}"
