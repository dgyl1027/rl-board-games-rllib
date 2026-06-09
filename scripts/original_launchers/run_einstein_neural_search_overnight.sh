#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
ITERS="${1:-3000}"
SEED="${2:-8401}"
TAG="${3:-neural_search_bcppo_rescnn_${ITERS}_seed${SEED}}"
EXPERT_EPISODES="${4:-1500}"
REFRESH_EVERY="${5:-100}"
REFRESH_EPISODES="${6:-200}"

LOG_DIR="/home/daiganyile/RL/logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/${TAG}.log"

echo "========================================"
echo "Einstein neural-guided search overnight pipeline"
echo "stage 1: fresh BC+PPO ResCNN training"
echo "stage 2: search-guided inference evaluation"
echo "iters=${ITERS}"
echo "seed=${SEED}"
echo "tag=${TAG}"
echo "expert_episodes=${EXPERT_EPISODES}"
echo "refresh_every=${REFRESH_EVERY}"
echo "refresh_episodes=${REFRESH_EPISODES}"
echo "log=${MAIN_LOG}"
echo "========================================"

while pgrep -f "/home/daiganyile/miniconda3/envs/RL/bin/python train_einstein.py" >/dev/null; do
  echo "[wait] another train_einstein.py process is still running; checking again in 60s..."
  sleep 60
done

{
  echo "===== TRAIN START $(date '+%F %T') ====="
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
  echo "===== TRAIN END $(date '+%F %T') ====="

  echo "===== SEARCH-GUIDED EVAL: depth=1, minimax, 1000 games ====="
  INCLUDE_POLICY_BASELINE=1 bash run_einstein_search_guided_eval.sh \
    "${TAG}" 1000 1 best rescnn minimax

  echo "===== SEARCH-GUIDED EVAL: depth=1, random+heuristic, 500 games each ====="
  INCLUDE_POLICY_BASELINE=1 bash run_einstein_search_guided_eval.sh \
    "${TAG}" 500 1 best rescnn random,heuristic

  echo "===== SEARCH-GUIDED EVAL: depth=2, minimax, 300 games ====="
  INCLUDE_POLICY_BASELINE=0 bash run_einstein_search_guided_eval.sh \
    "${TAG}" 300 2 best rescnn minimax

  echo "===== PIPELINE END $(date '+%F %T') ====="
} 2>&1 | tee -a "${MAIN_LOG}"
