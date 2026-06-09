#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
CYCLES="${1:-12}"
STATES_PER_CYCLE="${2:-800}"
SEED="${3:-9701}"
TAG="${4:-value_search_guided_${CYCLES}x${STATES_PER_CYCLE}_seed${SEED}}"

LOG_DIR="/home/daiganyile/RL/logs"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/${TAG}.log"

echo "========================================"
echo "Einstein value-trained neural-guided search overnight pipeline"
echo "stage 1: train ResCNN policy-value network on search/value targets"
echo "stage 2: evaluate best checkpoint with search-guided inference"
echo "cycles=${CYCLES}"
echo "states_per_cycle=${STATES_PER_CYCLE}"
echo "seed=${SEED}"
echo "tag=${TAG}"
echo "log=${MAIN_LOG}"
echo "========================================"

while pgrep -f "/home/daiganyile/miniconda3/envs/RL/bin/python train_einstein.py" >/dev/null; do
  echo "[wait] PPO training is still running; checking again in 60s..."
  sleep 60
done

{
  echo "===== VALUE-TARGET TRAIN START $(date '+%F %T') ====="
  "${PYTHON_BIN}" train_einstein_value_iteration.py \
    --setup-mode learned \
    --cycles "${CYCLES}" \
    --states-per-cycle "${STATES_PER_CYCLE}" \
    --rollin-episodes 520 \
    --sample-prob 0.65 \
    --train-epochs 6 \
    --batch-size 256 \
    --lr 8e-5 \
    --value-loss-coeff 0.8 \
    --policy-temperature 0.18 \
    --model-leaf-weight 0.75 \
    --model-leaf-weight-start 0.10 \
    --model-leaf-weight-end 0.80 \
    --outcome-value-weight 0.20 \
    --opponent-level 2 \
    --rollin-minimax-level 1 \
    --rollin-policy mixed \
    --opponent-response-policy minimax \
    --periodic-eval-games 300 \
    --final-eval-games 1200 \
    --num-env-runners 0 \
    --num-gpus 1 \
    --seed "${SEED}" \
    --checkpoint-root "/home/daiganyile/RL/checkpoints_${TAG}" \
    --output-dir "/home/daiganyile/RL/notebook_outputs/${TAG}"
  echo "===== VALUE-TARGET TRAIN END $(date '+%F %T') ====="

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
