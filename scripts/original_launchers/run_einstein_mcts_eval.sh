#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
RUN_TAG="${1:-rescnn_pure_3000_seed7301}"
GAMES="${2:-50}"
SIMULATIONS="${3:-64}"
MAX_DEPTH="${4:-6}"
CHECKPOINT_KIND="${5:-best}"
OPPONENTS_ARG="${6:-minimax}"
MODEL_ARCH="${7:-rescnn}"
INCLUDE_POLICY_BASELINE="${INCLUDE_POLICY_BASELINE:-0}"
SEED="${SEED:-24680}"
C_PUCT="${C_PUCT:-1.25}"
MODEL_LEAF_WEIGHT="${MODEL_LEAF_WEIGHT:-0.75}"
SELECT_BY="${SELECT_BY:-visits}"

OUT_DIR="/home/daiganyile/RL/notebook_outputs/${RUN_TAG}/mcts"
LOG_DIR="/home/daiganyile/RL/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

OUT_JSON="${OUT_DIR}/mcts_${CHECKPOINT_KIND}_${SIMULATIONS}sims_depth${MAX_DEPTH}_${GAMES}games.json"
LOG_PATH="${LOG_DIR}/mcts_${RUN_TAG}_${CHECKPOINT_KIND}_${SIMULATIONS}sims_depth${MAX_DEPTH}_${GAMES}games.log"
FINAL_STATS="/home/daiganyile/RL/notebook_outputs/${RUN_TAG}/final_stats.json"

echo "========================================"
echo "Einstein MCTS inference evaluator"
echo "run_tag=${RUN_TAG}"
echo "games=${GAMES}"
echo "simulations=${SIMULATIONS}"
echo "max_depth=${MAX_DEPTH}"
echo "checkpoint_kind=${CHECKPOINT_KIND}"
echo "model_arch=${MODEL_ARCH}"
echo "opponents=${OPPONENTS_ARG}"
echo "include_policy_baseline=${INCLUDE_POLICY_BASELINE}"
echo "seed=${SEED}"
echo "c_puct=${C_PUCT}"
echo "model_leaf_weight=${MODEL_LEAF_WEIGHT}"
echo "select_by=${SELECT_BY}"
echo "final_stats=${FINAL_STATS}"
echo "out=${OUT_JSON}"
echo "log=${LOG_PATH}"
echo "========================================"

CMD=(
  "${PYTHON_BIN}" evaluate_einstein_mcts.py
  --from-final-stats "${FINAL_STATS}"
  --checkpoint-kind "${CHECKPOINT_KIND}"
  --games "${GAMES}"
  --simulations "${SIMULATIONS}"
  --max-depth "${MAX_DEPTH}"
  --c-puct "${C_PUCT}"
  --model-leaf-weight "${MODEL_LEAF_WEIGHT}"
  --setup-policy model
  --select-by "${SELECT_BY}"
  --opponents "${OPPONENTS_ARG}"
  --minimax-level 2
  --model-arch "${MODEL_ARCH}"
  --setup-mode learned
  --seed "${SEED}"
  --progress-every 10
  --out "${OUT_JSON}"
)

if [[ "${INCLUDE_POLICY_BASELINE}" == "1" ]]; then
  CMD+=(--include-policy-baseline)
fi

"${CMD[@]}" 2>&1 | tee "${LOG_PATH}"
