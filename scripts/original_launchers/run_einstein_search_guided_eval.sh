#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
RUN_TAG="${1:-rescnn_pure_3000_seed7301}"
GAMES="${2:-200}"
DEPTH="${3:-1}"
CHECKPOINT_KIND="${4:-best}"
MODEL_ARCH="${5:-rescnn}"
OPPONENTS="${6:-minimax}"
INCLUDE_POLICY_BASELINE="${INCLUDE_POLICY_BASELINE:-1}"

OUT_DIR="/home/daiganyile/RL/notebook_outputs/${RUN_TAG}/search_guided"
LOG_DIR="/home/daiganyile/RL/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

OUT_JSON="${OUT_DIR}/search_guided_${CHECKPOINT_KIND}_depth${DEPTH}_${GAMES}games.json"
LOG_PATH="${LOG_DIR}/search_guided_${RUN_TAG}_${CHECKPOINT_KIND}_depth${DEPTH}_${GAMES}games.log"
FINAL_STATS="/home/daiganyile/RL/notebook_outputs/${RUN_TAG}/final_stats.json"

echo "========================================"
echo "Einstein search-guided evaluator"
echo "run_tag=${RUN_TAG}"
echo "games=${GAMES}"
echo "depth=${DEPTH}"
echo "checkpoint_kind=${CHECKPOINT_KIND}"
echo "model_arch=${MODEL_ARCH}"
echo "opponents=${OPPONENTS}"
echo "include_policy_baseline=${INCLUDE_POLICY_BASELINE}"
echo "final_stats=${FINAL_STATS}"
echo "out=${OUT_JSON}"
echo "log=${LOG_PATH}"
echo "========================================"

CMD=(
  "${PYTHON_BIN}" evaluate_einstein_search_guided.py
  --from-final-stats "${FINAL_STATS}" \
  --checkpoint-kind "${CHECKPOINT_KIND}" \
  --games "${GAMES}" \
  --search-depth "${DEPTH}" \
  --model-leaf-weight 0.7 \
  --setup-policy model \
  --opponents "${OPPONENTS}" \
  --minimax-level 2 \
  --model-arch "${MODEL_ARCH}" \
  --setup-mode learned \
  --progress-every 20 \
  --out "${OUT_JSON}"
)

if [[ "${INCLUDE_POLICY_BASELINE}" == "1" ]]; then
  CMD+=(--include-policy-baseline)
fi

"${CMD[@]}" 2>&1 | tee "${LOG_PATH}"
