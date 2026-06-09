#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

PYTHON_BIN="/home/daiganyile/miniconda3/envs/RL/bin/python"
CYCLES="${1:-24}"
SELF_PLAY_GAMES="${2:-120}"
SIMULATIONS="${3:-64}"
DEPTH="${4:-5}"
SEED="${5:-9701}"
TAG="${6:-alphazero_like_${CYCLES}x${SELF_PLAY_GAMES}_${SIMULATIONS}sims_seed${SEED}}"
SELF_PLAY_WORKERS="${SELF_PLAY_WORKERS:-2}"
WORKER_TORCH_THREADS="${WORKER_TORCH_THREADS:-1}"
NUM_GPUS="${NUM_GPUS:-0}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore::DeprecationWarning}"

RESTORE_CHECKPOINT="${RESTORE_CHECKPOINT:-/home/daiganyile/RL/checkpoints_rescnn_pure_3000_seed7301/iter_0600}"
if [[ ! -d "${RESTORE_CHECKPOINT}" ]]; then
  echo "RESTORE_CHECKPOINT not found, running from scratch: ${RESTORE_CHECKPOINT}"
  RESTORE_ARGS=()
else
  RESTORE_ARGS=(--restore-checkpoint "${RESTORE_CHECKPOINT}")
fi

LOG_DIR="/home/daiganyile/RL/logs"
OUT_DIR="/home/daiganyile/RL/notebook_outputs/${TAG}"
CKPT_DIR="/home/daiganyile/RL/checkpoints_${TAG}"
LOG_PATH="${LOG_DIR}/${TAG}.log"
mkdir -p "${LOG_DIR}" "${OUT_DIR}" "${CKPT_DIR}"

echo "========================================"
echo "Einstein AlphaZero-like overnight run"
echo "cycles=${CYCLES}"
echo "self_play_games=${SELF_PLAY_GAMES}"
echo "simulations=${SIMULATIONS}"
echo "depth=${DEPTH}"
echo "seed=${SEED}"
echo "tag=${TAG}"
echo "self_play_workers=${SELF_PLAY_WORKERS}"
echo "worker_torch_threads=${WORKER_TORCH_THREADS}"
echo "num_gpus=${NUM_GPUS}"
echo "restore_checkpoint=${RESTORE_CHECKPOINT}"
echo "output=${OUT_DIR}"
echo "checkpoints=${CKPT_DIR}"
echo "log=${LOG_PATH}"
echo "========================================"

"${PYTHON_BIN}" train_einstein_alphazero_like.py \
  --setup-mode learned \
  "${RESTORE_ARGS[@]}" \
  --cycles "${CYCLES}" \
  --self-play-games "${SELF_PLAY_GAMES}" \
  --mcts-simulations "${SIMULATIONS}" \
  --mcts-depth "${DEPTH}" \
  --c-puct 1.25 \
  --model-leaf-weight 0.75 \
  --policy-temperature 1.0 \
  --temperature-drop-step 8 \
  --root-dirichlet-alpha 0.35 \
  --root-exploration-frac 0.25 \
  --replay-buffer-size 6000 \
  --train-epochs 4 \
  --batch-size 256 \
  --lr 5e-5 \
  --value-loss-coeff 0.8 \
  --periodic-eval-games 200 \
  --final-eval-games 1000 \
  --final-mcts-games 200 \
  --minimax-level 2 \
  --num-env-runners 0 \
  --num-gpus "${NUM_GPUS}" \
  --self-play-workers "${SELF_PLAY_WORKERS}" \
  --worker-torch-threads "${WORKER_TORCH_THREADS}" \
  --setup-policy model \
  --seed "${SEED}" \
  --checkpoint-root "${CKPT_DIR}" \
  --output-dir "${OUT_DIR}" \
  --progress-every 20 \
  2>&1 | tee -a "${LOG_PATH}"
