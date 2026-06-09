#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

/home/daiganyile/miniconda3/envs/RL/bin/python train_einstein_value_iteration.py \
  --setup-mode learned \
  --cycles 10 \
  --states-per-cycle 600 \
  --rollin-episodes 420 \
  --sample-prob 0.6 \
  --train-epochs 5 \
  --batch-size 256 \
  --lr 1e-4 \
  --value-loss-coeff 0.7 \
  --policy-temperature 0.22 \
  --model-leaf-weight 0.75 \
  --model-leaf-weight-start 0.15 \
  --model-leaf-weight-end 0.75 \
  --outcome-value-weight 0.35 \
  --opponent-level 2 \
  --rollin-minimax-level 1 \
  --rollin-policy mixed \
  --opponent-response-policy minimax \
  --periodic-eval-games 300 \
  --final-eval-games 1200 \
  --num-env-runners 0 \
  --num-gpus 1 \
  --seed 9401 \
  --checkpoint-root /home/daiganyile/RL/checkpoints_einstein_value_iter_scratch_10x600 \
  --output-dir /home/daiganyile/RL/notebook_outputs/einstein_value_iter_scratch_10x600 \
  "$@"
