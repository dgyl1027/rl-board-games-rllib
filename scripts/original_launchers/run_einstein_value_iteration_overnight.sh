#!/usr/bin/env bash
set -euo pipefail

cd /home/daiganyile/RL

/home/daiganyile/miniconda3/envs/RL/bin/python train_einstein_value_iteration.py \
  --setup-mode learned \
  --restore-checkpoint /home/daiganyile/RL/checkpoints_einstein_rescnn_main_500/iter_0175 \
  --cycles 8 \
  --states-per-cycle 500 \
  --rollin-episodes 320 \
  --sample-prob 0.55 \
  --train-epochs 4 \
  --batch-size 256 \
  --lr 7e-5 \
  --value-loss-coeff 0.6 \
  --policy-temperature 0.18 \
  --model-leaf-weight 0.75 \
  --outcome-value-weight 0.25 \
  --opponent-level 2 \
  --rollin-minimax-level 1 \
  --rollin-policy mixed \
  --opponent-response-policy minimax \
  --periodic-eval-games 300 \
  --final-eval-games 1200 \
  --num-env-runners 0 \
  --num-gpus 1 \
  --seed 9301 \
  --checkpoint-root /home/daiganyile/RL/checkpoints_einstein_value_iter_frombest_8x500 \
  --output-dir /home/daiganyile/RL/notebook_outputs/einstein_value_iter_frombest_8x500 \
  "$@"
