#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

out_dir="notebook_outputs/einstein_cnn_batch"
mkdir -p "$out_dir"
echo $$ > "$out_dir/cnn.pid"

exec /home/daiganyile/miniconda3/envs/RL/bin/python run_einstein_cnn.py \
  > "$out_dir/cnn_launcher.log" 2>&1
