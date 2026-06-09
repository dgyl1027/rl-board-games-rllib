#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

out_dir="notebook_outputs/einstein_rescnn_batch"
mkdir -p "$out_dir"
echo $$ > "$out_dir/rescnn.pid"

exec /home/daiganyile/miniconda3/envs/RL/bin/python run_einstein_rescnn.py \
  > "$out_dir/rescnn_launcher.log" 2>&1
