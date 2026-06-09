#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

out_dir="notebook_outputs/einstein_next_batch"
mkdir -p "$out_dir"
echo $$ > "$out_dir/next.pid"

exec /home/daiganyile/miniconda3/envs/RL/bin/python run_einstein_next.py \
  > "$out_dir/next_launcher.log" 2>&1
