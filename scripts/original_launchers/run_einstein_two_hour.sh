#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

out_dir="notebook_outputs/einstein_two_hour_batch"
mkdir -p "$out_dir"
echo $$ > "$out_dir/two_hour.pid"

exec /home/daiganyile/miniconda3/envs/RL/bin/python run_einstein_two_hour.py \
  > "$out_dir/two_hour_launcher.log" 2>&1
