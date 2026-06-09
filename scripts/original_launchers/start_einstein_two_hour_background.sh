#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

out_dir="notebook_outputs/einstein_two_hour_batch"
mkdir -p "$out_dir"

setsid bash run_einstein_two_hour.sh >/dev/null 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$out_dir/two_hour_background.pid"
echo "$pid"
