#!/usr/bin/env bash
set -u

cd /home/daiganyile/RL
mkdir -p notebook_outputs/einstein_overnight_batch/logs

echo $$ > notebook_outputs/einstein_overnight_batch/overnight.pid
exec /home/daiganyile/miniconda3/envs/RL/bin/python run_einstein_overnight.py \
  > notebook_outputs/einstein_overnight_batch/overnight_launcher.log 2>&1
