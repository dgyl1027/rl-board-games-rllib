# Einstein RL Training Code

This package contains the current Einstein training code used for RL vs.
expectiminimax/minimax-style baseline experiments.

Main files:

- `einstein_env.py`: multi-agent Einstein environment.
- `einstein_minimax_utils.py`: adapter from the environment observation/action
  format to the deterministic expectiminimax search baseline.
- `train_einstein.py`: PPO training entry point. It supports MLP/CNN policies,
  mixed/minimax-heavy/minimax-only opponent pools, history opponents, and
  checkpoint selection by minimax performance.
- `evaluate_einstein_baseline.py`: restore a checkpoint and evaluate it against
  random, heuristic, and expectiminimax opponents.
- `search_baselines/`: deterministic game logic and expectiminimax baseline.
- `run_einstein_*.py` / `run_einstein_*.sh`: reproducible batch scripts used for
  recent experiments.
- `EINSTEIN_RESULTS_SUMMARY.md`: compact table of completed experiment results.
- `EINSTEIN_RESULTS_SUMMARY.csv`: machine-readable version of the same results.

Example training command:

```bash
python train_einstein.py \
  --train-iters 300 \
  --eval-every 50 \
  --periodic-eval-games 300 \
  --eval-games 1000 \
  --num-env-runners 4 \
  --model-arch cnn \
  --num-gpus 1 \
  --opponent-scheme minimax_heavy \
  --history-update-mode current \
  --best-selection minimax_win \
  --minimax-train-level 1 \
  --minimax-eval-level 2 \
  --checkpoint-root ./checkpoints_einstein_example \
  --output-dir ./notebook_outputs/einstein_example
```

Example evaluation command:

```bash
python evaluate_einstein_baseline.py \
  --checkpoint ./checkpoints_einstein_example/iter_0150 \
  --model-arch cnn \
  --games 1000 \
  --minimax-level 2 \
  --out ./notebook_outputs/einstein_example/eval.json
```
