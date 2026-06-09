# Reinforcement Learning for Stochastic Turn-Based Games

Code accompanying the thesis experiments on reinforcement learning for
turn-based games with stochastic elements.

## Contents

- `tictactoe_env.py`, `train_tictactoe.py`: Tic-Tac-Toe multi-agent environment
  and PPO training code.
- `train_tictactoe_reward_sweep_overnight.py`: reward sweep for draw rewards in
  Tic-Tac-Toe.
- `einstein_env.py`: multi-agent Einstein Wuerfelt Nicht environment.
- `train_einstein.py`: main PPO training script for Einstein.
- `train_einstein_search_br.py`, `train_einstein_value_iteration.py`: additional
  search-guided and value-guided experiments.
- `train_einstein_alphazero_like.py`: AlphaZero-like self-play with MCTS targets.
- `evaluate_einstein_baseline.py`, `evaluate_einstein_search_guided.py`,
  `evaluate_einstein_mcts.py`: evaluation scripts.
- `search_baselines/`: deterministic game/search baselines.
- `results/figures/`: compact figures used in the thesis and defense slides.
- `scripts/original_launchers/`: original long-run shell launchers; paths inside
  them may need local adjustment before use.

## Quick Start

Install dependencies in a Python 3.11 environment:

```bash
pip install -r requirements.txt
```

Run a short Tic-Tac-Toe training example:

```bash
python train_tictactoe.py --help
```

Run an Einstein PPO experiment:

```bash
python train_einstein.py \
  --train-iters 50 \
  --eval-every 25 \
  --periodic-eval-games 50 \
  --eval-games 100 \
  --num-env-runners 0 \
  --model-arch cnn \
  --opponent-scheme minimax_heavy \
  --minimax-train-level 1 \
  --minimax-eval-level 2 \
  --checkpoint-root ./checkpoints_demo \
  --output-dir ./notebook_outputs/demo
```

Evaluate a trained checkpoint with MCTS at inference time:

```bash
python evaluate_einstein_mcts.py --help
```

## Notes

Large checkpoints, logs, and intermediate notebook outputs are intentionally not
included. The repository contains source code, compact result summaries, and
figures needed to explain the experiments.
