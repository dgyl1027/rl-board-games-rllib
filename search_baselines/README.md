# Search baselines

This directory contains deterministic game logic and search-based baselines used
to evaluate RL policies.

- `classic_einstein.py`: non-RL Einstein Wuerfelt Nicht game state and move logic.
- `deterministic_bot.py`: expectiminimax-style deterministic bot with configurable
  search depth `level`.
- `minimax_utils.py`: minimax helper for Tic-Tac-Toe.
- `tictactoe_env.py`, `train_tictactoe.py`: baseline Tic-Tac-Toe code used by the
  reward sweep script.

For Einstein, `level` is the number of search layers/half-moves considered by
the deterministic bot. Random dice outcomes are handled by expectation over
possible dice values.
