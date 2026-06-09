# Einstein Experiment Results Summary

Generated: 2026-05-21 17:35:03

The table reports final evaluation of the selected best checkpoint for each completed Einstein experiment. Win rates are evaluated against random, heuristic, and expectiminimax/minimax-style opponents. Experiments marked smoke/test are excluded.

## Summary Table

| Batch | Run | Arch | Opponent pool | History | Selection | Seed | Iters | GPU | Random | Heuristic | Minimax | Minimax first | Minimax second | Minimax worst role |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| einstein_cnn_batch | cnn_besthist_seed808_300_gpu | cnn | mixed | best | minimax_win | 808 | 300 | 1 | 75.5% | 54.2% | 48.0% | 53.4% | 42.6% | 42.6% |
| einstein_300_v2 | einstein_300_v2 | mlp | mixed/default | current/default | robust/default |  |  |  | 75.6% | 52.4% | 48.0% | 54.0% | 42.0% | 42.0% |
| einstein_two_hour_batch | baseline_seed606_350 | mlp | mixed | current | robust/default | 606 | 350 |  | 75.5% | 58.7% | 47.0% | 51.2% | 42.8% | 42.8% |
| einstein_300 | einstein_300 | mlp | mixed/default | current/default | robust/default |  | 300 |  | 76.6% | 59.6% | 46.8% | 46.4% | 47.2% | 46.4% |
| einstein_overnight_batch | baseline_seed404_1000 | mlp | mixed/default | current/default | robust/default | 404 | 1000 |  | 78.5% | 52.2% | 46.7% | 48.1% | 45.3% | 45.3% |
| einstein_overnight_batch | baseline_seed303_500 | mlp | mixed/default | current/default | robust/default | 303 | 500 |  | 75.5% | 54.7% | 45.9% | 48.8% | 43.0% | 43.0% |
| einstein_two_hour_batch | baseline_besthist_seed505_350 | mlp | mixed | best | robust/default | 505 | 350 |  | 75.1% | 55.6% | 44.7% | 47.4% | 42.0% | 42.0% |
| einstein_cnn_batch | cnn_heavy_seed808_300_gpu | cnn | minimax_heavy | current | minimax_win | 808 | 300 | 1 | 79.4% | 58.9% | 44.3% | 49.4% | 39.2% | 39.2% |
| einstein_overnight_batch | baseline_seed101_500 | mlp | mixed/default | current/default | robust/default | 101 | 500 |  | 74.0% | 55.0% | 43.6% | 45.8% | 41.4% | 41.4% |
| einstein_two_hour_batch | baseline_seed505_350 | mlp | mixed | current | robust/default | 505 | 350 |  | 73.9% | 54.3% | 43.4% | 46.4% | 40.4% | 40.4% |
| einstein_cnn_batch | mlp_mixed_seed808_300_cpu | mlp | mixed | current | minimax_win | 808 | 300 | 0 | 74.7% | 50.7% | 41.7% | 42.4% | 41.0% | 41.0% |
| einstein_overnight_batch | level2_seed101_500 | mlp | mixed/default | current/default | robust/default | 101 | 500 |  | 75.3% | 56.5% | 41.5% | 44.6% | 38.4% | 38.4% |
| einstein_cnn_batch | cnn_mixed_seed808_300_gpu | cnn | mixed | current | minimax_win | 808 | 300 | 1 | 70.6% | 50.9% | 41.4% | 42.4% | 40.4% | 40.4% |
| einstein_overnight_batch | batch8000_seed101_500 | mlp | mixed/default | current/default | robust/default | 101 | 500 |  | 73.9% | 50.8% | 40.6% | 41.6% | 39.6% | 39.6% |
| einstein_overnight_batch | baseline_seed202_500 | mlp | mixed/default | current/default | robust/default | 202 | 500 |  | 75.1% | 54.2% | 40.5% | 43.8% | 37.2% | 37.2% |
| einstein_300_v3 | einstein_300_v3 | mlp | mixed/default | current/default | robust/default |  |  |  | 75.2% | 51.2% | 40.4% | 45.6% | 35.2% | 35.2% |
| einstein_two_hour_batch | minimax_only_l1_seed505_350 | mlp | minimax_only | current | robust/default | 505 | 350 |  | 73.4% | 55.6% | 38.7% | 39.2% | 38.2% | 38.2% |

## Current Best Runs By Minimax Win Rate

1. cnn_besthist_seed808_300_gpu (einstein_cnn_batch): minimax 48.0%, worst-role 42.6%, random 75.5%, heuristic 54.2%.
2. einstein_300_v2 (einstein_300_v2): minimax 48.0%, worst-role 42.0%, random 75.6%, heuristic 52.4%.
3. baseline_seed606_350 (einstein_two_hour_batch): minimax 47.0%, worst-role 42.8%, random 75.5%, heuristic 58.7%.
4. einstein_300 (einstein_300): minimax 46.8%, worst-role 46.4%, random 76.6%, heuristic 59.6%.
5. baseline_seed404_1000 (einstein_overnight_batch): minimax 46.7%, worst-role 45.3%, random 78.5%, heuristic 52.2%.

## Notes

- minimax here refers to the deterministic expectiminimax-style search baseline through einstein_minimax_utils.py.
- No checkpoints or large output directories are included in the code zip; this file and the CSV are compact summaries of the completed runs.
- Some older runs predate the model_arch and best_selection command-line arguments; they are labeled with default/inferred values.
