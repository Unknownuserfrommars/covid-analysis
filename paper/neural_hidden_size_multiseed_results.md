# Targeted Neural Hidden-Size Robustness

Command:

```powershell
python -m src.neural_hidden_size_robustness --device cuda
```

The baseline architecture uses two recurrent layers with 64 hidden units each. The 128 architecture uses two recurrent layers with 128 units each. The 128+64 architecture uses an explicit 128-unit recurrent layer followed by a 64-unit recurrent layer.

All other training controls remain unchanged: dropout 0.3, learning rate 0.001, maximum 80 epochs, patience 10, gradient clipping 1.0, and time-based train/validation/test splits.

## Test Results

| Scenario | Architecture | Seeds | Mean RMSE | RMSE SD | Median RMSE | Mean delta vs naive | Win rate vs naive | Win rate vs 64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gru_10d_A | 128+128 | 5 | 0.061807 | 0.000544 | 0.061484 | 0.001446 | 0.00 | 0.80 |
| gru_10d_A | 64+64 | 5 | 0.062399 | 0.000561 | 0.062475 | 0.002038 | 0.00 | 0.00 |
| gru_50d_D | 128+128 | 5 | 0.063886 | 0.006736 | 0.060766 | 0.003525 | 0.00 | 0.80 |
| gru_50d_D | 64+64 | 5 | 0.075857 | 0.031082 | 0.061665 | 0.015497 | 0.00 | 0.00 |
| lstm_10d_C | 64+64 | 5 | 0.062600 | 0.003229 | 0.061541 | 0.002240 | 0.00 | 0.00 |
| lstm_10d_C | 128+64 | 5 | 0.064858 | 0.005883 | 0.060694 | 0.004498 | 0.00 | 0.60 |

## Conclusion

Best mean test RMSE: `0.061807` from `gru_10d_A` with `128+128` across 5 seeds.
No tested recurrent architecture beats same-lookback naive zero in any seed. Larger hidden sizes can improve relative to 64 units while still failing the actual benchmark.

Generated outputs:

- `outputs/tables/neural_hidden_size_multiseed_results.csv`
- `outputs/tables/neural_hidden_size_multiseed_test_comparison.csv`
- `outputs/tables/neural_hidden_size_multiseed_seed_summary.csv`
- `outputs/tables/neural_hidden_size_multiseed_training_history.csv`
- `data/processed/neural_hidden_size_multiseed_predictions.csv`
- `outputs/figures/interactive/neural_hidden_size_multiseed_test_rmse.html`
- `outputs/figures/interactive/neural_hidden_size_multiseed_delta_vs_naive.html`
- `outputs/figures/interactive/neural_hidden_size_multiseed_parameters_vs_rmse.html`
- `outputs/figures/interactive/neural_hidden_size_multiseed_loss_curves.html`
- `outputs/figures/interactive/neural_hidden_size_multiseed_seed_summary.html`
- `outputs/figures/neural_hidden_size_multiseed_test_rmse.png`
