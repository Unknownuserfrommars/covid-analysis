# Targeted Neural Hidden-Size Robustness

Command:

```powershell
python -m src.neural_hidden_size_robustness --device cuda
```

The baseline architecture uses two recurrent layers with 64 hidden units each. The 128 architecture uses two recurrent layers with 128 units each. The 128+64 architecture uses an explicit 128-unit recurrent layer followed by a 64-unit recurrent layer.

All other training controls remain unchanged: dropout 0.3, learning rate 0.001, maximum 80 epochs, patience 10, gradient clipping 1.0, and time-based train/validation/test splits.

## Test Results

| Scenario | Architecture | RMSE | Delta vs naive zero | Delta vs 64 | Parameters | Best epoch | Runtime seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| gru_10d_A | 128+128 | 0.061377 | 0.001017 | -0.001541 | 154113 | 1 | 5.6 |
| gru_10d_A | 64+64 | 0.062918 | 0.002558 | 0.000000 | 40193 | 2 | 6.0 |
| gru_10d_A | 128+64 | 0.063495 | 0.003134 | 0.000577 | 92225 | 2 | 6.9 |
| gru_50d_D | 128+128 | 0.060766 | 0.000406 | -0.000899 | 164865 | 4 | 9.3 |
| gru_50d_D | 64+64 | 0.061665 | 0.001305 | 0.000000 | 45569 | 1 | 6.1 |
| gru_50d_D | 128+64 | 0.062682 | 0.002321 | 0.001017 | 102977 | 4 | 8.8 |
| lstm_10d_C | 128+64 | 0.060694 | 0.000334 | -0.000102 | 131649 | 1 | 6.0 |
| lstm_10d_C | 64+64 | 0.060796 | 0.000435 | 0.000000 | 57921 | 1 | 9.6 |
| lstm_10d_C | 128+128 | 0.060982 | 0.000621 | 0.000186 | 214145 | 7 | 11.1 |
| lstm_60d_D | 64+64 | 0.061379 | 0.001019 | 0.000000 | 60737 | 25 | 19.0 |
| lstm_60d_D | 128+64 | 0.061785 | 0.001424 | 0.000406 | 137281 | 3 | 7.5 |
| lstm_60d_D | 128+128 | 0.065397 | 0.005036 | 0.004018 | 219777 | 10 | 11.0 |

## Conclusion

Best targeted run: `lstm_10d_C` with `128+64`, test RMSE `0.060694`.

At least one larger architecture improves on its controlled 64-unit rerun by more than 0.0001 RMSE. A multi-seed follow-up is warranted before interpreting that gain.

Generated outputs:

- `outputs/tables/neural_hidden_size_results.csv`
- `outputs/tables/neural_hidden_size_test_comparison.csv`
- `outputs/tables/neural_hidden_size_training_history.csv`
- `data/processed/neural_hidden_size_predictions.csv`
- `outputs/figures/interactive/neural_hidden_size_test_rmse.html`
- `outputs/figures/interactive/neural_hidden_size_delta_vs_naive.html`
- `outputs/figures/interactive/neural_hidden_size_parameters_vs_rmse.html`
- `outputs/figures/interactive/neural_hidden_size_loss_curves.html`
- `outputs/figures/neural_hidden_size_test_rmse.png`
