# Lookback Window Sensitivity Results

Command:

```powershell
python -m src.lookback_window_experiments --lookbacks 10,20,40,50,60
```

This experiment compares lookback windows of 10, 20, 40, 50, 60 trading days.
For each lookback, it evaluates feature groups A-D across naive baselines, tabular ML models using flattened lag windows, and deep sequence models using the same windows.

Models included:

- Naive zero and naive train mean.
- Lasso and Random Forest.
- Decision Tree, ExtraTrees, Gradient Boosting, and HistGradientBoosting.
- LSTM, GRU, and Transformer.

The target remains `target_next_5d_return`. Windows are built within ticker only and never cross ticker boundaries.

## Main Result

Best overall test RMSE: `0.060341` from `transformer` using `C_price_market_covid` with a `10`-day lookback.

Best by model family:

| Family | Model | Feature group | Lookback | RMSE | MAE | Directional accuracy |
|---|---|---|---:|---:|---:|---:|
| deep_learning | transformer | C_price_market_covid | 10 | 0.060341 | 0.037951 | 0.5055 |
| ml | lasso | A_price_only | 40 | 0.061051 | 0.038713 | 0.4929 |
| naive | naive_zero | A_price_only | 10 | 0.060360 | 0.037947 | 0.0016 |

Best by lookback window:

| Lookback | Best model | Feature group | RMSE | Naive-zero RMSE | Delta vs naive zero |
|---:|---|---|---:|---:|---:|
| 10 | transformer | C_price_market_covid | 0.060341 | 0.060360 | -0.000020 |
| 20 | transformer | A_price_only | 0.060352 | 0.060360 | -0.000008 |
| 40 | naive_zero | A_price_only | 0.060360 | 0.060360 | 0.000000 |
| 50 | naive_zero | A_price_only | 0.060360 | 0.060360 | 0.000000 |
| 60 | naive_zero | A_price_only | 0.060360 | 0.060360 | 0.000000 |

## Interpretation

At least one lookback/model combination beats the zero-return benchmark, but the size and stability of the gain should be judged by the table above.
The largest improvement is `-0.000020` RMSE at the `10`-day window.

This is a lookback-window robustness check, not a new target or new train/test split. It should be used to discuss whether 30 trading days was an arbitrary weak choice. The answer is empirical: the tested alternatives do not by themselves guarantee a stable predictive improvement.

## Larger Hidden-Size Feasibility

The current recurrent neural networks use `hidden_size=64` with `num_layers=2`. This means the LSTM/GRU hidden state has 64 units per recurrent layer; it does not mean 64 hidden layers.

A `hidden_size=128` run is technically feasible on the available RTX 4090-class GPU and should roughly increase recurrent-parameter count and runtime, but it is unlikely to be the first fix for weak predictability because the existing errors are close to the zero-return benchmark and larger models can overfit noisy daily returns.

A `128+64` design is also feasible, but it is a different architecture choice. It could mean either stacked recurrent layers with different hidden widths, or a neural head such as `Linear(128 -> 64 -> 1)` after the recurrent encoder. Because the current scripts use a uniform hidden size across recurrent layers, testing `128+64` should be implemented as a separate architecture experiment rather than silently changing the baseline LSTM/GRU.

Recommended doability conclusion: run `hidden_size=128` only as a separate robustness experiment after this lookback-window grid is complete. Keep the same target, splits, feature groups, early stopping, and metrics, and compare it against the 64-unit result and the same-lookback naive-zero benchmark.

Generated outputs:

- `outputs/tables/lookback_window_results.csv`
- `outputs/tables/lookback_window_test_rmse_comprehensive.csv`
- `outputs/tables/lookback_window_best_test_rmse_by_model_range.csv`
- `outputs/tables/lookback_window_best_test_by_window.csv`
- `outputs/tables/lookback_window_best_test_by_model.csv`
- `outputs/tables/lookback_window_family_summary.csv`
- `data/processed/lookback_window_predictions.csv`
- `outputs/tables/lookback_window_training_history.csv`
- `outputs/figures/interactive/lookback_window_test_rmse.html`
- `outputs/figures/interactive/lookback_window_best_candidates.html`
- `outputs/figures/interactive/lookback_window_model_heatmap.html`
- `outputs/figures/interactive/lookback_window_family_best_rmse.html`
- `outputs/figures/interactive/lookback_window_best_deep_loss.html`
- `outputs/figures/lookback_window_family_best_rmse.png`
- `outputs/figures/lookback_window_top20_rmse.png`
