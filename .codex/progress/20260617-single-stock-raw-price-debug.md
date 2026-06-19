# Single-Stock Raw Price Debug

Date: 2026-06-17

## Purpose

The user asked to step back and test whether the prediction problem is already hard when using only raw price data for one stock.

## Implementation

Added `src/debug_single_stock_raw_price.py`.

Default command:

```powershell
python -m src.debug_single_stock_raw_price --ticker PFE
```

The script loads `Datasets/yfinance/vaccine_stocks_2018_2023.csv`, filters to one ticker, and keeps only:

- `Date`
- `Ticker`
- `Open`
- `High`
- `Low`
- `Close`
- `Adjusted Close`
- `Volume`

Only the numeric OHLCV columns are used as model inputs:

- `Open`
- `High`
- `Low`
- `Close`
- `Adjusted Close`
- `Volume`

`Date` and `Ticker` are retained as identifiers, not predictors.

The target remains the project-standard future return:

```text
target_next_5d_return = Adjusted Close[t+5] / Adjusted Close[t] - 1
```

## Models

- Naive zero.
- Naive train mean.
- Lasso.
- Random Forest.
- Extra Trees.

The train/validation/test cutoffs match the main project split:

- Train: through 2020-12-31.
- Validation: 2021-01-01 through 2021-12-31.
- Test: 2022-01-01 through 2023-12-31.

## PFE Result

Rows by split:

- Train: 756.
- Validation: 252.
- Test: 496.

Test RMSE ranking:

| Model | RMSE | MAE | R2 | Directional accuracy |
|---|---:|---:|---:|---:|
| naive_zero | 0.035648 | 0.028411 | -0.022323 | 0.000000 |
| naive_train_mean | 0.035950 | 0.028694 | -0.039679 | 0.427419 |
| extra_trees | 0.036265 | 0.028800 | -0.057992 | 0.522177 |
| lasso | 0.036617 | 0.028814 | -0.078609 | 0.564516 |
| random_forest | 0.039391 | 0.031076 | -0.248236 | 0.528226 |

## Lesson

This isolated debug run supports the broader project finding: the prediction problem is not failing because COVID features are confusing the models. Even with one ticker and raw OHLCV only, the models do not beat the zero-return RMSE benchmark on the 2022-2023 test period.

Lasso had the best directional accuracy in this specific run, but its RMSE was worse than naive zero. That means it sometimes gets the sign right while still making return-magnitude errors large enough to lose on the main regression metric.

## Generated Outputs

Generated outputs are ignored by git:

- `data/processed/debug_single_stock_raw_price_dataset_PFE.csv`
- `data/processed/debug_single_stock_raw_price_predictions_PFE.csv`
- `outputs/tables/debug_single_stock_raw_price_results_PFE.csv`
- `outputs/tables/debug_single_stock_raw_price_feature_values_PFE.csv`
- `outputs/figures/interactive/debug_single_stock_raw_price_rmse_PFE.html`
- `outputs/figures/interactive/debug_single_stock_raw_price_actual_vs_predicted_PFE.html`
- `outputs/figures/debug_single_stock_raw_price_rmse_PFE.png`

## 2026-06-19 Raw Sequence Follow-Up

Added `src/debug_single_stock_raw_sequence.py` to run LSTM and GRU on the same one-stock raw-OHLCV setup.

Command:

```powershell
python -m src.debug_single_stock_raw_sequence --ticker PFE
```

The neural debug uses 30-trading-day sequences of only:

- `Open`
- `High`
- `Low`
- `Close`
- `Adjusted Close`
- `Volume`

`Date` and `Ticker` remain identifiers only. Scaling is fit on the training split only, and early stopping uses validation loss only.

Sequence counts:

- Train: 727.
- Validation: 252.
- Test: 496.

Test RMSE ranking:

| Model | RMSE | MAE | R2 | Directional accuracy | Best epoch |
|---|---:|---:|---:|---:|---:|
| sequence_naive_zero | 0.035648 | 0.028411 | -0.022323 | 0.000000 |  |
| sequence_naive_train_mean | 0.035983 | 0.028725 | -0.041608 | 0.427419 |  |
| gru | 0.036440 | 0.028653 | -0.068200 | 0.526210 | 14 |
| lstm | 0.037936 | 0.029838 | -0.157709 | 0.530242 | 10 |

Lesson: raw OHLCV sequences do not solve the RMSE problem. GRU comes closer than LSTM and gets directional accuracy above 52%, but it still does not beat zero-return RMSE.

Additional ignored outputs:

- `data/processed/debug_single_stock_raw_sequence_predictions_PFE.csv`
- `outputs/tables/debug_single_stock_raw_sequence_results_PFE.csv`
- `outputs/tables/debug_single_stock_raw_sequence_training_history_PFE.csv`
- `outputs/tables/debug_single_stock_raw_all_model_results_PFE.csv`
- `outputs/figures/interactive/debug_single_stock_raw_sequence_rmse_PFE.html`
- `outputs/figures/interactive/debug_single_stock_raw_sequence_actual_vs_predicted_PFE.html`
- `outputs/figures/interactive/debug_single_stock_raw_sequence_loss_PFE.html`
- `outputs/figures/interactive/debug_single_stock_raw_all_model_rmse_PFE.html`
- `outputs/figures/debug_single_stock_raw_sequence_rmse_PFE.png`
