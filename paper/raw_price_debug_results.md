# Raw Price Debug Results

This diagnostic isolates a single stock and removes every COVID, market-control, exposure, and engineered feature from the model input.

Command:

```powershell
python -m src.debug_single_stock_raw_price --ticker PFE
```

The experiment uses PFE only. The retained raw columns are `Date`, `Ticker`, `Open`, `High`, `Low`, `Close`, `Adjusted Close`, and `Volume`, but only `Open`, `High`, `Low`, `Close`, `Adjusted Close`, and `Volume` are supplied to the models. `Date` and `Ticker` are identifiers.

The target is still `target_next_5d_return`, so the result remains comparable with the main project.

## Test Results

| Model | RMSE | MAE | R2 | Directional accuracy |
|---|---:|---:|---:|---:|
| naive_zero | 0.035648 | 0.028411 | -0.022323 | 0.000000 |
| naive_train_mean | 0.035950 | 0.028694 | -0.039679 | 0.427419 |
| extra_trees | 0.036265 | 0.028800 | -0.057992 | 0.522177 |
| lasso | 0.036617 | 0.028814 | -0.078609 | 0.564516 |
| random_forest | 0.039391 | 0.031076 | -0.248236 | 0.528226 |

## Interpretation

The raw-price-only debug result is deliberately simple and honest. Naive zero remains the lowest-RMSE model, even after reducing the problem to one stock and six raw OHLCV predictors. This suggests the core difficulty is not caused by the COVID merge or by the feature groups; it is already present in the raw return-prediction setup.

The Lasso model has the highest directional accuracy in this run, but that does not overturn the RMSE result. It means the model sometimes predicts the sign better while still making return-size errors that are too large for the main regression objective.

This result strengthens the paper's interpretation: daily pharmaceutical stock returns are hard to forecast from lagged observable information, while event-study evidence remains the cleaner way to measure COVID shock effects around known event dates.
