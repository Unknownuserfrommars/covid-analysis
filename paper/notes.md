# Paper Notes

## Methodology Notes

- Use an unbalanced daily panel because `MRNA` and `BNTX` do not have full 2018 trading histories.
- Compute stock features within each ticker only.
- Use adjusted close for returns and future target construction.
- Merge COVID variables onto trading days using calendar date values available on or before each trading day.
- Use time-based train/validation/test splits.
- Run feature-group experiments in four stages: price only; price plus market; price plus market plus COVID; and price plus market plus COVID plus event/exposure variables.
- Treat Lasso and Random Forest as baseline models and interpretation tools. Do not use their selected features for LSTM unless selection is done using train/validation data only.
- Use Lasso with train-period time-series cross-validation and train-only scaling.
- Tune Random Forest hyperparameters using the validation period only.

## Current Data Sources

- Stock and ETF prices: Yahoo Finance chart API via local downloader.
- U.S. cases and deaths: WHO global daily COVID data.
- U.S. vaccination: OWID daily vaccination data, with WHO monthly vaccine uptake as a fallback extension after OWID's daily U.S. series ends.
- Events: manually curated COVID/vaccine milestones.
- Company exposure: manually curated labels.

## Interactive Visualizations

Interactive Plotly figures can be regenerated with:

```powershell
python -m src.plot_interactive
```

Generated HTML files are saved under `outputs/figures/interactive/`.

Key interactive figures:

- Feature correlation heatmap.
- Top absolute correlations with `target_next_5d_return`.
- Cumulative returns by company.
- Average cumulative returns by company group.
- COVID severity and vaccination feature time series.
- Baseline model test RMSE.
- Random Forest Group D feature importances.
- Curated COVID/vaccine event timeline.

## Preliminary Baseline Results

Baseline experiment outputs:

- `outputs/tables/baseline_model_results.csv`
- `outputs/tables/lasso_coefficients.csv`
- `outputs/tables/random_forest_feature_importances.csv`
- `outputs/figures/model_performance_rmse.png`
- `outputs/figures/lasso_top_coefficients_group_d.png`
- `outputs/figures/random_forest_top_importances_group_d.png`
- `outputs/figures/actual_vs_predicted_best_baseline.png`

Preliminary interpretation:

- The zero-return naive baseline has the lowest test RMSE so far, around `0.06036`.
- Lasso shrinks all coefficients to zero under the current train-period time-series CV setup, making it equivalent to the train-mean baseline. This suggests weak stable linear predictive signal in the current feature set.
- Random Forest does not yet beat the naive baseline on test RMSE, but its Group D importances rank several COVID/exposure variables alongside volatility and market-return features.
- This is a valid research outcome: adding COVID/event variables may help interpretation without necessarily improving out-of-sample short-horizon return prediction.
- The paper should frame these results cautiously in terms of market noise, public information being rapidly priced in, and the difficulty of predicting 5-day stock returns.
