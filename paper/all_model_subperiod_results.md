# All-Model Subperiod Results

## Purpose

This check answers whether every available model family, including hybrids and naive zero, has been evaluated across COVID-era subperiods.

## Command

```powershell
python -m src.neural_tuning
python -m src.subperiod_all_models
```

`src.neural_tuning` now saves `data/processed/neural_tuning_predictions.csv`, so tuned LSTM/GRU runs can be scored by subperiod.

## Coverage

Scored row-level prediction files:

- Baseline regression models: naive zero, naive train mean, Lasso, Random Forest.
- Tree ensembles: Decision Tree, ExtraTrees, Gradient Boosting, HistGradientBoosting.
- LSTM.
- GRU.
- Transformer.
- Tuned neural sweep: tuned LSTM and tuned GRU configurations.
- Hybrid LSTM family: residual boost, LSTM embedding + tree, CNN-LSTM, attention LSTM, mixture-of-experts LSTM.
- Cross-sectional ranking scores as return predictions.
- Direction classifiers.
- Cross-sectional ranking metrics.
- Event-window CAR prediction models.

Generated ignored outputs:

- `outputs/tables/subperiod_all_models_regression_results.csv`
- `outputs/tables/subperiod_all_models_classification_results.csv`
- `outputs/tables/subperiod_all_models_ranking_results.csv`
- `outputs/tables/subperiod_all_models_event_window_results.csv`
- `outputs/tables/subperiod_all_models_coverage.csv`
- `outputs/tables/subperiod_all_models_definitions.csv`
- `outputs/figures/interactive/subperiod_all_models_regression_best_rmse.html`
- `outputs/figures/interactive/subperiod_all_models_regression_facet_rmse.html`
- `outputs/figures/interactive/subperiod_all_models_regression_facet_rmse_strict_oos.html`
- `outputs/figures/interactive/subperiod_all_models_direction_accuracy.html`
- `outputs/figures/interactive/subperiod_all_models_ranking_ic.html`
- `outputs/figures/subperiod_all_models_best_rmse.png`

## Important Caveat

This is an exhaustive subperiod scoring of saved predictions, not an exhaustive rolling-origin retraining of every neural/hybrid model.

- 2022 and 2023 rows are true original test-period rows.
- 2020 rows are mostly original training-period rows.
- 2021 rows are original validation-period rows.

Therefore 2020/2021 results are diagnostic and can reveal fit/regime behavior, but they should not be described as strict out-of-sample evidence for advanced models.

## Main Findings

Strict original test rows:

- Calendar 2022: naive zero remains best, RMSE around `0.069753`.
- Calendar 2023: tuned GRU and tuned LSTM slightly beat naive zero, with best tuned GRU RMSE around `0.048816` versus naive zero around `0.048901`.
- Full post-acute 2022-2023: tuned GRU is best, RMSE around `0.060342` versus naive zero around `0.060360`.

Diagnostic 2020/2021 rows:

- Some neural/tree/hybrid models look much better in 2020 training rows, but those are in-sample and cannot support an out-of-sample forecasting claim.
- 2021 validation rows show modest differences, with hybrid attention LSTM and LSTM/GRU variants near the top, but again this is validation-period evidence rather than final test evidence.

Direction classification:

- True test-period direction accuracy remains weak.
- Best full post-acute 2022-2023 classifier accuracy is about `0.515`, from Random Forest with market controls.

Ranking:

- True test-period ranking IC is weak. Calendar 2023 momentum has small positive IC around `0.018`, while full 2022-2023 ranking IC is near zero or negative.

Event-window prediction:

- Event-mean remains the best event-window CAR predictor in most event subperiods.
- Metadata models do not beat the simple event-mean baseline reliably.

## Figure Notes

`subperiod_all_models_regression_facet_rmse.html` is the broad comparison plot. It facets by evaluation period and shows every saved regression model variant as a horizontal RMSE bar.

`subperiod_all_models_regression_facet_rmse_strict_oos.html` is the cleaner evidence plot. It includes only original test rows, so it focuses on Calendar 2022, Calendar 2023, and full post-acute 2022-2023.

This distinction matters because the 2020 and 2021 facets are diagnostic for many advanced models, while the 2022/2023 facets are true original test-period comparisons.

## Paper Interpretation

The all-model subperiod check changes the phrasing, not the thesis:

> Every saved model family has now been scored across 2020-2023 subperiods. A tuned GRU produces a microscopic RMSE improvement over naive zero in the 2022-2023 test period, but the gain is too small and unstable to claim reliable stock prediction. The event-study result remains the stronger evidence of COVID shock impact.
