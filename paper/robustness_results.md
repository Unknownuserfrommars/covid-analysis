# Robustness Results Notes

## Purpose

These checks address two likely critiques:

1. The event-study findings might depend on one market benchmark or estimation window.
2. The weak prediction result might depend on choosing a 5-day return target.

## Commands

```powershell
python -m src.event_study_robustness
python -m src.target_horizon_robustness
```

## Event-Study Robustness

The robustness script varies:

- Market benchmark: SPY and XLV.
- Estimation window: `[-120,-10]`, `[-90,-10]`, `[-60,-5]`.
- Event window: `[-1,+1]`, `[-2,+2]`, `[-5,+5]`.

Generated outputs:

- `data/processed/event_study_robustness_car.csv`
- `outputs/tables/event_study_robustness_summary.csv`
- `outputs/figures/interactive/event_study_robustness_event_type.html`
- `outputs/figures/interactive/event_study_robustness_pandemic.html`

Preliminary finding:

- Pandemic-event CAR is consistently negative in short windows.
- The `[-1,+1]` pandemic result is significant under several specifications.
- Vaccine authorization CAR is consistently negative in `[-2,+2]`, with small sample size.
- Wider `[-5,+5]` windows are less stable, which is plausible because wider windows mix more unrelated market movement into the event estimate.

## Target-Horizon Robustness

The target-horizon script recomputes future returns for:

- 1 trading day.
- 5 trading days.
- 10 trading days.
- 20 trading days.

Models:

- Naive zero.
- Naive train mean.
- Lasso.
- ExtraTrees.

Generated outputs:

- `outputs/tables/target_horizon_results.csv`
- `outputs/figures/interactive/target_horizon_rmse.html`
- `outputs/figures/interactive/target_horizon_best_models.html`
- `outputs/figures/target_horizon_rmse.png`

Preliminary finding:

- The zero-return naive baseline has the lowest test RMSE at every tested horizon.
- RMSE naturally rises with horizon because longer-horizon returns have larger variance.
- The weak predictability conclusion is not specific to the 5-day target.

## Paper Interpretation

These robustness checks strengthen the final argument:

- The event-study evidence is reasonably robust in short event windows.
- The predictive-model weakness is robust across return horizons.
- COVID/vaccine events can have measurable immediate impact without producing stable out-of-sample return predictability.

## Subperiod Robustness

The subperiod script evaluates whether the original 2022-2023 test period hides COVID-period predictability:

```powershell
python -m src.subperiod_evaluation
```

Generated outputs:

- `outputs/tables/subperiod_existing_prediction_results.csv`
- `outputs/tables/subperiod_rolling_origin_results.csv`
- `outputs/tables/subperiod_feature_deltas.csv`
- `outputs/figures/interactive/subperiod_rolling_origin_rmse.html`
- `outputs/figures/interactive/subperiod_feature_deltas.html`
- `outputs/figures/subperiod_rolling_origin_best_rmse.png`

Preliminary finding:

- Rolling-origin evaluation slightly changes the story but does not overturn it.
- COVID crash and acute 2020 remain hard to predict; the best models are price-only or price+market tree models.
- Vaccine/reopening and post-acute windows show tiny gains from all-feature specifications in some models.
- The most notable rolling-origin result is post-acute 2022-2023 Random Forest with all features, RMSE around `0.06011` versus zero-return naive around `0.06036`.

Paper interpretation:

- The original test-period concern is valid and should be acknowledged.
- Subperiod evaluation gives nuance, not a reliable forecasting claim.
- The paper should still lead with the event-study evidence for market impact.

## All-Model Subperiod Scoring

To answer whether every model family was checked by subperiod, run:

```powershell
python -m src.neural_tuning
python -m src.subperiod_all_models
```

This scores all saved row-level prediction files across 2020-2023 subperiods.

Outputs:

- `outputs/tables/subperiod_all_models_regression_results.csv`
- `outputs/tables/subperiod_all_models_classification_results.csv`
- `outputs/tables/subperiod_all_models_ranking_results.csv`
- `outputs/tables/subperiod_all_models_event_window_results.csv`
- `outputs/tables/subperiod_all_models_coverage.csv`

Finding:

- The exhaustive saved-prediction scoreboard includes hybrids and naive zero.
- Calendar 2022 still favors naive zero.
- Calendar 2023 and full 2022-2023 slightly favor a tuned GRU, but the improvement over naive zero is extremely small.
- 2020/2021 results are diagnostic because they are original train/validation rows for most advanced models.
