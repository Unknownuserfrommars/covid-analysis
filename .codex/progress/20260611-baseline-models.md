# Baseline Models

Date: 2026-06-11

## What Changed

Added baseline modeling modules:

- `src/evaluation.py`
- `src/models_baseline.py`
- `src/run_baselines.py`

Updated paper notes:

- `paper/notes.md`
- `paper/baseline_results.md`

## Experiment

Models:

- Naive zero-return baseline.
- Naive train-mean baseline.
- Lasso regression.
- Random Forest Regressor.

Feature groups:

- A: price only.
- B: price plus market.
- C: price plus market plus COVID.
- D: price plus market plus COVID plus events/exposure.

## Outputs

Generated ignored outputs:

- `outputs/tables/baseline_model_results.csv`
- `outputs/tables/best_validation_models.csv`
- `outputs/tables/lasso_coefficients.csv`
- `outputs/tables/random_forest_feature_importances.csv`
- `outputs/figures/model_performance_rmse.png`
- `outputs/figures/lasso_top_coefficients_group_d.png`
- `outputs/figures/random_forest_top_importances_group_d.png`
- `outputs/figures/actual_vs_predicted_best_baseline.png`

## Preliminary Result

The zero-return baseline currently has the lowest test RMSE, around `0.06036`.

Lasso selected zero nonzero coefficients in all feature groups under train-period time-series cross-validation, which makes it behave like the train-mean baseline.

Random Forest did not beat the naive baseline on test RMSE, but its Group D importance ranking includes COVID severity variables alongside volatility and market features.

Top Random Forest Group D features included:

- `volatility_10d`
- `volatility_20d`
- `case_growth_7d`
- `new_deaths_smoothed`
- `log_new_deaths`
- `XLV_return_5d`

## Interpretation

This preliminary outcome supports a cautious paper interpretation: COVID/event variables may be interpretively relevant, but they do not yet improve out-of-sample short-horizon return prediction in the current setup.

## Next Step

Implement event-study calculations and required descriptive figures before deciding whether to add LSTM.
