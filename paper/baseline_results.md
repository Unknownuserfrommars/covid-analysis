# Baseline Results Notes

This file records preliminary baseline-model results for the final paper draft.

## Experiment Design

Models:

- Naive zero-return baseline.
- Naive train-mean baseline.
- Lasso regression with train-only scaling and time-series cross-validation inside the training period.
- Random Forest Regressor with hyperparameters selected on the validation period.

Feature groups:

- A: price-only features.
- B: price plus market features.
- C: price plus market plus COVID features.
- D: price plus market plus COVID plus event and company exposure features.

Splits:

- Train: 2018-2020.
- Validation: 2021.
- Test: 2022-2023.

## Preliminary Result

The initial baseline run does not show an out-of-sample RMSE improvement from adding COVID/event variables. The zero-return naive baseline has the lowest test RMSE in the current run.

This should not be treated as a failed project. For the paper, it supports a cautious interpretation:

- Short-horizon stock returns are noisy.
- COVID and vaccine information may have been rapidly incorporated into prices.
- External shock variables can still be useful for interpretation and event-study evidence even when they do not improve predictive RMSE.

## Interpretation From Feature Importance

Lasso currently selects no nonzero variables. Random Forest ranks some COVID and exposure variables among its more important Group D predictors, including case/death growth and vaccine exposure. This contrast should be discussed as model-dependent evidence rather than proof of stable predictability.

## Next Paper Tasks

- Add a table comparing validation and test metrics by model and feature group.
- Add a figure showing model RMSE comparison.
- Connect the ML results with event-study plots once event-study results are available.
