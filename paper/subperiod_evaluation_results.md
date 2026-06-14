# Subperiod Evaluation Results

## Purpose

This robustness check addresses an important concern: the original final test period is 2022-2023, after the most acute COVID shock period. If pharma stocks had stabilized by then, COVID/event features might look useless even if they mattered during 2020-2021.

## Commands

```powershell
python -m src.subperiod_evaluation
```

## Outputs

Generated ignored outputs:

- `outputs/tables/subperiod_existing_prediction_results.csv`
- `outputs/tables/subperiod_rolling_origin_results.csv`
- `outputs/tables/subperiod_all_results.csv`
- `outputs/tables/subperiod_feature_deltas.csv`
- `outputs/tables/subperiod_regime_definitions.csv`
- `data/processed/subperiod_rolling_origin_predictions.csv`
- `outputs/figures/interactive/subperiod_existing_rmse.html`
- `outputs/figures/interactive/subperiod_rolling_origin_rmse.html`
- `outputs/figures/interactive/subperiod_feature_deltas.html`
- `outputs/figures/subperiod_rolling_origin_best_rmse.png`

## Regimes

The script evaluates:

- Pre-COVID 2019.
- COVID crash: 2020-02-15 to 2020-04-30.
- Acute COVID 2020.
- Vaccine/reopening: 2020-11-01 to 2021-12-31.
- Omicron wave: 2021-11-01 to 2022-03-31.
- Post-acute 2022-2023.

## Method

The script has two layers:

1. Existing-prediction diagnostics: re-scores saved baseline predictions by regime. These are useful for exploration, but not always strict out-of-sample because some regimes overlap the original train/validation periods.
2. Rolling-origin evaluation: for each regime, training and validation data end before the regime begins. This gives a cleaner out-of-sample answer.

Rolling-origin models:

- Naive zero.
- Naive prior mean.
- Lasso.
- Random Forest.
- ExtraTrees.

## Main Findings

Rolling-origin best RMSE by regime:

- Pre-COVID 2019: prior-mean/Lasso baseline around `0.06989`.
- COVID crash: Random Forest with price-only features around `0.16277`.
- Acute COVID 2020: ExtraTrees with price+market features around `0.12201`.
- Vaccine/reopening: Lasso with all features around `0.08743`.
- Omicron wave: naive zero around `0.07723`.
- Post-acute 2022-2023: Random Forest with all features around `0.06011`.

The result is nuanced:

- The original concern is valid: test-period choice matters.
- When training is allowed to roll forward through 2021, Random Forest with COVID/event/exposure features slightly beats zero-return naive in the 2022-2023 post-acute period.
- During the most intense COVID crash and acute 2020 regimes, COVID/all-feature groups do not produce a robust predictive win; price-only or price+market models are often best.
- Improvements from C/D feature groups are generally very small, unstable across models, and not strong enough to claim reliable stock prediction.

## Paper Interpretation

The subperiod check should soften the wording but not reverse the main conclusion. A better final claim is:

> COVID/event features do not produce a stable, robust forecasting advantage across regimes. Some rolling-origin specifications show tiny improvements, especially after adding 2021 training data, but the strongest and most interpretable evidence of COVID impact remains the event-study abnormal-return analysis.

## All-Model Extension

`src.subperiod_all_models` extends this by scoring every saved row-level prediction file across 2020-2023 subperiods, including LSTM, GRU, Transformer, tuned neural runs, hybrid LSTM runs, direction classifiers, ranking models, and event-window CAR predictors.

The all-model result is consistent with the rolling-origin result:

- Calendar 2022: naive zero remains best.
- Calendar 2023 and full 2022-2023: tuned GRU slightly beats naive zero by a tiny margin.
- 2020 and 2021 advanced-model results are diagnostic because they use original train/validation rows, not strict final-test rows.
