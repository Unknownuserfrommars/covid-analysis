# Project Context

This is the compact working context for the repository. It exists so future AI sessions can avoid repeatedly loading the longer `THEPROJECT.txt`.

## Research Aim

Test whether COVID-related external shock variables improve pharmaceutical stock return prediction beyond historical price-based models.

This is an academic research pipeline. It is not a trading system, stock recommendation engine, or financial advice project.

## Main Question

Do external shock-related variables improve stock return prediction beyond historical price-based models? Evidence from COVID-19 and pharmaceutical companies.

## Study Period And Splits

- Full period: `2018-01-01` to `2023-12-31`.
- Train: `2018-01-01` to `2020-12-31`.
- Validation: `2021-01-01` to `2021-12-31`.
- Test: `2022-01-01` to `2023-12-31`.

Use time-based splits only.

## Main Tickers

Primary pharma sample:

- COVID or vaccine-related: `MRNA`, `BNTX`, `PFE`, `JNJ`, `AZN`, `NVAX`, `GILD`.
- Comparison group: `MRK`, `ABBV`, `BMY`, `LLY`.

If scope must shrink, use:

- `MRNA`, `BNTX`, `PFE`, `JNJ`, `AZN`, `NVAX`, `MRK`, `ABBV`.

Market controls:

- `SPY`, `QQQ`, `XLV`.
- Optional biotech control: `IBB` or `XBI`.

Do not add China tickers, Google Trends, sentiment, or financial statement data until the required pipeline works.

## Required Data

1. Pharma stock prices.
2. Market and sector index prices.
3. COVID severity data, preferably Our World in Data for United States.
4. Curated COVID and vaccine event dates.
5. Manual company exposure labels.

## Target

Predict future 5-trading-day return:

```text
target_next_5d_return = (Adjusted_Close[t+5] - Adjusted_Close[t]) / Adjusted_Close[t]
```

Never use future prices as model inputs.

## Feature Groups

Feature Group A:

- Stock price features only.

Feature Group B:

- Stock price features.
- Market controls.

Feature Group C:

- Group B.
- COVID severity features.

Feature Group D:

- Group C.
- Event-window features.
- Company exposure features.

## Required Models

1. Naive baseline predicting zero return or train-set historical mean return.
2. Lasso regression with train-only scaling.
3. Random Forest Regressor with validation tuning.

Optional:

- LSTM with 30-day sequences, only after baseline pipeline works.

## Required Metrics

- MSE.
- RMSE.
- MAE.
- R squared.
- Directional accuracy.

Optional trading-style metrics may be added later, but the interpretation must remain academic and cautious.

## Required Figures And Outputs

Save generated outputs under `outputs/`, which is ignored by git by default.

Expected final artifacts:

- Cleaned modeling dataset.
- Baseline model results table.
- Feature-set comparison results.
- Lasso coefficients.
- Random Forest feature importance.
- Event-study results.
- Paper-ready figures.
- Concise README with run instructions.
- Methodology and results notes for the paper.

## Leakage Guardrails

Never:

- Use random train/test split.
- Scale on the full dataset.
- Select features on the full dataset.
- Use future COVID values.
- Use future stock prices as inputs.
- Pick events because they explain observed returns.

Always:

- Split by date.
- Fit preprocessing on training data only.
- Tune on validation data only.
- Test once on the final test period.
- Merge COVID data using values available on or before each trading day.

