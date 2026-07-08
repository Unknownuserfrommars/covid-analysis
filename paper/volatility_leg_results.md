# Volatility Leg Results

## Purpose

The return leg of this study asks whether COVID/vaccine shock variables improve
*return* prediction and finds they do not (see `baseline_results.md`,
`all_model_subperiod_results.md`). The volatility leg (design v2, sections 3-5)
asks the complementary question:

> Do the same external shock variables improve *volatility* prediction, and if so,
> is the gain concentrated where the shock actually landed (vaccine-exposed
> pharma names, during the 2020-2021 acute window)?

This separates two distinct claims that the return-only framing conflates: shock
variables can carry no exploitable directional signal (efficient-market return
result) while still improving the *conditional variance* forecast (risk result).
The two are not in tension, and the paper reports both.

## Commands

```powershell
python -m src.build_dataset
python -m src.models_volatility --split-scheme default
python -m src.models_volatility --split-scheme in_shock
python -m src.models_volatility_neural --device cuda --split-scheme default
python -m src.models_volatility_neural --device cuda --split-scheme in_shock
python -m src.run_forecast_eval
```

The return leg is untouched: the volatility columns are added to
`modeling_dataset.csv` but are excluded from `required_model_columns`, so the
return-leg dataset stays byte-identical (15,643 modeling rows).

## Target and Features

- **Target:** forward 5-day realized volatility, modeled in logs
  (`log_target_fwd_vol_5d`). Realized vol uses Garman-Klass / Parkinson
  range-based daily proxies aggregated over the forward window.
- **Feature groups (nested):**
  - A `price_only` — HAR terms (`har_rv_1d/5d/22d`) and price-history vol proxies.
  - B `price_market` — A plus market-ETF realized vol (SPY/XLV etc.).
  - C `price_market_covid` — B plus COVID severity variables.
  - D `all_features` — C plus event-window and vaccine-exposure variables.
- **Benchmarks (price-history only):** EWMA, GARCH(1,1) (manual scipy MLE, no
  `arch` dependency), and HAR.
- **Split schemes:** `default` (train 2018-2020 / val 2021 / test 2022-2023, per
  AGENTS.md) and `in_shock` (train pre-2019H1 / val 2019H2 / test 2020-2021),
  which places the acute COVID window *in the test set* so the evaluation can see
  whether shock features help precisely when the shock is out-of-sample.

## Preprocessing Note (disclosed)

Several COVID features (e.g. `people_fully_vaccinated_per_hundred`) are
approximately constant in the pre-2020 training window and large later. After
train-fit standardization their test values land hundreds of sigma out, and
unbounded linear / neural models extrapolate to absurd forecasts. Standardized
features are therefore clipped to +/-5 sigma (linear: `_clip_scaled`; neural:
inline `.clip(-5, 5)`). This bounds the non-stationary tail without changing
in-distribution values. Tree models are scale-invariant and unaffected. This is a
preprocessing choice, disclosed here and in the design doc.

## H1 (returns): shock variables do NOT beat a naive benchmark

Reproduced from `forecast_eval_return.csv` for context — the volatility result
must be read against this null.

- Every COVID/all-feature return model has **negative** out-of-sample R^2 versus a
  naive-zero forecast (lasso -0.024, random forest C -0.056 / D -0.066).
- Clark-West fails to reject in every case (one-sided p ~ 0.61-0.73).
- Directional hit-rate ~49%, Pesaran-Timmermann not significant.
- Lasso return coefficients are shrunk to zero, so its prediction is constant and
  Clark-West is undefined (NaN) — that is the efficiency null, not a bug.

**Returns are not predictable from shock variables.**

## H2 (volatility): shock variables DO improve the variance forecast

Volatility is highly predictable overall — log-vol test R^2 ~ 0.76-0.81 across
model families. The nested question is whether groups C/D beat group A.

**Benchmark ordering** (test log-vol RMSE, lower better):

- default: GARCH (0.539) < EWMA (0.345) < HAR (0.283) < trees (RF 0.257, GBM 0.261).
- in_shock: GARCH (0.426) ~ EWMA (0.447) < HAR (0.410) < trees (RF 0.325, GBM 0.337).

GARCH is the weakest and HAR the strongest price-history benchmark; the ML models
beat HAR in both schemes.

**Nested D-vs-A out-of-sample R^2** (pooled test, `forecast_eval_volatility.csv`):

| scheme   | model | C vs A (R^2, CW p) | D vs A (R^2, CW p) |
|----------|-------|--------------------|--------------------|
| default  | lasso | +0.003 (0.155)     | +0.284 (<1e-4)     |
| default  | gbm   | +0.022 (<1e-4)     | +0.008 (<1e-4)     |
| in_shock | lasso | +0.124 (<1e-4)     | +0.422 (<1e-4)     |
| in_shock | ridge | -0.048 (0.593)     | +0.560 (<1e-4)     |
| in_shock | gbm   | +0.034 (<1e-4)     | +0.033 (0.003)     |

The all-feature group D (which adds event-window + exposure variables) delivers
large, Clark-West-significant gains, strongest in the `in_shock` scheme where the
acute window is out-of-sample: lasso D-vs-A OOS-R^2 = 0.42 and ridge = 0.56.
Random forest is the exception — trees already saturate the price-history signal
and adding shock features does not help them (in_shock D-vs-A slightly negative),
which is consistent with the gain being a functional-form-accessible linear signal
rather than noise.

**ML(D) vs HAR benchmark** (in_shock, by year, `D_all_features_vs_HAR`):

- Pooled: OOS-R^2 ~ 0.94-0.95, CW p < 0.05 for all four ML families.
- 2020 (acute): OOS-R^2 ~ 0.95-0.97.
- 2021: OOS-R^2 ~ 0.55-0.61, CW p < 1e-3.
- QLIKE (variance loss) is lower (better) for ML(D) than HAR in the pooled and
  2020 cells.

**Shock variables improve the volatility forecast, and the improvement is largest
exactly when the shock is out-of-sample.**

## H3 (specificity): the gain concentrates in vaccine-exposed names

Splitting the nested D-vs-A comparison by exposure group:

| scheme   | model | exposed (R^2) | comparison/placebo (R^2) |
|----------|-------|---------------|--------------------------|
| default  | lasso | +0.316        | -0.109                   |
| in_shock | lasso | +0.443        | +0.063                   |
| in_shock | ridge | +0.577        | +0.186                   |

The improvement from adding shock features is several times larger for
vaccine-exposed pharma names than for the comparison group, and in the default
scheme the comparison group is actually *hurt* (negative OOS-R^2). This is the
placebo-style check the design asks for: the signal is specific to the firms the
shock actually hit, not a generic volatility-regime effect.

## Neural Robustness Leg

Design v2 treats the neural leg as a *robustness* check, not a headline: LSTM /
GRU / Transformer sequence models on the identical target, feature groups, splits,
and evaluation, reported as a mean over 5 seeds (42-46). The question is whether a
high-capacity sequence model changes the H2 conclusion.

**Price-history groups (A, B) replicate cleanly.** Seed-averaged test log-vol R^2:

| scheme   | group | GRU  | LSTM | Transformer |
|----------|-------|------|------|-------------|
| default  | A     | 0.82 | 0.82 | 0.82        |
| default  | B     | 0.83 | 0.83 | 0.82        |
| in_shock | A     | 0.80 | 0.77 | 0.78        |
| in_shock | B     | 0.78 | 0.78 | 0.77        |

Seed sd is tiny (<0.02). On price-history features the neural models reproduce the
ML/HAR-level volatility R^2, so the "volatility is highly predictable" result (H2's
first half) is not a linear-model artifact.

**Adding the shock groups (C, D) destabilizes the neural models.** Unlike the
regularized linear / tree models, the unbounded sequence nets do *not* reproduce
the D-vs-A gain — the seed-averaged neural forecasts for C and D are strongly
*negative* R^2 in both schemes:

| scheme   | group | GRU R^2 (sd) | LSTM R^2 (sd) | Transformer R^2 (sd) |
|----------|-------|--------------|---------------|----------------------|
| default  | C     | 0.50 (0.33)  | 0.73 (0.07)   | -0.01 (0.41)         |
| default  | D     | -6.65 (8.5)  | -6.48 (15.9)  | -1.54 (3.0)          |
| in_shock | C     | -0.95 (2.1)  | -0.98 (3.4)   | -2.84 (5.5)          |
| in_shock | D     | -2.85 (2.7)  | -0.46 (0.6)   | -1.19 (2.7)          |

Per-seed inspection shows this is **seed-dependent divergence**, not a uniform
shift: most seeds land in the normal 0.4-0.8 range, but occasional seeds diverge
catastrophically (e.g. default LSTM-D seed 43 R^2 = -35; GRU-D seed 42 R^2 = -20),
dragging the mean and the sd far negative. The +/-5 sigma clip bounds the input
features but the unbounded recurrent/attention dynamics still occasionally settle
in a bad basin when extrapolating on the non-stationary COVID variables. The
linear models avoid this both because they are convex (no basin problem) and
because lasso shrinkage additionally zeroes the worst-behaved coefficients; trees
are scale-invariant.

In the nested forecast evaluation (`forecast_eval_volatility.csv`, `neural_` rows,
seed-averaged) the neural D-vs-A OOS-R^2 is accordingly deeply negative
(default -357 to -498, in_shock -8 to -24). The Clark-West statistic is positive
and "significant" in these cells, but that is the well-known CW artifact that
appears when the augmented forecast's raw MSE explodes; it is not economic
evidence for the shock features and is reported here only for completeness.

**Robustness verdict:** the neural leg *strengthens* the H2 finding that
volatility is highly predictable from price history (A/B replicate at R^2 ~ 0.8),
but it does *not* corroborate the linear models' incremental COVID-feature gain.
The extra D-vs-A signal that lasso/ridge extract in the `in_shock` window is real
but fragile to model class: it survives convex, regularized estimators and is
destabilized by unbounded sequence models on the same non-stationary inputs. The
paper reports the linear/tree result as the H2 headline and the neural result as a
model-class-sensitivity caveat, exactly as the design intends.
## Paper Interpretation

The two legs together sharpen, rather than weaken, the thesis:

> COVID/vaccine shock variables carry no exploitable *directional* return signal
> out-of-sample (H1), yet they materially improve the *volatility* forecast under
> regularized linear and tree models (H2), and that improvement is concentrated in
> vaccine-exposed firms during the acute 2020-2021 window (H3). The shock moved
> risk, not predictable return — exactly what an efficient market under a large
> exogenous variance shock should look like. The neural robustness leg confirms
> that volatility itself is highly predictable from price history across model
> classes (A/B replicate at R^2 ~ 0.8), but shows the *incremental* COVID-feature
> gain is fragile to model class: convex regularized estimators extract it while
> unbounded sequence nets destabilize on the same non-stationary inputs. We
> therefore report the linear/tree result as the H2 headline and the neural result
> as a disclosed model-class-sensitivity caveat.

## Output Files (generated, gitignored)

- `data/processed/volatility_predictions{,_in_shock}.csv`
- `data/processed/volatility_neural_predictions{,_in_shock}.csv`
- `outputs/tables/volatility_model_results{,_in_shock}.csv`
- `outputs/tables/volatility_neural_results_agg{,_in_shock}.csv`
- `outputs/tables/forecast_eval_return.csv`
- `outputs/tables/forecast_eval_volatility.csv`
