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

## Leakage Audit

A full pre-submission leakage audit was run against the project's "inputs at `t`
use only information available on or before `t`" rule. It found and fixed a
forward-looking event-window feature and a prediction-row misalignment on the
return leg, and cleared every other surface (train-only scaling, date-based
splits, trailing rolling features, strictly forward targets, pre-event
event-study estimation). **No conclusion in this document changed**; the
in-shock H2/H3 numbers are bit-for-bit identical because the event dummies are
constant-zero in the pre-COVID in-shock training window. Full detail, before/after
tables, and remaining disclosure items: `leakage_audit.md`.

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
  naive-zero forecast (lasso -0.024, random forest C -0.073 / D -0.082).
- Clark-West fails to reject in every case (one-sided p ~ 0.70-0.81).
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
| default  | lasso | +0.003 (0.155)     | +0.282 (<1e-4)     |
| default  | gbm   | +0.022 (<1e-4)     | +0.003 (<1e-4)     |
| in_shock | lasso | +0.124 (<1e-4)     | +0.422 (<1e-4)     |
| in_shock | ridge | -0.048 (0.593)     | +0.560 (<1e-4)     |
| in_shock | gbm   | +0.034 (<1e-4)     | +0.033 (0.003)     |

All numbers above are post-leakage-fix (see `leakage_audit.md`). The in-shock
cells are bit-for-bit identical to the pre-fix run; the default-scheme lasso
D-vs-A cell moved by 0.0013.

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

**Attribution caveat (in-shock scheme).** In the `in_shock` scheme the training
window (2018 to 2019H1) predates COVID, so every COVID-severity and event-window
feature is constant zero in training and receives an exactly-zero coefficient
(verified in `volatility_linear_coefficients_in_shock*.csv`; trees likewise cannot
split on a constant). The in-shock C-vs-A gain is therefore carried by the market
realized-vol features, and the in-shock D-vs-A gain by market vol plus the static
company-exposure labels — i.e. by *cross-sectional* COVID information (which firms
the shock hits), not by the severity time series. The severity series only
contribute in the `default` scheme, whose 2018-2020 training window contains
COVID variation (nonzero lasso weights on `case_growth_7d`, `log_new_cases`,
`pandemic_event_window`). The paper should attribute the two schemes' gains
accordingly. See the reporting-lag section below, which surfaced this.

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
| default  | D     | -5.63 (8.6)  | 0.37 (0.38)   | -1.63 (3.1)          |
| in_shock | C     | -0.95 (2.1)  | -0.98 (3.4)   | -2.84 (5.5)          |
| in_shock | D     | -2.85 (2.7)  | -0.46 (0.6)   | -1.19 (2.8)          |

Per-seed inspection shows this is **seed-dependent divergence**, not a uniform
shift: most seeds land in the normal 0.4-0.8 range, but occasional seeds diverge
catastrophically, dragging the mean and the sd far negative. The instability is
itself seed- and run-dependent — after the leakage fix the default-scheme LSTM-D
cell happens to land at +0.37 rather than deeply negative, while GRU-D stays at
-5.6 — which is the point: these cells are not stable enough to carry a claim. The +/-5 sigma clip bounds the input
features but the unbounded recurrent/attention dynamics still occasionally settle
in a bad basin when extrapolating on the non-stationary COVID variables. The
linear models avoid this both because they are convex (no basin problem) and
because lasso shrinkage additionally zeroes the worst-behaved coefficients; trees
are scale-invariant.

In the nested forecast evaluation (`forecast_eval_volatility.csv`, `neural_` rows,
seed-averaged) the neural D-vs-A OOS-R^2 is accordingly deeply negative
(default -7 to -362, in_shock -8 to -24). The Clark-West statistic is positive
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
## COVID Reporting-Lag Sensitivity (design v2, 5.6)

WHO/OWID counts are published with delay and revised afterward, so same-day COVID
features may overstate what was knowable at the close. `--covid-lag N` re-runs the
volatility ladder with all COVID features shifted back by 1 or 2 trading days
within each ticker:

```powershell
python -m src.models_volatility --split-scheme in_shock --covid-lag 1   # and 2
python -m src.models_volatility --covid-lag 1                           # and 2
python -m src.run_forecast_eval
```

Two findings:

1. **The in-shock results are immune by construction.** Lag-1 predictions are
   bit-identical to the unlagged run because the severity/event features are
   inert there (see the attribution caveat under H2); the tiny lag-2 movement
   comes from sample-composition changes, not information timing. Reporting lag
   is not a threat to the in-shock headline — but only because that headline is
   exposure-and-market-vol driven.
2. **In the default scheme, where severity features are live, the robust cell
   survives lagging.** Pooled test D-vs-A:

   | model | unlagged | t-1 | t-2 |
   |-------|----------|-----|-----|
   | lasso | +0.282 (CW p<1e-4) | +0.277 (<1e-4) | +0.268 (<1e-4) |
   | gbm   | +0.003 (<1e-4)     | -0.011 (<1e-4) | -0.061 (<1e-4) |
   | ridge | -0.226 (<1e-4)     | +0.100 (<1e-4) | -0.535 (<1e-4) |

   The lasso D-group gain decays only slightly (0.282 to 0.268) under a 2-day
   reporting lag and stays Clark-West significant. The gbm/ridge cells flip sign
   across lags — the same model-class fragility already documented in the neural
   section, now visible under input-timing perturbation. The paper should cite
   the lasso row as the reporting-lag-robust result and disclose the rest.

## Forecast Rationality (Mincer-Zarnowitz)

`python -m src.plot_volatility_leg` writes
`outputs/tables/forecast_eval_mz_summary.csv` (pooled MZ slope, R^2, and
unbiasedness p-value for every comparison) plus the paper figures listed below.
Key in-shock numbers (D-group forecasts, realized vol on forecast vol):

| model | MZ slope b | MZ R^2 |
|-------|-----------|--------|
| lasso | 0.88 | 0.67 |
| ridge | 0.85 | 0.68 |
| gbm   | 1.36 | 0.69 |
| random forest | 1.43 | 0.70 |

MZ R^2 of ~0.7 is the honest "explained variance of realized volatility" number —
substantially positive, unlike anything on the return leg. The joint a=0, b=1
rationality hypothesis is rejected in all cells (with n ~ 5.5k almost any bias
rejects): linear models have slopes slightly below one (mildly over-dispersed
forecasts), trees slightly above one (under-dispersed). Forecasts are informative
but not fully efficient, which the paper should state plainly.

Figures (written to `outputs/figures/interactive/`):

- `vol_forecast_vs_realized.html` — cross-sectional mean realized vol vs GBM(D)
  and HAR forecasts through the 2020-2021 shock window.
- `vol_mz_scatter.html` — realized vs forecast vol with the 45-degree line and
  fitted MZ regression.
- `vol_oos_r2_by_subperiod.html` — OOS-R^2 of C/D vs A by subperiod and exposure
  group (the H2/H3 headline figure).

## Multiple-Testing Considerations

The return-leg null (H1) is immune to selection concerns: running many model x
feature-group x lookback x seed combinations and finding nothing inflates no
false positive. H2/H3, however, are *positive* claims evaluated across many
cells (model family x feature group x split scheme x subperiod x exposure
group), so selective reporting could manufacture significance. Three defenses:

1. **Pre-specification.** H1-H3 and their exact tests (Clark-West vs HAR/EWMA,
   group-stratified OOS-R^2) were written down in
   `design_v2_volatility_and_evaluation.md` *before* the volatility leg was
   implemented; the headline cells were not chosen after seeing results.
2. **Cross-family consistency.** The D-vs-A and D-vs-HAR improvements hold for
   every convex/tree model family tested (Lasso, Ridge, GBM; Random Forest
   saturates on price history and is reported as the exception) in the in-shock
   window, rather than in one cherry-picked estimator; a single-cell fluke does
   not replicate across estimation strategies with different inductive biases.
3. **A built-in placebo.** H3 requires the effect to appear in vaccine-exposed
   names and *not* in the comparison group. A data-mined artifact has no reason
   to respect that split; the observed pattern does.

The paper should still avoid reporting any single "best cell" in isolation and
present the full comparison tables (`forecast_eval_volatility.csv`), letting the
consistent sign/significance pattern carry the claim.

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
- `data/processed/volatility_predictions{,_in_shock}_covidlag{1,2}.csv`
- `outputs/tables/volatility_model_results{,_in_shock}_covidlag{1,2}.csv`
- `outputs/tables/forecast_eval_mz_summary.csv`
- `outputs/figures/interactive/vol_{forecast_vs_realized,mz_scatter,oos_r2_by_subperiod}.html`
