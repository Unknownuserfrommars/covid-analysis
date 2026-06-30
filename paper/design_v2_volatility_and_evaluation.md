# Design v2 — Volatility Target, Evaluation Metrics, and Methodology Upgrades

**Status:** proposed redesign (additive — keeps the existing pipeline, data, and A/B/C/D feature groups)
**Author note:** This document explains *what to change and why*. A companion implementation pass will add the `target_fwd_vol` builder and the GARCH/EWMA benchmark to `src/`. Nothing here requires re-downloading data or rebuilding features.
**Diagram:** see [`design_v2_diagram.md`](./design_v2_diagram.md) for the architecture flow, the sensitivity grid, and where the neural-net robustness leg fits.

---

## 0. TL;DR

1. **Keep predicting returns, never predict raw price.** Price-level prediction produces fake R² (it just learns "tomorrow ≈ today"). You already avoid this — keep it that way.
2. **Add a volatility-forecasting leg as the new *primary* result.** Returns are a near-martingale, so the COVID-vs-price null is almost guaranteed and caps the paper at "we confirmed market efficiency." **Volatility is predictable and reacts strongly to shocks** — this is where COVID information actually has predictive value.
3. **Replace point-RMSE comparison with proper forecast-evaluation statistics:** out-of-sample R² vs a real benchmark, the **Clark–West** test for nested models, and **QLIKE** for volatility.
4. **Fix four methodology issues** that apply to *both* targets: the test window is aimed at the wrong period, there is no purge/embargo, the panel oversells precision, and exposure heterogeneity is ignored in the predictive comparison.

The resulting paper headline becomes a sharper, more honest two-part finding:

> **External-shock (COVID) information improves *risk* (volatility) forecasting for pharmaceutical stocks but does not improve *return* forecasting — consistent with public information being priced into the level almost instantly while elevating uncertainty persistently.**

---

## 1. Why volatility, not returns

| | Returns (1st moment) | Volatility (2nd moment) |
|---|---|---|
| Predictability | Near-zero at short horizons (semi-strong EMH) | High and well-documented (volatility clustering) |
| Reaction to shocks | Priced in within minutes → no *forward* signal | Rises and **stays elevated** for days/weeks |
| Your current result | Null (naive zero wins) — essentially guaranteed | Untested — this is the open question |
| Right benchmark | naive-zero / historical mean | **EWMA** and **GARCH(1,1)** / **HAR-RV** |

The COVID hypothesis is fundamentally a *risk* story: a pandemic raises uncertainty about pharma cash flows, trial outcomes, and policy. That uncertainty shows up in the **second moment** of returns, which is exactly the quantity returns-prediction throws away. Re-running your A/B/C/D ladder on a volatility target tests a question the market has *not* already closed.

---

## 2. The volatility target

### 2.1 Use a range-based realized-volatility proxy (you already have the data)

You only have daily OHLCV, but that is *enough* for a good volatility proxy — and better than naive squared returns. Range-based estimators use the High/Low/Open/Close you already store and are **5–8× more efficient** (lower variance) than `r²` or `|r|`.

**Parkinson (1980)** — uses High/Low only:

```
sigma2_park_t = (1 / (4 * ln 2)) * ( ln(High_t / Low_t) )^2
```

**Garman–Klass (1980)** — uses OHLC, more efficient:

```
sigma2_gk_t = 0.5 * ( ln(High_t/Low_t) )^2
            - (2*ln2 - 1) * ( ln(Close_t/Open_t) )^2
```

Recommendation: compute a daily `rv_t` with Garman–Klass (fall back to Parkinson if Open is unreliable), then define the **forward realized volatility** target over the same 5-day horizon you already use:

```
# realized variance aggregated over the next 5 trading days
target_fwd_var_5d_t = sum( rv_{t+1} .. rv_{t+5} )
target_fwd_vol_5d_t = sqrt( target_fwd_var_5d_t )
```

Notes:
- Use **only future days `t+1..t+5`** so the target is strictly forward-looking (same discipline as `target_next_5d_return`).
- Model in **log space** (`log target_fwd_vol_5d`) — volatility is right-skewed/approximately lognormal, so log targets make RMSE and linear models behave far better. Convert back with care (Jensen correction if you need unbiased level forecasts).
- Keep the existing 5-day horizon so the vol leg lines up 1:1 with the return leg. You can reuse `target_horizon_robustness` to also show 10d/22d.

### 2.2 Keep `target_next_5d_return` as the contrast leg

Don't delete the return work — it becomes the **efficiency-benchmark** half of the story. The paper *needs* the return null to make the volatility result interesting ("info doesn't help the level but does help the risk").

---

## 3. Benchmarks (this is what "price-only baseline" means for volatility)

For returns, your price-only baseline was naive-zero. For volatility, the analogous "price-only" baselines are real volatility models. Feature Group A for the vol leg should be one (or all) of these:

1. **EWMA / RiskMetrics** (1 parameter, no fitting):
   ```
   sigma2_t = lambda * sigma2_{t-1} + (1 - lambda) * r2_{t-1}    # lambda ~ 0.94 daily
   ```
2. **GARCH(1,1)** (the standard academic benchmark) via the `arch` Python package:
   ```
   sigma2_t = omega + alpha * r2_{t-1} + beta * sigma2_{t-1}
   ```
   Fit on train only, forecast forward, aggregate to 5-day variance.
3. **HAR-RV** (Corsi 2009) — a simple OLS on lagged realized vol at daily/weekly/monthly scales. This is the cleanest "price/return-history-only" baseline and nests naturally into your feature-group ladder:
   ```
   RV_fwd = b0 + b1*RV_daily + b2*RV_weekly + b3*RV_monthly + e
   ```

**Recommended mapping of your A/B/C/D ladder to the volatility leg:**

| Group | Volatility-leg features |
|---|---|
| A (price-only) | HAR-RV terms: lagged `rv` at 1d / 5d / 22d (+ your existing `volatility_5/10/20d`) |
| B (+ market) | + realized vol of SPY / XLV / QQQ (you already have these prices). *Optional high-value add: VIX.* |
| C (+ COVID) | + `case_growth_7d`, `death_growth_7d`, `log_new_cases/deaths`, `vaccination_rate` |
| D (+ events/exposure) | + event-window dummies + `vaccine_exposure` / `treatment_exposure` |

The headline test is then exactly parallel to your return study: **does Group C/D beat Group A (HAR) and the GARCH/EWMA benchmark, out-of-sample?**

---

## 4. Evaluation metrics (fix the blind RMSE problem)

Point-RMSE on 5-day returns is statistically blind — every model ties at the 4th decimal because predicting zero is near-optimal for noisy zero-mean returns. Replace it with the following.

### 4.1 For BOTH legs — out-of-sample R² and a significance test

**Campbell–Thompson out-of-sample R²** (against the relevant benchmark, *not* against the target mean):

```
R2_OS = 1 - SUM( (y_t - yhat_model_t)^2 ) / SUM( (y_t - yhat_bench_t)^2 )
```

- Returns leg: `yhat_bench` = naive-zero (or train-mean).
- Volatility leg: `yhat_bench` = EWMA (or GARCH).
- `R2_OS > 0` → model beats benchmark. Report it as a percentage.

**Clark–West test** — the *correct* test when models are **nested** (A ⊂ B ⊂ C ⊂ D, and benchmark ⊂ augmented). A plain RMSE comparison or vanilla Diebold–Mariano is invalid for nested models. Construct, per out-of-sample observation:

```
e1_t = y_t - yhat_restricted_t          # smaller model (e.g. A / benchmark)
e2_t = y_t - yhat_augmented_t           # larger model (e.g. C or D)
f_t  = e1_t^2 - e2_t^2 + (yhat_restricted_t - yhat_augmented_t)^2
```

Then regress `f_t` on a constant (or just take its mean) and compute a **one-sided t-stat using Newey–West/HAC standard errors** (HAC is required because the 5-day overlapping horizon makes `f_t` autocorrelated). `mean(f_t) > 0` and significant → the augmented (COVID) model has genuinely superior out-of-sample forecasts. **This single test is what turns "naive wins by 0.0001" into a defensible answer to "to what extent did COVID info help."**

### 4.2 Volatility-specific metrics

Because the volatility *proxy* is itself noisy, do not rank vol forecasts by MSE. Use:

- **QLIKE loss** (Patton 2011 — robust to noise in the volatility proxy):
  ```
  QLIKE = (1/N) * SUM( log(h_t) + RV_t / h_t )      # h_t = forecast variance, RV_t = realized
  ```
  Lower is better. QLIKE and MSE are the two "robust" loss functions for volatility; QLIKE penalizes under-prediction of risk more, which is the economically right asymmetry.
- **Mincer–Zarnowitz regression** — forecast quality and bias in one step:
  ```
  RV_t = a + b * forecast_t + u_t      # test a=0, b=1; report R^2
  ```
  R² here is an honest "how much variance of realized vol do we explain" number — and unlike returns, it will be substantially positive.
- **Log-RMSE** in log-vol space as a secondary scale.

### 4.3 Return-leg metrics (since magnitude is hopeless)

- **Directional accuracy** (you have this) **+ Pesaran–Timmermann test** of sign predictability (tests whether hit-rate beats chance given the marginal up/down frequencies — a raw 51.5% can be significant or not depending on base rates).
- Optional **economic value**: a simple long-if-positive rule, report Sharpe net of a documented transaction cost. Expect ~nothing — that's fine and on-message.

---

## 5. Methodology upgrades that apply to *both* targets

These are independent of the return/volatility choice and matter regardless.

### 5.1 Re-aim the evaluation window at the COVID-information regime
Your split is train 2018–2020, val 2021, **test 2022–2023**. But the COVID *information shock* — the variance in cases/deaths/vaccine news — lives in **2020 and early 2021**. Testing on 2022–2023 evaluates the COVID hypothesis on exactly the period where COVID stopped mattering, which partly bakes in the null. Fixes (in order of preference):
1. **Rolling-origin / walk-forward evaluation across the whole sample**, reporting metrics *by year/regime* — promote your existing `subperiod_rolling_origin` work to the **headline**, not a robustness check.
2. Or run a second split with **2020–2021 as the test period** (train on 2018–2019), explicitly labelled "in-shock evaluation."
3. At minimum, **report all results broken out by COVID subperiod** so the 2020–2021 numbers are visible.

### 5.2 Purge + embargo at split boundaries
The target is an overlapping 5-day forward return/vol, so the last ~5 rows of each split have labels that bleed into the next split. Insert an **embargo gap of at least the horizon (5 trading days)** between train/val and val/test, and drop (purge) rows whose label window crosses a boundary. You already avoid random splits — this closes the remaining overlap leak.

### 5.3 Respect the panel's cross-sectional correlation
11 pharma names are highly correlated (especially in 2020), so the effective sample is far smaller than 15,643 rows and pooled metrics overstate precision. When you compute the Clark–West HAC t-stat, **cluster/block by date** (or aggregate `f_t` to one value per date) so correlated same-day errors aren't counted as independent.

### 5.4 Make exposure heterogeneity part of the headline
You have `vaccine_exposure` / `treatment_exposure` labels but only use them in RF importances + the event study. Stratify the A-vs-C/D comparison by group:
- **Vaccine-exposed** (MRNA, BNTX, NVAX, PFE) — where COVID info should help most.
- **Comparison pharma** (MRK, ABBV, BMY, LLY) — your built-in **placebo**.
If COVID features improve volatility forecasts for the exposed group but *not* the placebo group, that is strong, specific evidence — much stronger than a pooled average.

### 5.5 Use market-excess returns where you can
For the return leg (and when computing `rv` contributions), consider modeling **abnormal return** `r_stock − (α + β·r_SPY)` rather than raw return, so any surviving signal is pharma/COVID-specific rather than a market-beta artifact. You already estimate α, β in the event study — reuse it.

### 5.6 Small fixes
- **Lasso zeroing every coefficient**: confirm the `LassoCV` alpha isn't pinned at the grid's upper bound (`np.logspace(-5,-1,60)`); if it is, extend the grid. Better yet, **also report Ridge** — Lasso nukes everything under noise, whereas Ridge gives a cleaner shrunken incremental-R² picture.
- **Multiple-testing framing**: you ran dozens of model × feature-group × lookback × seed combinations. Because the return result is a *null*, fishing isn't inflating a false positive — but frame the battery explicitly as *robustness on a null*, and if you ever report the single config where C/D edges A, apply a correction (or just report it as not significant under Clark–West).
- **COVID reporting-lag sensitivity**: WHO counts are revised; add a quick check using `t-1`/`t-2` lagged COVID features to show robustness.

---

## 6. Hypotheses (restated cleanly)

- **H1 (returns):** Adding COVID information does **not** improve out-of-sample return prediction beyond price/market baselines. *Test:* Clark–West vs naive — expect fail-to-reject. *(This is your existing result, now stated rigorously.)*
- **H2 (volatility):** Adding COVID information **does** improve out-of-sample volatility prediction beyond HAR/GARCH/EWMA baselines. *Test:* Clark–West vs HAR/EWMA — expect reject, especially in 2020–2021 and for the vaccine-exposed group.
- **H3 (specificity):** The volatility improvement is **larger for vaccine-exposed firms than for the comparison group** (placebo). *Test:* group-stratified `R2_OS` / Clark–West.
- **H4 (events):** COVID/vaccine events generate significant contemporaneous abnormal returns (your event study — already supported) even though they don't yield forward return predictability (H1).

Together H1–H4 tell one coherent efficiency story.

---

## 7. Implementation plan (minimal changes to existing code)

Mapped to your current files — additive, no rebuild:

1. **`src/feature_engineering.py`** — add `rv_t` (Garman–Klass/Parkinson) per ticker; add `target_fwd_var_5d` / `target_fwd_vol_5d`; add HAR terms (`rv_1d/5d/22d`) and SPY/XLV realized-vol columns. Add a `VOL_*` feature list and a `LOG_VOL_TARGET` constant.
2. **`src/build_dataset.py`** — include the new vol target + HAR/market-vol columns in `required_model_columns`; add an embargo helper in `assign_split` (drop horizon-length rows at each boundary).
3. **`src/models_baseline.py`** — extend `FEATURE_GROUPS` for the vol leg; add an `EWMA` + `GARCH` benchmark (new `src/models_volatility.py` using the `arch` package) and a `HAR` baseline.
4. **`src/evaluation.py`** — add `oos_r2(y, pred, bench_pred)`, `clark_west(y, pred_small, pred_large, hac_lags)`, `qlike(rv, h)`, `mincer_zarnowitz(rv, forecast)`, and `pesaran_timmermann(y, pred)`. These are ~10–20 lines each.
5. **New `src/run_forecast_eval.py`** — load the existing `data/processed/*_predictions.csv`, compute OOS-R² + Clark–West for every nested pair, broken out by subperiod and exposure group, write `outputs/tables/forecast_eval_*.csv`. This is a **bolt-on** to your saved predictions, not a re-run of the models.
6. **`requirements.txt`** — add `arch` (GARCH). Everything else (numpy/sklearn/pandas) you already have.

Suggested order: 4 → 5 first (you can run Clark–West / OOS-R² on your *existing* return predictions immediately and upgrade the current paper today), then 1–3 for the volatility leg.

---

## 8. What to keep, what to de-emphasize

- **Keep:** the event study (it's your strongest, significant finding — co-headline it), the leakage discipline, the reproducibility/config setup, the return-leg null (now rigorously tested).
- **De-emphasize:** the large neural / transformer / hybrid-LSTM zoo. It answers "is this a model-capacity problem?", which the linear null already settles. For the paper it's a one-paragraph robustness note, not the contribution. The rigor payoff now is in the evaluation statistics and the volatility leg, not more architectures.

---

## 9. One-paragraph abstract this design supports

> Using daily OHLCV data for eleven pharmaceutical firms over 2018–2023, we test whether COVID-19 information (pandemic severity, vaccination progress, and vaccine-milestone events) improves out-of-sample prediction of short-horizon stock behavior beyond price- and market-based baselines. For **returns**, COVID information yields no significant out-of-sample improvement over a martingale benchmark (Clark–West, n.s.), consistent with semi-strong market efficiency. For **return volatility**, COVID information significantly improves forecasts beyond HAR/GARCH baselines (Clark–West, p < 0.05), with the largest gains concentrated in the 2020–2021 shock period and among vaccine-exposed firms. An event study confirms significant contemporaneous abnormal returns around major COVID/vaccine events. Public shock information is thus priced into the *level* of pharmaceutical stocks almost immediately, while persistently elevating their *risk* — improving prediction of the second moment but not the first.
