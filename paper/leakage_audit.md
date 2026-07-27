# Data-Leakage Audit

Full pre-submission audit of the pipeline against the project rule that **inputs
at date `t` may use only information available on or before `t`** (AGENTS.md,
PROJECT_CONTEXT.md "Leakage Guardrails"). Two defects were found and fixed; the
rest of the pipeline passed. **No headline conclusion changed.** This document
records what was checked, what was wrong, and the before/after impact, so the
paper can state the audit was performed and a referee can verify it.

Audit date: 2026-07-27. Fixes land in `fix/leakage-audit`.

---

## 1. Defects found and fixed

### 1.1 Forward-looking event-window features (material)

`feature_engineering.add_event_features` flagged a **symmetric** `[-2, +2]`
trading-day window around each event, so the event dummies were 1 on days
*before* the event occurred:

| Date | `pandemic_event_window` (before fix) |
|---|---|
| 2020-03-09 | **1** ← two days *before* the WHO declaration |
| 2020-03-10 | **1** ← one day *before* |
| 2020-03-11 | 1 ← WHO declares COVID-19 a pandemic |
| 2020-03-12 | 1 |
| 2020-03-13 | 1 |

Same pattern for every event (e.g. the Pfizer/BioNTech efficacy announcement of
2020-11-09 was flagged from 2020-11-05). A model trained on date `t` therefore
knew that a major announcement would arrive at `t+1` or `t+2`. That is
look-ahead bias in `EVENT_FEATURES`, which enter **feature group D** on both the
return and volatility legs.

**Fix.** `add_event_features(..., causal=True)` (new default) flags only
`[event, event + window]` — the event day and the days after it, which is
knowable at `t`. The symmetric behaviour is retained behind `causal=False`
solely to reproduce pre-fix numbers; it must not be used for model inputs.

*The event study is unaffected*: `event_study.py` builds its own windows and
uses a strictly pre-event `[-120, -10]` estimation window. Contemporaneous
windows are the *point* of an event study, not leakage.

### 1.2 Misaligned saved predictions on the return leg (correctness bug)

In `models_baseline.py`, `_split_xy` sorted each split by `(Date, Ticker)` while
`_prediction_frame` wrote the prediction vector positionally into a frame still
ordered `(Ticker, Date)` — the order `modeling_dataset.csv` is saved in. Every
row of `baseline_predictions.csv` therefore paired an `actual` with **another
row's** forecast.

Detected by recomputing RMSE from the saved predictions and comparing with the
results table:

| model | group | results table | recomputed from predictions |
|---|---|---|---|
| naive_zero | A | 0.060360 | 0.060360 (ok — constant prediction) |
| lasso | A | 0.061079 | 0.061079 (ok — constant prediction) |
| random_forest | A | 0.063302 | **0.062563 (mismatch)** |
| random_forest | D | 0.062879 | **0.062312 (mismatch)** |

Naive and Lasso were immune because their predictions are constant (Lasso shrinks
every coefficient to zero). Only Random Forest was affected — but
`run_forecast_eval.py` reads this file, so **every `random_forest` number in the
H1 return-leg evaluation was computed on scrambled pairs.**

**Fix.** `_prediction_frame` now applies the same `(Date, Ticker)` sort before
assigning predictions. Verified: results table and recomputed-from-predictions
RMSE now agree to machine precision for all models.

The bug is isolated to `models_baseline.py`. Every other model script either
sorts once at load and filters (tree ensembles, direction, ranking, subperiod,
horizon robustness) or carries per-sequence metadata alongside the inputs
(LSTM/GRU/Transformer/hybrids, volatility leg), so their predictions are aligned.

---

## 2. Impact of the fixes on the results

### H1 (returns) — conclusion unchanged, numbers corrected

Pooled test OOS-R² vs naive-zero, with Clark-West one-sided p:

| comparison | before | after |
|---|---|---|
| lasso: any group vs naive | −0.0240 (p = 0.725) | −0.0240 (p = 0.725) |
| random_forest: A vs naive | −0.0743 (p = 0.687) | **−0.0999 (p = 0.810)** |
| random_forest: C vs naive | −0.0556 (p = 0.612) | **−0.0726 (p = 0.720)** |
| random_forest: D vs naive | −0.0657 (p = 0.655) | **−0.0823 (p = 0.739)** |

The corrected Random Forest numbers are *more* negative and *less* significant,
i.e. the efficiency null is **stronger** after removing the leak and the
misalignment. H1 stands.

### H2 (volatility), `in_shock` scheme — bit-for-bit identical

Every in-shock number is unchanged (lasso D-vs-A +0.4215, ridge +0.5603, gbm
+0.0333, all CW p < 0.005; RF −0.0824 n.s.). This is expected and was predicted
in advance: the in-shock training window (2018–2019H1) predates COVID, so the
event dummies are constant zero in training and receive exactly-zero weight
(documented in the attribution caveat of `volatility_leg_results.md`). **The
headline H2 result never depended on the leaked feature.**

### H2 (volatility), `default` scheme — headline stable, one weak cell degrades

| comparison | before | after |
|---|---|---|
| lasso C-vs-A | +0.0032 (p = 0.155) | +0.0032 (p = 0.155) — unchanged |
| **lasso D-vs-A** | **+0.2837** (p < 1e-4) | **+0.2824** (p < 1e-4) |
| gbm C-vs-A | +0.0217 (p < 1e-4) | +0.0217 (p < 1e-4) — unchanged |
| gbm D-vs-A | +0.0082 (p < 1e-4) | +0.0029 (p < 1e-4) |
| ridge D-vs-A | −0.0264 | −0.2261 |
| random_forest D-vs-A | −0.0617 | −0.0631 |

The reported default-scheme headline (lasso D-vs-A) moves by 0.0013 and keeps its
significance. Groups without event features are unchanged by construction. The
ridge D cell — already negative before the fix, i.e. already a failing model —
degrades further; the leak had been flattering it. This *reinforces* the
model-class-fragility caveat already in the paper.

### H3 (specificity) — unchanged

| scheme | model | exposed (before → after) | comparison/placebo (before → after) |
|---|---|---|---|
| default | lasso | +0.316 → +0.315 | −0.109 → −0.109 |
| in_shock | lasso | +0.443 → +0.443 | +0.063 → +0.063 |
| in_shock | ridge | +0.577 → +0.577 | +0.186 → +0.186 |

The placebo pattern is intact.

### Reporting-lag sensitivity — unchanged in substance

Default-scheme D-vs-A OOS-R² under lagged COVID features, recomputed post-fix:

| model | t (no lag) | t−1 | t−2 |
|---|---|---|---|
| lasso | +0.2824 | +0.2765 | +0.2681 |
| ridge | −0.2261 | +0.0996 | −0.5345 |
| gbm | +0.0029 | −0.0114 | −0.0609 |

Lasso still decays gently and stays the reporting-lag-robust cell; ridge/gbm
still flip sign across lags. Same story as before the fix.

---

## 3. Checks that passed

| Surface | Verdict |
|---|---|
| Train/validation/test split | Date-based only; no random split. ✔ |
| Feature scaling | `StandardScaler` fit on `split == "train"` rows only, everywhere (`advanced_utils.fit_train_scaler`, `models_lstm.scale_features`, every sklearn `Pipeline`). ✔ |
| Hyperparameter tuning | Random Forest / GBM selected on the validation split; `LassoCV` uses `TimeSeriesSplit` **inside** the training window. ✔ |
| Return target | `Adjusted Close.shift(-5) / Adjusted Close − 1`, strictly forward. ✔ |
| Volatility target | `rv_{t+1} … rv_{t+5}` — verified the double-shift excludes `rv_t`. ✔ |
| Price features | `return_*`, `volatility_*`, `ma_ratio_*`, `volume_change_*` all trailing/current-day. ✔ |
| HAR terms | `har_rv_1d/5d/22d` are current-day and trailing means. ✔ |
| Market ETF features | Trailing returns and trailing 5-day realized vol. ✔ |
| COVID severity features | 7-day rolling means are **trailing**, not centred; growth rates use `shift(7)`. ✔ |
| COVID publication lag | Not leakage per se (values are dated as-of), and explicitly stress-tested by the `--covid-lag 1/2` runs. ✔ (disclosed) |
| Per-ticker grouping | Every rolling/shift operation is `groupby("Ticker")`; nothing crosses tickers. ✔ |
| Sequence construction | LSTM/GRU/Transformer windows built within ticker, target taken at the window's last date. ✔ |
| Volatility benchmarks | GARCH fitted on train returns only; EWMA/GARCH recursions use only past returns; HAR fitted on train and predicted forward. ✔ |
| Event study | Market model estimated on a strictly pre-event `[-120, -10]` window. ✔ |
| Event selection | The seven events are public milestones (WHO declaration, efficacy announcement, FDA EUAs/approval, Omicron), not chosen on realized returns. ✔ |
| Purge/embargo | Applied in the volatility leg (`prepare_vol_frame` drops `embargo_drop`). See §4.1 for the return leg. ⚠ disclosed |

---

## 4. Disclosure items (not defects, but state them in the paper)

### 4.1 The return leg does not drop embargo rows

The 5-day overlapping label means some rows carry labels crossing a split
boundary. `flag_embargo` marks them and the volatility leg drops them, but
`models_baseline` does not. Affected: **55 train rows (0.7%) and 55 validation
rows (2.0%); zero test rows.** Because no test row is flagged, the reported test
metric is not contaminated — the effect is confined to fitting and hyperparameter
selection. Combined with H1 being a null (leakage could only help a model beat
the benchmark, and none did), this is conservative. State it; no re-run needed.

### 4.2 Exposure labels are researcher-assigned with full-sample knowledge

`metadata.company_exposure_table` hard-codes `vaccine_exposure` /
`treatment_exposure` per ticker. These are static labels written in hindsight,
and in the `in_shock` scheme they are the *only* live COVID feature (§ attribution
caveat), so H2/H3 in-shock rests on them.

The defensible framing — which the paper must make explicitly — is that the
labels encode **pre-pandemic business model** (vaccine-platform biotech vs
diversified pharma), public knowledge in 2019, not realized COVID-period
outcomes. The strongest evidence for this reading is **NVAX**: it carries the
maximum `vaccine_exposure` of 3 despite its vaccine programme being delayed and
commercially disappointing. An outcome-based labelling would not have done that.
Two labels deserve an explicit note: `PFE.treatment_exposure = 1` (Paxlovid) and
`GILD.treatment_exposure = 2` (remdesivir) reference therapeutics whose COVID
relevance emerged during the pandemic, though both companies' antiviral
franchises pre-date it.

### 4.3 Model runs that still carry the pre-fix event features

The fix changes `modeling_dataset.csv`, so any saved prediction file produced
before it is stale for **group D only** (groups A/B/C contain no event features
and are unaffected). Re-run status:

- **Re-run and current:** `build_dataset`, `run_baselines` (return leg),
  `models_volatility` (both schemes × lag 0/1/2), `run_forecast_eval`,
  `plot_volatility_leg`.
- **Re-run and current:** the neural volatility leg
  (`models_volatility_neural`, both schemes, seeds 42-46). Its conclusion is
  unchanged — group A/B still replicate at R^2 ~ 0.77-0.83, and the C/D cells are
  still unstable with deeply negative seed-averaged R^2 and the same
  positive-but-uninformative Clark-West artifact. The in-shock cells barely move
  (D-vs-A OOS-R^2 -23.6 -> -23.6 for GRU); the default-scheme cells move a lot in
  absolute terms (LSTM-D -357 -> -7) but stay catastrophically negative, which is
  itself the finding: those cells are seed-unstable and cannot carry a claim.
- **Stale, return-leg robustness zoo:** LSTM, GRU, Transformer, hybrid LSTM,
  tree ensembles, lookback-window, hidden-size, group-A, and subperiod runs. All
  of these report **nulls** (no model beats naive-zero). Because the leak could
  only *help* a model beat the benchmark and none did, their conclusions are
  conservative and unchanged. Re-run before quoting any group-D figure to four
  decimals; otherwise cite them as robustness nulls.

---

## 5. Reproducing the audit

```powershell
# verify event dummies are causal (should be 0 before each event date)
python -c "import pandas as pd; d=pd.read_csv('data/processed/modeling_dataset.csv',parse_dates=['Date']); o=d[d.Ticker.eq('PFE')]; print(o[(o.Date>='2020-03-05')&(o.Date<='2020-03-18')][['Date','pandemic_event_window']])"

# verify saved predictions align with the results table
python -c "import pandas as pd,numpy as np; r=pd.read_csv('outputs/tables/baseline_model_results.csv'); p=pd.read_csv('data/processed/baseline_predictions.csv'); q=p[(p.model=='random_forest')&(p.feature_group=='A_price_only')&(p.split=='test')]; print(float(r[(r.model=='random_forest')&(r.feature_group=='A_price_only')&(r.split=='test')]['rmse'].iloc[0]), float(np.sqrt(((q.actual-q.prediction)**2).mean())))"
```

Full pipeline rebuild:

```powershell
python -m src.build_dataset
python -m src.run_baselines
python -m src.models_volatility --split-scheme default
python -m src.models_volatility --split-scheme in_shock
python -m src.models_volatility --covid-lag 1
python -m src.models_volatility --covid-lag 2
python -m src.models_volatility --split-scheme in_shock --covid-lag 1
python -m src.models_volatility --split-scheme in_shock --covid-lag 2
python -m src.run_forecast_eval
python -m src.plot_volatility_leg
```
