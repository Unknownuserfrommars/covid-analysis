"""Volatility-forecasting leg (design v2, the new *primary* result).

Re-runs the A/B/C/D feature-group ladder on a forward realized-volatility
target instead of returns, against real volatility benchmarks (EWMA / GARCH /
HAR). The question is parallel to the return study but tests something the
market has *not* already closed: does external-shock (COVID) information improve
out-of-sample *risk* forecasts beyond price/market baselines?

Target: ``log_target_fwd_vol_5d`` (log forward realized vol; realized vol is
right-skewed / approximately lognormal so log space keeps RMSE + linear models
well-behaved). Predictions are stored in three aligned spaces so every metric in
``run_forecast_eval`` can be computed downstream:

    prediction      -> forecast in log-vol space (model native)
    pred_vol        -> exp(prediction), forecast volatility level
    pred_var        -> pred_vol**2, forecast variance (for QLIKE)
    actual          -> log_target_fwd_vol_5d
    actual_vol      -> target_fwd_vol_5d
    actual_var      -> target_fwd_var_5d

Run:  python -m src.models_volatility
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config
from .evaluation import regression_metrics
from .feature_engineering import (
    LOG_VOL_TARGET,
    VOL_MARKET_FEATURES,
    VOL_PRICE_FEATURES,
    VOL_TARGET,
    VOL_VAR_TARGET,
)
from .models_baseline import COVID_FEATURES, EVENT_FEATURES, EXPOSURE_FEATURES


# Volatility-leg feature ladder, parallel to the return-leg FEATURE_GROUPS.
# Group A is the HAR / price-only realized-vol baseline; C/D add COVID + events.
VOL_FEATURE_GROUPS = {
    "A_price_only": VOL_PRICE_FEATURES,
    "B_price_market": VOL_PRICE_FEATURES + VOL_MARKET_FEATURES,
    "C_price_market_covid": VOL_PRICE_FEATURES + VOL_MARKET_FEATURES + COVID_FEATURES,
    "D_all_features": VOL_PRICE_FEATURES
    + VOL_MARKET_FEATURES
    + COVID_FEATURES
    + EVENT_FEATURES
    + EXPOSURE_FEATURES,
}

TARGET = LOG_VOL_TARGET
HORIZON = 5
RISKMETRICS_LAMBDA = 0.94
SEED = 42


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------
def load_modeling_dataset() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    return pd.read_csv(path, parse_dates=["Date"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)


# Split schemes. "default" reuses the project split (train 2018-2020, val 2021,
# test 2022-2023). "in_shock" implements design v2 5.1 option 2: train on the
# pre-pandemic window and evaluate out-of-sample on the 2020-2021 COVID-
# information shock itself, which is where the COVID hypothesis actually lives.
SPLIT_SCHEMES = {
    "default": None,
    "in_shock": {
        "train_end": "2019-06-30",
        "validation_end": "2019-12-31",
        "test_end": "2021-12-31",
    },
}


def apply_split_scheme(data: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Return a copy of `data` with `split` (+ recomputed `embargo_drop`) set for
    the requested scheme. Rows outside the scheme's window are dropped."""
    if scheme == "default":
        return data.copy()
    if scheme not in SPLIT_SCHEMES or SPLIT_SCHEMES[scheme] is None:
        raise ValueError(f"Unknown split scheme: {scheme}")
    from .build_dataset import flag_embargo

    bounds = SPLIT_SCHEMES[scheme]
    train_end = pd.Timestamp(bounds["train_end"])
    val_end = pd.Timestamp(bounds["validation_end"])
    test_end = pd.Timestamp(bounds["test_end"])

    out = data.copy()
    d = out["Date"]
    split = np.where(
        d <= train_end,
        "train",
        np.where(d <= val_end, "validation", np.where(d <= test_end, "test", "drop")),
    )
    out["split"] = pd.Categorical(split, categories=["train", "validation", "test", "drop"], ordered=False)
    out = out[out["split"].ne("drop")].copy()
    out["split"] = out["split"].cat.remove_categories(["drop"])
    out["embargo_drop"] = flag_embargo(out, horizon=HORIZON)
    return out.reset_index(drop=True)


def apply_covid_lag(data: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Shift COVID features back by `lag` trading days within each ticker.

    WHO/OWID counts are reported with delay and revised after the fact, so the
    as-of-date values the models see may be optimistic about what was actually
    knowable. Re-running with t-1/t-2 COVID features checks that the C/D-group
    volatility gains do not depend on same-day COVID information (design v2,
    5.6). Rows whose lagged features are undefined become NaN and are dropped
    by `prepare_vol_frame`, keeping the check leakage-safe.
    """
    if lag <= 0:
        return data
    out = data.copy()
    cols = [c for c in COVID_FEATURES if c in out.columns]
    out[cols] = out.groupby("Ticker", sort=False)[cols].shift(lag)
    return out


def prepare_vol_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Drop embargoed rows and rows missing the target/HAR warmup, once, so all
    models and all feature groups share exactly the same evaluation sample."""
    needed = sorted(set(VOL_FEATURE_GROUPS["D_all_features"]) | {TARGET, VOL_TARGET, VOL_VAR_TARGET})
    frame = data.copy()
    if "embargo_drop" in frame.columns:
        frame = frame[~frame["embargo_drop"].astype(bool)]
    frame = frame.dropna(subset=needed).sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return frame


def _prediction_frame(
    frame: pd.DataFrame,
    split: str,
    model_name: str,
    feature_group: str,
    log_pred: np.ndarray,
) -> pd.DataFrame:
    sub = frame[frame["split"].eq(split)][
        ["Date", "Ticker", TARGET, VOL_TARGET, VOL_VAR_TARGET, "vaccine_exposure", "treatment_exposure"]
    ].copy()
    pred_vol = np.exp(log_pred)
    out = pd.DataFrame(
        {
            "Date": sub["Date"].to_numpy(),
            "Ticker": sub["Ticker"].to_numpy(),
            "actual": sub[TARGET].to_numpy(),
            "actual_vol": sub[VOL_TARGET].to_numpy(),
            "actual_var": sub[VOL_VAR_TARGET].to_numpy(),
            "prediction": log_pred,
            "pred_vol": pred_vol,
            "pred_var": pred_vol ** 2,
            "vaccine_exposure": sub["vaccine_exposure"].to_numpy(),
            "treatment_exposure": sub["treatment_exposure"].to_numpy(),
        }
    )
    out["model"] = model_name
    out["feature_group"] = feature_group
    out["split"] = split
    return out


def _result_row(model_name, feature_group, split, y_true_log, log_pred, extra=None) -> dict:
    row = {"model": model_name, "feature_group": feature_group, "split": split}
    # Metrics reported in log-vol space (the modeled quantity).
    row.update(regression_metrics(np.asarray(y_true_log), np.asarray(log_pred)))
    if extra:
        row.update(extra)
    return row


# ---------------------------------------------------------------------------
# Volatility benchmarks ("price/return-history-only" baselines for the vol leg)
# ---------------------------------------------------------------------------
def ewma_forecast(frame: pd.DataFrame, lam: float = RISKMETRICS_LAMBDA) -> pd.Series:
    """RiskMetrics EWMA variance recursion per ticker, forecast forward H days.

    sigma2_t = lam*sigma2_{t-1} + (1-lam)*r2_{t-1}. EWMA variance is a random
    walk, so the H-day-ahead variance forecast is H * sigma2_{t+1|t}. Returns a
    forecast of log forward vol aligned to frame.index.
    """
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    for ticker, one in frame.groupby("Ticker", sort=False):
        one = one.sort_values("Date")
        r = one["return_1d"].to_numpy(dtype=float)
        sigma2 = np.nanvar(r[: min(len(r), 60)]) if len(r) else np.nan
        preds = np.full(len(r), np.nan)
        for i in range(len(r)):
            # sigma2 here is the one-step-ahead variance forecast for day i.
            preds[i] = sigma2
            if np.isfinite(r[i]):
                sigma2 = lam * sigma2 + (1.0 - lam) * r[i] ** 2
        fwd_var = HORIZON * preds
        out.loc[one.index] = np.log(np.sqrt(np.clip(fwd_var, 1e-12, None)))
    return out


def _garch_neg_loglik(params: np.ndarray, r: np.ndarray) -> float:
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
        return 1e10
    n = len(r)
    sigma2 = np.empty(n)
    sigma2[0] = np.var(r) if np.var(r) > 0 else 1e-6
    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
        if sigma2[t] <= 0:
            return 1e10
    ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + r ** 2 / sigma2)
    return -ll


def _fit_garch(r_train: np.ndarray) -> tuple[float, float, float]:
    r_train = r_train[np.isfinite(r_train)]
    var = np.var(r_train) if np.var(r_train) > 0 else 1e-6
    x0 = np.array([0.05 * var, 0.05, 0.90])
    bounds = [(1e-12, None), (0.0, 0.999), (0.0, 0.999)]
    best = None
    for a0, b0 in [(0.05, 0.90), (0.10, 0.85), (0.03, 0.95)]:
        x0 = np.array([var * (1 - a0 - b0), a0, b0])
        res = minimize(_garch_neg_loglik, x0, args=(r_train,), method="L-BFGS-B", bounds=bounds)
        if res.success or best is None or res.fun < best.fun:
            if best is None or res.fun < best.fun:
                best = res
    if best is None:
        return float(0.05 * var), 0.05, 0.90
    return float(best.x[0]), float(best.x[1]), float(best.x[2])


def garch_forecast(frame: pd.DataFrame) -> pd.Series:
    """GARCH(1,1) fitted per ticker on train returns (MLE via scipy), then the
    conditional-variance recursion is run over the full series and the H-day
    forward variance forecast is the sum of multi-step-ahead forecasts.

    Manual MLE keeps this dependency-free (no `arch` package needed).
    """
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    for ticker, one in frame.groupby("Ticker", sort=False):
        one = one.sort_values("Date")
        r_all = one["return_1d"].to_numpy(dtype=float)
        train_mask = one["split"].eq("train").to_numpy()
        r_train = r_all[train_mask]
        r_train = r_train[np.isfinite(r_train)]
        if len(r_train) < 50:
            continue
        omega, alpha, beta = _fit_garch(r_train)
        persistence = alpha + beta
        uncond = omega / max(1e-9, (1.0 - persistence))

        # one-step-ahead conditional variance for each day (uses info up to t-1)
        n = len(r_all)
        sigma2 = np.full(n, np.nan)
        prev = np.var(r_train)
        for t in range(n):
            sigma2[t] = prev  # forecast of variance for day t, made at t-1
            r_t = r_all[t] if np.isfinite(r_all[t]) else 0.0
            prev = omega + alpha * r_t ** 2 + beta * prev
        # H-day forward variance forecast = sum_{k=1..H} E_t[sigma2_{t+k}]
        h1 = sigma2  # sigma2_{t+1|t}
        fwd_var = np.zeros(n)
        for k in range(1, HORIZON + 1):
            fwd_var += uncond + (persistence ** (k - 1)) * (h1 - uncond)
        out.loc[one.index] = np.log(np.sqrt(np.clip(fwd_var, 1e-12, None)))
    return out


def har_forecast(frame: pd.DataFrame) -> pd.Series:
    """HAR-RV baseline (Corsi 2009): OLS of log forward vol on HAR terms, fit on
    train only, predicted everywhere. This is the cleanest price-history-only
    baseline and is exactly Group A under a linear model."""
    from .feature_engineering import VOL_HAR_FEATURES

    out = pd.Series(np.nan, index=frame.index, dtype=float)
    train = frame[frame["split"].eq("train")]
    model = LinearRegression()
    model.fit(train[VOL_HAR_FEATURES], train[TARGET])
    out.loc[frame.index] = model.predict(frame[VOL_HAR_FEATURES])
    return out


# ---------------------------------------------------------------------------
# ML models on the log-vol target across the feature-group ladder
# ---------------------------------------------------------------------------
def _clip_scaled(z_max: float = 5.0) -> FunctionTransformer:
    """Clip standardized features to +/- z_max sigma.

    Several COVID features (e.g. cumulative vaccination rates) are ~constant in
    the 2018-2020 train window but large in the 2022-2023 test window, giving
    them a tiny train std. After train-only standardization their test values
    land hundreds of sigma out, and unregularized-direction linear models
    extrapolate to absurd forecasts. Clipping caps that extrapolation without
    changing in-distribution values, the feature set, or the tree models (which
    never see this transform). This is a leakage-safe, train-fit-only guard."""
    return FunctionTransformer(lambda z: np.clip(z, -z_max, z_max))


def _fit_lasso(x, y):
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clip", _clip_scaled()),
            ("lasso", LassoCV(alphas=np.logspace(-6, 0, 60), cv=TimeSeriesSplit(n_splits=5), max_iter=40000, random_state=SEED)),
        ]
    )
    model.fit(x, y)
    return model


def _fit_ridge(x, y):
    # Ridge gives a cleaner shrunken incremental-R^2 picture than Lasso, which
    # can nuke everything under noise (design v2, 5.6).
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clip", _clip_scaled()),
            ("ridge", RidgeCV(alphas=np.logspace(-4, 4, 40))),
        ]
    )
    model.fit(x, y)
    return model


def _fit_random_forest(x_tr, y_tr, x_val, y_val):
    candidates = [
        {"n_estimators": 400, "max_depth": 6, "min_samples_leaf": 20},
        {"n_estimators": 400, "max_depth": 10, "min_samples_leaf": 20},
        {"n_estimators": 600, "max_depth": 8, "min_samples_leaf": 40},
    ]
    best, best_rmse, best_params = None, float("inf"), {}
    for params in candidates:
        m = RandomForestRegressor(**params, random_state=SEED, n_jobs=-1, max_features="sqrt")
        m.fit(x_tr, y_tr)
        rmse = float(np.sqrt(np.mean((y_val.to_numpy() - m.predict(x_val)) ** 2)))
        if rmse < best_rmse:
            best, best_rmse, best_params = m, rmse, {**params, "validation_rmse_for_selection": rmse}
    return best, best_params


def _fit_gbm(x_tr, y_tr, x_val, y_val):
    candidates = [
        {"n_estimators": 400, "max_depth": 2, "learning_rate": 0.05, "subsample": 0.8},
        {"n_estimators": 600, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8},
    ]
    best, best_rmse, best_params = None, float("inf"), {}
    for params in candidates:
        m = GradientBoostingRegressor(**params, random_state=SEED)
        m.fit(x_tr, y_tr)
        rmse = float(np.sqrt(np.mean((y_val.to_numpy() - m.predict(x_val)) ** 2)))
        if rmse < best_rmse:
            best, best_rmse, best_params = m, rmse, {**params, "validation_rmse_for_selection": rmse}
    return best, best_params


def run_volatility_models(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    results: list[dict] = []
    predictions: list[pd.DataFrame] = []
    coefficients: list[dict] = []

    splits = ["train", "validation", "test"]

    # ---- Benchmarks (feature_group tagged "A_benchmark", one per family) ----
    bench_series = {
        "ewma": ewma_forecast(frame),
        "garch": garch_forecast(frame),
        "har": har_forecast(frame),
    }
    for name, series in bench_series.items():
        for split in splits:
            mask = frame["split"].eq(split)
            log_pred = series[mask].to_numpy()
            y_true = frame.loc[mask, TARGET].to_numpy()
            valid = np.isfinite(log_pred) & np.isfinite(y_true)
            results.append(_result_row(name, "A_benchmark", split, y_true[valid], log_pred[valid]))
            pf = _prediction_frame(frame, split, name, "A_benchmark", np.where(np.isfinite(log_pred), log_pred, np.nan))
            predictions.append(pf)

    # ---- ML ladder ----
    def xy(feature_group_features, split):
        sub = frame[frame["split"].eq(split)]
        return sub[feature_group_features], sub[TARGET]

    for group_name, features in VOL_FEATURE_GROUPS.items():
        x_tr, y_tr = xy(features, "train")
        x_val, y_val = xy(features, "validation")

        lasso = _fit_lasso(x_tr, y_tr)
        ridge = _fit_ridge(x_tr, y_tr)
        rf, rf_params = _fit_random_forest(x_tr, y_tr, x_val, y_val)
        gbm, gbm_params = _fit_gbm(x_tr, y_tr, x_val, y_val)

        fitted = {"lasso": (lasso, {}), "ridge": (ridge, {}), "random_forest": (rf, rf_params), "gbm": (gbm, gbm_params)}
        for model_name, (model, extra) in fitted.items():
            for split in splits:
                x_s, y_s = xy(features, split)
                log_pred = model.predict(x_s)
                results.append(_result_row(model_name, group_name, split, y_s.to_numpy(), log_pred, extra))
                predictions.append(_prediction_frame(frame, split, model_name, group_name, log_pred))

        for feature, coef in zip(features, lasso.named_steps["lasso"].coef_):
            coefficients.append({"feature_group": group_name, "model": "lasso", "feature": feature, "coefficient": float(coef)})
        for feature, coef in zip(features, ridge.named_steps["ridge"].coef_):
            coefficients.append({"feature_group": group_name, "model": "ridge", "feature": feature, "coefficient": float(coef)})

    return (
        pd.DataFrame(results),
        pd.concat(predictions, ignore_index=True),
        pd.DataFrame(coefficients),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Volatility-forecasting leg (design v2).")
    parser.add_argument(
        "--split-scheme",
        choices=sorted(SPLIT_SCHEMES.keys()),
        default="default",
        help="default = train 2018-2020/val 2021/test 2022-2023; "
        "in_shock = train pre-2019H1/val 2019H2/test 2020-2021 shock.",
    )
    parser.add_argument(
        "--covid-lag",
        type=int,
        default=0,
        help="Lag COVID features by N trading days (reporting-lag sensitivity, design v2 5.6).",
    )
    args = parser.parse_args()

    config.ensure_directories()
    data = load_modeling_dataset()
    data = apply_covid_lag(data, args.covid_lag)
    data = apply_split_scheme(data, args.split_scheme)
    frame = prepare_vol_frame(data)
    suffix = "" if args.split_scheme == "default" else f"_{args.split_scheme}"
    if args.covid_lag > 0:
        suffix += f"_covidlag{args.covid_lag}"
    scheme_label = args.split_scheme + (f"_covidlag{args.covid_lag}" if args.covid_lag > 0 else "")
    print(f"Volatility leg [{scheme_label}] sample: {len(frame)} rows, {frame['Ticker'].nunique()} tickers")
    print("Rows by split:")
    print(frame.groupby("split", observed=True).size().to_string())

    results, predictions, coefficients = run_volatility_models(frame)
    results["split_scheme"] = scheme_label
    predictions["split_scheme"] = scheme_label

    results_path = config.TABLES_DIR / f"volatility_model_results{suffix}.csv"
    predictions_path = config.PROCESSED_DIR / f"volatility_predictions{suffix}.csv"
    coef_path = config.TABLES_DIR / f"volatility_linear_coefficients{suffix}.csv"
    results.to_csv(results_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    coefficients.to_csv(coef_path, index=False)

    print("\nVolatility model results (test split, RMSE in log-vol space):")
    test = results[results["split"].eq("test")].sort_values(["feature_group", "rmse"])
    print(test[["model", "feature_group", "rmse", "mae", "r2"]].round(5).to_string(index=False))
    print(f"\nResults: {results_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Coefficients: {coef_path}")


if __name__ == "__main__":
    main()
