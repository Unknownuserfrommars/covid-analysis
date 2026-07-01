from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    directional_accuracy = float((np.sign(y_true) == np.sign(y_pred)).mean())
    return {
        "mse": float(mse),
        "rmse": rmse,
        "mae": float(mae),
        "r2": float(r2),
        "directional_accuracy": directional_accuracy,
    }


def metric_row(
    model_name: str,
    feature_group: str,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "model": model_name,
        "feature_group": feature_group,
        "split": split,
    }
    row.update(regression_metrics(y_true, y_pred))
    if extra:
        row.update(extra)
    return row


def summarize_best_models(results: pd.DataFrame, split: str = "validation") -> pd.DataFrame:
    subset = results[results["split"].eq(split)].copy()
    if subset.empty:
        return subset
    return subset.sort_values(["rmse", "mae"]).groupby("feature_group", as_index=False).head(1)


# ---------------------------------------------------------------------------
# Forecast-evaluation statistics (design v2, section 4).
#
# These replace blind point-RMSE comparison with proper out-of-sample forecast
# evaluation: Campbell-Thompson OOS R^2, the Clark-West test for *nested*
# models, and the volatility-specific QLIKE / Mincer-Zarnowitz diagnostics, plus
# the Pesaran-Timmermann sign-predictability test for the return leg.
# ---------------------------------------------------------------------------


def oos_r2(y: np.ndarray, pred: np.ndarray, bench_pred: np.ndarray) -> float:
    """Campbell-Thompson out-of-sample R^2 vs a benchmark forecast.

    R2_OS = 1 - SUM((y - pred)^2) / SUM((y - bench)^2).  > 0 => model beats
    the benchmark. NOTE the benchmark is the rival *forecast* (naive-zero for
    returns, EWMA/GARCH/HAR for volatility), not the target mean.
    """
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    bench_pred = np.asarray(bench_pred, dtype=float)
    sse_model = float(np.sum((y - pred) ** 2))
    sse_bench = float(np.sum((y - bench_pred) ** 2))
    if sse_bench == 0.0:
        return float("nan")
    return 1.0 - sse_model / sse_bench


def _hac_mean_tstat(f: np.ndarray, hac_lags: int) -> tuple[float, float]:
    """Mean of f and its Newey-West/HAC t-stat (regress f on a constant)."""
    f = np.asarray(f, dtype=float)
    f = f[np.isfinite(f)]
    if f.size < 3:
        return float(np.mean(f)) if f.size else float("nan"), float("nan")
    x = np.ones((f.size, 1))
    model = sm.OLS(f, x).fit(cov_type="HAC", cov_kwds={"maxlags": max(0, int(hac_lags))})
    return float(model.params[0]), float(model.tvalues[0])


def clark_west(
    y: np.ndarray,
    pred_restricted: np.ndarray,
    pred_augmented: np.ndarray,
    hac_lags: int = 4,
    dates: np.ndarray | pd.Series | None = None,
) -> dict[str, float]:
    """Clark-West (2007) test for nested forecast comparison.

    Correct when the restricted model is nested in the augmented one
    (benchmark subset of A subset of B ...). A plain RMSE / Diebold-Mariano
    comparison is invalid there. Per out-of-sample observation:

        f_t = (y - pred_r)^2 - [(y - pred_a)^2 - (pred_r - pred_a)^2]

    mean(f_t) > 0 and significant (one-sided) => the augmented model has
    genuinely superior out-of-sample forecasts. HAC standard errors handle the
    autocorrelation induced by the overlapping multi-day horizon; passing
    `dates` first aggregates f_t to one value per date to respect the panel's
    cross-sectional (same-day) correlation (design v2, 5.3).
    """
    y = np.asarray(y, dtype=float)
    pred_restricted = np.asarray(pred_restricted, dtype=float)
    pred_augmented = np.asarray(pred_augmented, dtype=float)
    e_r = y - pred_restricted
    e_a = y - pred_augmented
    f = e_r ** 2 - (e_a ** 2 - (pred_restricted - pred_augmented) ** 2)

    if dates is not None:
        frame = pd.DataFrame({"date": np.asarray(dates), "f": f})
        grouped = frame.groupby("date")["f"].mean()
        f_used = grouped.to_numpy()
        # collapsing to one value per date removes the intra-day overlap, so a
        # small HAC lag on the daily series is enough.
        lags = min(int(hac_lags), max(0, f_used.size - 2))
    else:
        f_used = f
        lags = int(hac_lags)

    mean_f, t_stat = _hac_mean_tstat(f_used, lags)
    p_one_sided = float(1.0 - stats.norm.cdf(t_stat)) if np.isfinite(t_stat) else float("nan")
    return {
        "cw_mean_f": mean_f,
        "cw_tstat": t_stat,
        "cw_pvalue_one_sided": p_one_sided,
        "cw_n": int(np.sum(np.isfinite(f_used))),
    }


def qlike(rv: np.ndarray, h: np.ndarray) -> float:
    """QLIKE loss (Patton 2011), robust to noise in the realized-vol proxy.

    QLIKE = mean( log(h) + rv / h ),  where both rv (realized) and h (forecast)
    are *variances* (>0). Lower is better; penalizes under-prediction of risk.
    """
    rv = np.asarray(rv, dtype=float)
    h = np.asarray(h, dtype=float)
    mask = np.isfinite(rv) & np.isfinite(h) & (h > 0) & (rv >= 0)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.log(h[mask]) + rv[mask] / h[mask]))


def mincer_zarnowitz(rv: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    """Mincer-Zarnowitz regression: RV = a + b*forecast + u.

    Reports the honest 'how much variance of realized vol do we explain' R^2
    plus a joint Wald test of unbiasedness (a=0, b=1).
    """
    rv = np.asarray(rv, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    mask = np.isfinite(rv) & np.isfinite(forecast)
    rv, forecast = rv[mask], forecast[mask]
    if rv.size < 3:
        return {"mz_a": float("nan"), "mz_b": float("nan"), "mz_r2": float("nan"), "mz_pvalue_unbiased": float("nan")}
    x = sm.add_constant(forecast)
    model = sm.OLS(rv, x).fit()
    try:
        wald = model.f_test((np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0.0, 1.0])))
        p_unbiased = float(np.ravel(wald.pvalue)[0])
    except Exception:
        p_unbiased = float("nan")
    return {
        "mz_a": float(model.params[0]),
        "mz_b": float(model.params[1]),
        "mz_r2": float(model.rsquared),
        "mz_pvalue_unbiased": p_unbiased,
    }


def pesaran_timmermann(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Pesaran-Timmermann (1992) test of sign / directional predictability.

    Tests whether the hit-rate beats chance *given* the marginal up/down
    frequencies, so a raw 51.5% may or may not be significant depending on base
    rates. Returns hit-rate, PT statistic (~N(0,1)) and a one-sided p-value.
    """
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[mask], pred[mask]
    n = y.size
    if n < 3:
        return {"hit_rate": float("nan"), "pt_stat": float("nan"), "pt_pvalue_one_sided": float("nan"), "pt_n": int(n)}

    hits = (np.sign(y) == np.sign(pred)).astype(float)
    p_hat = float(hits.mean())
    py = float((y > 0).mean())
    px = float((pred > 0).mean())
    p_star = py * px + (1.0 - py) * (1.0 - px)

    var_phat = p_star * (1.0 - p_star) / n
    var_pstar = (
        ((2.0 * py - 1.0) ** 2) * px * (1.0 - px) / n
        + ((2.0 * px - 1.0) ** 2) * py * (1.0 - py) / n
        + 4.0 * py * px * (1.0 - py) * (1.0 - px) / (n ** 2)
    )
    denom = var_phat - var_pstar
    if denom <= 0:
        return {"hit_rate": p_hat, "pt_stat": float("nan"), "pt_pvalue_one_sided": float("nan"), "pt_n": int(n)}
    pt_stat = (p_hat - p_star) / np.sqrt(denom)
    p_one_sided = float(1.0 - stats.norm.cdf(pt_stat))
    return {"hit_rate": p_hat, "pt_stat": float(pt_stat), "pt_pvalue_one_sided": p_one_sided, "pt_n": int(n)}

