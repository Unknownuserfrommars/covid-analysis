"""Publication-quality static figures for the paper (matplotlib, APA-oriented).

The volatility leg previously produced only interactive Plotly HTML, which cannot
be placed in the manuscript. This module renders the results figures as 300-dpi
PNGs sized for a journal column.

Design choices, applied consistently:
  * Two-series categorical palette (blue / amber) validated for colour-vision
    deficiency; a hatch pattern carries the same distinction so every figure also
    reads correctly in greyscale print.
  * Realized/actual quantities are drawn in neutral ink, never a categorical hue,
    so "truth" is never mistaken for one of the competing models.
  * Value labels are printed directly on bars, which is also what licenses the
    lighter amber against a white surface.
  * Horizontal grid only, recessive; no chart junk, no dual axes.

Run:  python -m src.plot_paper_figures
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config


FIGURES_DIR = config.FIGURES_DIR / "paper"

# Validated two-series categorical palette (CVD ΔE 31.5 protan / 29.6 tritan).
BLUE = "#2a78d6"
AMBER = "#eda100"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#d8d7d3"

# Secondary encoding so the pair survives greyscale printing.
HATCH_A = ""
HATCH_B = "///"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 9,
            "font.family": "sans-serif",
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": INK_SOFT,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def _finish(ax, *, ylabel: str, title: str, xgrid: bool = False) -> None:
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=10)
    ax.grid(axis="y", visible=True)
    ax.grid(axis="x", visible=xgrid)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def _label_bars(ax, bars, fmt="{:+.3f}", fontsize=7) -> None:
    for b in bars:
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.012 * (1 if h >= 0 else -1) * max(1e-9, abs(ax.get_ylim()[1] - ax.get_ylim()[0]))
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + off,
            fmt.format(h),
            ha="center",
            va=va,
            fontsize=fontsize,
            color=INK,
        )


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
def _eval_vol() -> pd.DataFrame:
    path = config.TABLES_DIR / "forecast_eval_volatility.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.run_forecast_eval` first.")
    return pd.read_csv(path)


def _eval_ret() -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / "forecast_eval_return.csv")


def _cell(ev, scheme, comparison, exposure="all", subperiod="all", col="oos_r2_aug_vs_restricted"):
    d = ev[
        ev["split_scheme"].eq(scheme)
        & ev["comparison"].eq(comparison)
        & ev["subperiod"].eq(subperiod)
        & ev["exposure_group"].eq(exposure)
    ]
    return float(d[col].iloc[0]) if len(d) else np.nan


ESTIMATORS = [("lasso", "Lasso"), ("ridge", "Ridge"), ("random_forest", "Random\nForest"), ("gbm", "Gradient\nBoosting")]


# ---------------------------------------------------------------------------
# Figure 1 — H2: nested OOS-R^2 (Group D vs Group A) by estimator and split
# ---------------------------------------------------------------------------
def fig_h2_nested_oos_r2(ev: pd.DataFrame) -> None:
    labels = [lab for _, lab in ESTIMATORS]
    default = [_cell(ev, "default", f"{m}:D_all_features_vs_A") for m, _ in ESTIMATORS]
    inshock = [_cell(ev, "in_shock", f"{m}:D_all_features_vs_A") for m, _ in ESTIMATORS]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    b1 = ax.bar(x - w / 2, default, w, label="Default split (test 2022–2023)",
                color=BLUE, edgecolor="white", linewidth=0.8, hatch=HATCH_A)
    b2 = ax.bar(x + w / 2, inshock, w, label="In-shock split (test 2020–2021)",
                color=AMBER, edgecolor="white", linewidth=0.8, hatch=HATCH_B)

    ax.axhline(0, color=INK_SOFT, linewidth=1.0)
    ax.set_xticks(x, labels)
    lo = min(min(default), min(inshock))
    hi = max(max(default), max(inshock))
    ax.set_ylim(lo - 0.14 * (hi - lo), hi + 0.14 * (hi - lo))
    _label_bars(ax, b1)
    _label_bars(ax, b2)
    # Legend below the plot: an in-axes legend collides with the tallest bar's
    # value label.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _finish(
        ax,
        ylabel="Out-of-sample $R^2$ vs. Group A",
        title="Adding COVID-19 information to price history (Group D vs. Group A)",
    )
    ax.text(
        0.0, -0.34,
        "Positive values indicate the augmented model improves on the price-history baseline.",
        transform=ax.transAxes, fontsize=7.5, color=INK_SOFT,
    )
    _save(fig, "fig_h2_nested_oos_r2.png")


# ---------------------------------------------------------------------------
# Figure 2 — H3: exposure subgroup (placebo) comparison
# ---------------------------------------------------------------------------
def fig_h3_exposure(ev: pd.DataFrame) -> None:
    rows = [
        ("default", "lasso", "Default\nLasso"),
        ("in_shock", "lasso", "In-shock\nLasso"),
        ("in_shock", "ridge", "In-shock\nRidge"),
    ]
    exposed = [_cell(ev, s, f"{m}:D_all_features_vs_A", "vaccine_exposed") for s, m, _ in rows]
    comparison = [_cell(ev, s, f"{m}:D_all_features_vs_A", "comparison") for s, m, _ in rows]
    labels = [lab for _, _, lab in rows]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    b1 = ax.bar(x - w / 2, exposed, w, label="COVID-product-exposed firms",
                color=BLUE, edgecolor="white", linewidth=0.8, hatch=HATCH_A)
    b2 = ax.bar(x + w / 2, comparison, w, label="Comparison firms (placebo)",
                color=AMBER, edgecolor="white", linewidth=0.8, hatch=HATCH_B)

    ax.axhline(0, color=INK_SOFT, linewidth=1.0)
    ax.set_xticks(x, labels)
    ax.set_ylim(min(comparison) - 0.10, max(exposed) + 0.10)
    _label_bars(ax, b1)
    _label_bars(ax, b2)
    # Legend below the plot: an in-axes legend collides with the tallest bar's
    # value label.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    _finish(
        ax,
        ylabel="Out-of-sample $R^2$ vs. Group A",
        title="Volatility gain by firm exposure group",
    )
    ax.text(
        0.0, -0.36,
        "Descriptive subgroup comparison; each subgroup uses a different variance denominator.",
        transform=ax.transAxes, fontsize=7.5, color=INK_SOFT,
    )
    _save(fig, "fig_h3_exposure_subgroup.png")


# ---------------------------------------------------------------------------
# Figure 3 — H1: return leg, every model loses to the naive benchmark
# ---------------------------------------------------------------------------
def fig_h1_return(ev_ret: pd.DataFrame) -> None:
    groups = [
        ("A_price_only", "A\nPrice only"),
        ("B_price_market", "B\n+ Market"),
        ("C_price_market_covid", "C\n+ COVID"),
        ("D_all_features", "D\n+ Events,\nexposure"),
    ]
    vals, labels = [], []
    for g, lab in groups:
        d = ev_ret[
            ev_ret["comparison"].eq(f"random_forest:{g}_vs_naive")
            & ev_ret["subperiod"].eq("all")
            & ev_ret["exposure_group"].eq("all")
        ]
        if len(d):
            vals.append(float(d["oos_r2_aug_vs_restricted"].iloc[0]))
            labels.append(lab)

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    bars = ax.bar(np.arange(len(vals)), vals, 0.55, color=BLUE, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color=INK_SOFT, linewidth=1.0)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylim(min(vals) * 1.18, 0.015)
    _label_bars(ax, bars)
    _finish(
        ax,
        ylabel="Out-of-sample $R^2$ vs. naive zero-return",
        title="Return leg: no feature group beats the naive benchmark",
    )
    ax.text(
        0.0, -0.26,
        "Random Forest shown; every value is negative and Clark–West fails to reject in all cases.",
        transform=ax.transAxes, fontsize=7.5, color=INK_SOFT,
    )
    _save(fig, "fig_h1_return_oos_r2.png")


# ---------------------------------------------------------------------------
# Figure 4 — forecast vs realized volatility through the shock
# ---------------------------------------------------------------------------
def fig_forecast_vs_realized() -> None:
    path = config.PROCESSED_DIR / "volatility_predictions_in_shock.csv"
    preds = pd.read_csv(path, parse_dates=["Date"])
    preds = preds[preds["split"].eq("test")]

    gbm = preds[preds["model"].eq("gbm") & preds["feature_group"].eq("D_all_features")]
    har = preds[preds["model"].eq("har")]
    daily = (
        gbm.groupby("Date").agg(realized=("actual_vol", "mean"), model=("pred_vol", "mean"))
        .join(har.groupby("Date").agg(har=("pred_vol", "mean")))
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.plot(daily["Date"], daily["realized"], color=INK_SOFT, linewidth=1.6, label="Realized (forward 5-day)")
    ax.plot(daily["Date"], daily["model"], color=BLUE, linewidth=1.3, label="Gradient Boosting, Group D")
    ax.plot(daily["Date"], daily["har"], color=AMBER, linewidth=1.3, linestyle="--", label="HAR benchmark")
    ax.legend(loc="upper right")
    _finish(
        ax,
        ylabel="Volatility (forward 5-day realized)",
        title="Forecast vs. realized volatility, in-shock test window",
    )
    ax.set_xlabel("Date")
    _save(fig, "fig_forecast_vs_realized.png")


# ---------------------------------------------------------------------------
# Figure 5 — Mincer-Zarnowitz calibration
# ---------------------------------------------------------------------------
def fig_mincer_zarnowitz() -> None:
    path = config.PROCESSED_DIR / "volatility_predictions_in_shock.csv"
    preds = pd.read_csv(path, parse_dates=["Date"])
    preds = preds[preds["split"].eq("test")]
    gbm = preds[preds["model"].eq("gbm") & preds["feature_group"].eq("D_all_features")]

    x = gbm["pred_vol"].to_numpy()
    y = gbm["actual_vol"].to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    b, a = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    line = np.linspace(x.min(), x.max(), 50)

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(x, y, s=5, color=BLUE, alpha=0.22, linewidths=0, label="Test observations")
    ax.plot(line, line, color=INK_SOFT, linewidth=1.4, linestyle="--", label="Perfect calibration ($a$=0, $b$=1)")
    ax.plot(line, a + b * line, color=AMBER, linewidth=1.6,
            label=f"Fitted: $b$={b:.2f}, $R^2$={r2:.2f}")
    ax.legend(loc="upper left", markerscale=3.0)
    _finish(ax, ylabel="Realized volatility", title="Mincer–Zarnowitz calibration")
    ax.set_xlabel("Forecast volatility")
    ax.grid(axis="x", visible=True)
    _save(fig, "fig_mincer_zarnowitz.png")


# ---------------------------------------------------------------------------
# Figure 6 — volatility benchmark ordering
# ---------------------------------------------------------------------------
def fig_benchmark_rmse() -> None:
    d = pd.read_csv(config.TABLES_DIR / "volatility_model_results.csv")
    di = pd.read_csv(config.TABLES_DIR / "volatility_model_results_in_shock.csv")

    def rmse(df, model, group=None):
        t = df[df["split"].eq("test") & df["model"].eq(model)]
        if group:
            t = t[t["feature_group"].eq(group)]
        return float(t["rmse"].iloc[0]) if len(t) else np.nan

    rows = [
        ("garch", None, "GARCH(1,1)"),
        ("ewma", None, "EWMA"),
        ("har", None, "HAR"),
        ("random_forest", "A_price_only", "Random\nForest (A)"),
        ("gbm", "A_price_only", "Gradient\nBoosting (A)"),
    ]
    default = [rmse(d, m, g) for m, g, _ in rows]
    inshock = [rmse(di, m, g) for m, g, _ in rows]
    labels = [lab for _, _, lab in rows]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    b1 = ax.bar(x - w / 2, default, w, label="Default split", color=BLUE,
                edgecolor="white", linewidth=0.8, hatch=HATCH_A)
    b2 = ax.bar(x + w / 2, inshock, w, label="In-shock split", color=AMBER,
                edgecolor="white", linewidth=0.8, hatch=HATCH_B)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(max(default), max(inshock)) * 1.22)
    _label_bars(ax, b1, fmt="{:.3f}")
    _label_bars(ax, b2, fmt="{:.3f}")
    ax.legend(loc="upper right")
    _finish(ax, ylabel="Test RMSE (log volatility)",
            title="Volatility benchmark accuracy (lower is better)")
    _save(fig, "fig_benchmark_rmse.png")


def main() -> None:
    _style()
    config.ensure_directories()
    ev = _eval_vol()
    fig_h2_nested_oos_r2(ev)
    fig_h3_exposure(ev)
    fig_h1_return(_eval_ret())
    fig_forecast_vs_realized()
    fig_mincer_zarnowitz()
    fig_benchmark_rmse()
    print(f"\nPaper figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
