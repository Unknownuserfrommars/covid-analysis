"""Paper-ready figures + Mincer-Zarnowitz summary for the volatility leg.

Surfaces what ``run_forecast_eval`` already computes (design v2, section 4.2):

  * ``outputs/tables/forecast_eval_mz_summary.csv`` — compact Mincer-Zarnowitz
    table (slope, R^2, unbiasedness p-value) plus QLIKE per comparison, pooled
    over the test window.
  * ``vol_forecast_vs_realized.html`` — cross-sectional mean realized vol vs
    the GBM(D) and HAR forecasts through the 2020-2021 shock window.
  * ``vol_mz_scatter.html`` — realized vs forecast vol with the 45-degree
    rationality line and the fitted MZ regression line.
  * ``vol_oos_r2_by_subperiod.html`` — OOS-R^2 of COVID-augmented (C/D) vs
    price-only (A) GBM by subperiod and exposure group (H2/H3 headline figure).

Run:  python -m src.run_forecast_eval   (first, to refresh the eval table)
      python -m src.plot_volatility_leg
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import config


INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"

# Colorblind-validated pair + neutral: realized truth is deliberately gray so
# the competing forecasts carry the only categorical hues.
COLOR_REALIZED = "#52514e"
COLOR_MODEL = "#2a78d6"  # GBM / vaccine_exposed
COLOR_BENCH = "#eda100"  # HAR / comparison group

HEADLINE_SCHEME = "in_shock"


def _write(fig: go.Figure, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def _load_eval() -> pd.DataFrame:
    path = config.TABLES_DIR / "forecast_eval_volatility.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.run_forecast_eval` first.")
    return pd.read_csv(path)


def _load_predictions(scheme: str = HEADLINE_SCHEME) -> pd.DataFrame:
    suffix = "" if scheme == "default" else f"_{scheme}"
    path = config.PROCESSED_DIR / f"volatility_predictions{suffix}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.models_volatility --split-scheme {scheme}` first.")
    preds = pd.read_csv(path, parse_dates=["Date"])
    return preds[preds["split"].eq("test")].copy()


# ---------------------------------------------------------------------------
# Mincer-Zarnowitz summary table
# ---------------------------------------------------------------------------
def write_mz_summary(ev: pd.DataFrame) -> pd.DataFrame:
    pooled = ev[ev["subperiod"].eq("all") & ev["exposure_group"].eq("all")].copy()
    cols = [
        "split_scheme",
        "comparison",
        "n",
        "mz_b_aug",
        "mz_r2_aug",
        "mz_pvalue_unbiased_aug",
        "qlike_aug",
        "qlike_restricted",
        "oos_r2_aug_vs_restricted",
        "cw_pvalue_one_sided",
    ]
    out = pooled[[c for c in cols if c in pooled.columns]].sort_values(["split_scheme", "comparison"])
    path = config.TABLES_DIR / "forecast_eval_mz_summary.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {path}")
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_forecast_vs_realized(preds: pd.DataFrame) -> None:
    gbm = preds[preds["model"].eq("gbm") & preds["feature_group"].eq("D_all_features")]
    har = preds[preds["model"].eq("har") & preds["feature_group"].eq("A_benchmark")]
    daily = (
        gbm.groupby("Date")
        .agg(realized=("actual_vol", "mean"), gbm_d=("pred_vol", "mean"))
        .join(har.groupby("Date").agg(har=("pred_vol", "mean")))
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily["Date"], y=daily["realized"], name="Realized (fwd 5d)",
            line=dict(color=COLOR_REALIZED, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily["Date"], y=daily["gbm_d"], name="GBM, Group D (COVID + events)",
            line=dict(color=COLOR_MODEL, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily["Date"], y=daily["har"], name="HAR benchmark (price-only)",
            line=dict(color=COLOR_BENCH, width=2),
        )
    )
    fig.update_layout(
        title="Forward 5-Day Realized Volatility vs Forecasts — Cross-Sectional Mean, In-Shock Test (2020-2021)",
        yaxis_title="Volatility (fwd 5-day realized)",
        xaxis_title="Date",
        hovermode="x unified",
        width=1100,
        height=550,
    )
    _write(fig, "vol_forecast_vs_realized.html")


def plot_mz_scatter(preds: pd.DataFrame) -> None:
    gbm = preds[preds["model"].eq("gbm") & preds["feature_group"].eq("D_all_features")]
    x = gbm["pred_vol"].to_numpy()
    y = gbm["actual_vol"].to_numpy()
    b, a = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    line_x = np.linspace(float(x.min()), float(x.max()), 50)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x, y=y, mode="markers", name="Test observations",
            marker=dict(color=COLOR_MODEL, size=5, opacity=0.35),
            hovertemplate="forecast %{x:.4f}<br>realized %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=line_x, y=line_x, mode="lines", name="45° (a=0, b=1)",
            line=dict(color=COLOR_REALIZED, width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=line_x, y=a + b * line_x, mode="lines",
            name=f"MZ fit: b={b:.2f}, R²={r2:.2f}",
            line=dict(color=COLOR_BENCH, width=2),
        )
    )
    fig.update_layout(
        title="Mincer-Zarnowitz: Realized vs Forecast Volatility — GBM Group D, In-Shock Test (2020-2021)",
        xaxis_title="Forecast volatility",
        yaxis_title="Realized volatility",
        width=800,
        height=700,
    )
    _write(fig, "vol_mz_scatter.html")


def plot_oos_r2_by_subperiod(ev: pd.DataFrame) -> None:
    sel = ev[
        ev["split_scheme"].eq(HEADLINE_SCHEME)
        & ev["comparison"].isin(["gbm:C_price_market_covid_vs_A", "gbm:D_all_features_vs_A"])
        & ev["exposure_group"].isin(["vaccine_exposed", "comparison"])
        & ev["subperiod"].ne("all")
    ].copy()
    sel["panel"] = sel["comparison"].map(
        {
            "gbm:C_price_market_covid_vs_A": "GBM: +COVID (C vs A)",
            "gbm:D_all_features_vs_A": "GBM: +COVID+events (D vs A)",
        }
    )
    sel["x"] = sel["panel"] + " · " + sel["subperiod"].astype(str)
    colors = {"vaccine_exposed": COLOR_MODEL, "comparison": COLOR_BENCH}
    names = {"vaccine_exposed": "Vaccine-exposed", "comparison": "Comparison (placebo)"}

    fig = go.Figure()
    for group in ["vaccine_exposed", "comparison"]:
        g = sel[sel["exposure_group"].eq(group)].sort_values("x")
        fig.add_trace(
            go.Bar(
                x=g["x"], y=g["oos_r2_aug_vs_restricted"], name=names[group],
                marker_color=colors[group],
                customdata=g[["cw_pvalue_one_sided"]],
                hovertemplate="%{x}<br>OOS-R² %{y:.3f}<br>Clark-West p %{customdata[0]:.4f}<extra></extra>",
            )
        )
    fig.add_hline(y=0.0, line_color=COLOR_REALIZED, line_width=1)
    fig.update_layout(
        title="OOS-R² of COVID-Augmented vs Price-Only Volatility Forecasts — In-Shock Test, by Subperiod and Exposure",
        yaxis_title="Out-of-sample R² vs Group A",
        barmode="group",
        bargap=0.3,
        width=1000,
        height=550,
    )
    _write(fig, "vol_oos_r2_by_subperiod.html")


def main() -> None:
    config.ensure_directories()
    ev = _load_eval()
    mz = write_mz_summary(ev)
    preds = _load_predictions(HEADLINE_SCHEME)
    plot_forecast_vs_realized(preds)
    plot_mz_scatter(preds)
    plot_oos_r2_by_subperiod(ev)

    key = mz[mz["split_scheme"].eq(HEADLINE_SCHEME) & mz["comparison"].str.contains("D_all_features_vs_HAR")]
    if not key.empty:
        print("\nMincer-Zarnowitz (in-shock, D vs HAR):")
        print(key[["comparison", "mz_b_aug", "mz_r2_aug", "mz_pvalue_unbiased_aug"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
