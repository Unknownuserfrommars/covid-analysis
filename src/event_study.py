from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats

from . import config


ESTIMATION_WINDOW = (-120, -10)
EVENT_WINDOWS = [(-1, 1), (-2, 2), (-5, 5)]
MAX_EVENT_WINDOW = (-5, 5)
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


@dataclass(frozen=True)
class MarketModel:
    alpha: float
    beta: float
    n_obs: int
    r_squared: float


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel_path = config.PROCESSED_DIR / "modeling_dataset.csv"
    events_path = config.EXTERNAL_DIR / "covid_events.csv"
    exposure_path = config.EXTERNAL_DIR / "company_exposure.csv"
    for path in [panel_path, events_path, exposure_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")

    panel = pd.read_csv(panel_path, parse_dates=["Date"])
    events = pd.read_csv(events_path, parse_dates=["event_date"])
    exposure = pd.read_csv(exposure_path)
    return panel, events, exposure


def _prepare_returns(panel: pd.DataFrame, exposure: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "Date",
        "Ticker",
        "return_1d",
        "SPY_return_1d",
        "Company_Group",
        "vaccine_exposure",
        "treatment_exposure",
    ]
    missing = [col for col in keep if col not in panel.columns]
    if missing:
        raise KeyError(f"Missing columns for event study: {missing}")

    returns = panel[keep].copy()
    returns = returns.dropna(subset=["return_1d", "SPY_return_1d"])
    returns = returns.rename(columns={"return_1d": "stock_return", "SPY_return_1d": "market_return"})
    returns["vaccine_group"] = np.where(
        returns["vaccine_exposure"].fillna(0).gt(0),
        "vaccine_exposed",
        "comparison_or_treatment",
    )
    return returns.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def _affected_tickers(event: pd.Series, available_tickers: list[str]) -> list[str]:
    affected = str(event["affected_company"]).strip()
    if affected.lower() == "all":
        return available_tickers
    requested = [item.strip() for item in affected.split(",") if item.strip()]
    return [ticker for ticker in requested if ticker in available_tickers]


def _event_trading_index(trading_days: pd.DataFrame, event_date: pd.Timestamp) -> int | None:
    after = trading_days[trading_days["Date"].ge(event_date)].head(1)
    if after.empty:
        return None
    return int(after["trading_index"].iloc[0])


def _fit_market_model(estimation: pd.DataFrame) -> MarketModel | None:
    estimation = estimation.dropna(subset=["stock_return", "market_return"])
    if len(estimation) < 30:
        return None
    x = estimation["market_return"].to_numpy(dtype=float)
    y = estimation["stock_return"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    alpha, beta = np.linalg.lstsq(design, y, rcond=None)[0]
    expected = alpha + beta * x
    ss_res = float(np.sum((y - expected) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return MarketModel(alpha=float(alpha), beta=float(beta), n_obs=len(estimation), r_squared=r_squared)


def _safe_ttest(values: pd.Series) -> tuple[float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if len(clean) < 2 or clean.std(ddof=1) == 0:
        return np.nan, np.nan
    test = stats.ttest_1samp(clean, popmean=0.0, nan_policy="omit")
    return float(test.statistic), float(test.pvalue)


def run_event_study() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel, events, exposure = _load_inputs()
    returns = _prepare_returns(panel, exposure)

    trading_days = returns[["Date"]].drop_duplicates().sort_values("Date").reset_index(drop=True)
    trading_days["trading_index"] = range(len(trading_days))
    indexed = returns.merge(trading_days, on="Date", how="left")

    available_tickers = sorted(indexed["Ticker"].unique())
    model_rows = []
    daily_rows = []
    car_rows = []

    for _, event in events.iterrows():
        event_idx = _event_trading_index(trading_days, event["event_date"])
        if event_idx is None:
            continue
        tickers = _affected_tickers(event, available_tickers)
        actual_event_date = trading_days.loc[event_idx, "Date"]

        for ticker in tickers:
            one = indexed[indexed["Ticker"].eq(ticker)].copy()
            if one.empty or event_idx not in set(one["trading_index"]):
                continue

            est_start = event_idx + ESTIMATION_WINDOW[0]
            est_end = event_idx + ESTIMATION_WINDOW[1]
            estimation = one[one["trading_index"].between(est_start, est_end)]
            model = _fit_market_model(estimation)
            if model is None:
                continue

            event_obs = one[
                one["trading_index"].between(
                    event_idx + MAX_EVENT_WINDOW[0], event_idx + MAX_EVENT_WINDOW[1]
                )
            ].copy()
            if event_obs.empty:
                continue
            event_obs["event_day"] = event_obs["trading_index"] - event_idx
            event_obs["expected_return"] = model.alpha + model.beta * event_obs["market_return"]
            event_obs["abnormal_return"] = event_obs["stock_return"] - event_obs["expected_return"]

            model_rows.append(
                {
                    "event_date": event["event_date"],
                    "actual_event_trading_date": actual_event_date,
                    "event_name": event["event_name"],
                    "event_type": event["event_type"],
                    "event_direction": event["event_direction"],
                    "affected_company": event["affected_company"],
                    "ticker": ticker,
                    "alpha": model.alpha,
                    "beta": model.beta,
                    "estimation_n_obs": model.n_obs,
                    "estimation_r_squared": model.r_squared,
                }
            )

            meta_cols = [
                "Company_Group",
                "vaccine_group",
                "vaccine_exposure",
                "treatment_exposure",
            ]
            first_meta = event_obs[meta_cols].iloc[0].to_dict()
            for _, obs in event_obs.iterrows():
                daily_rows.append(
                    {
                        "event_date": event["event_date"],
                        "actual_event_trading_date": actual_event_date,
                        "event_name": event["event_name"],
                        "event_type": event["event_type"],
                        "event_direction": event["event_direction"],
                        "event_importance": event["event_importance"],
                        "ticker": ticker,
                        "Date": obs["Date"],
                        "event_day": int(obs["event_day"]),
                        "stock_return": obs["stock_return"],
                        "market_return": obs["market_return"],
                        "expected_return": obs["expected_return"],
                        "abnormal_return": obs["abnormal_return"],
                        **first_meta,
                    }
                )

            for window_start, window_end in EVENT_WINDOWS:
                window_obs = event_obs[event_obs["event_day"].between(window_start, window_end)]
                if window_obs.empty:
                    continue
                car_rows.append(
                    {
                        "event_date": event["event_date"],
                        "actual_event_trading_date": actual_event_date,
                        "event_name": event["event_name"],
                        "event_type": event["event_type"],
                        "event_direction": event["event_direction"],
                        "event_importance": event["event_importance"],
                        "ticker": ticker,
                        "window": f"[{window_start},{window_end}]",
                        "window_start": window_start,
                        "window_end": window_end,
                        "car": float(window_obs["abnormal_return"].sum()),
                        **first_meta,
                    }
                )

    daily_ar = pd.DataFrame(daily_rows)
    car = pd.DataFrame(car_rows)
    model_params = pd.DataFrame(model_rows)
    summary = summarize_car(car)
    return daily_ar, car, summary, model_params


def summarize_car(car: pd.DataFrame) -> pd.DataFrame:
    if car.empty:
        return pd.DataFrame()

    groupings = [
        ["window"],
        ["window", "event_type"],
        ["window", "event_direction"],
        ["window", "vaccine_group"],
        ["window", "event_type", "vaccine_group"],
    ]
    rows = []
    for grouping in groupings:
        for keys, group in car.groupby(grouping, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            values = group["car"].dropna()
            t_stat, p_value = _safe_ttest(values)
            row = {col: value for col, value in zip(grouping, keys)}
            row.update(
                {
                    "grouping": "+".join(grouping),
                    "n": int(len(values)),
                    "mean_car": float(values.mean()) if len(values) else np.nan,
                    "median_car": float(values.median()) if len(values) else np.nan,
                    "std_car": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                    "t_stat": t_stat,
                    "p_value": p_value,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _write_html(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def _write_png(fig, filename: str) -> None:
    try:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = config.FIGURES_DIR / filename
        fig.write_image(path, scale=2)
        print(f"Wrote {path}")
    except Exception as exc:
        print(f"Skipped PNG {filename}: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run COVID/vaccine event-study analysis.")
    parser.add_argument(
        "--png",
        action="store_true",
        help="Also export static PNG files. This can be slow if Kaleido/Chrome is cold.",
    )
    return parser.parse_args()


def make_plots(
    daily_ar: pd.DataFrame, car: pd.DataFrame, summary: pd.DataFrame, write_png: bool = False
) -> None:
    if daily_ar.empty or car.empty:
        print("No event-study observations available; skipping plots.")
        return

    curve = (
        daily_ar.sort_values(["event_name", "ticker", "event_day"])
        .assign(cumulative_ar=lambda df: df.groupby(["event_name", "ticker"])["abnormal_return"].cumsum())
        .groupby(["event_type", "vaccine_group", "event_day"], as_index=False)["cumulative_ar"]
        .mean()
    )
    fig = px.line(
        curve,
        x="event_day",
        y="cumulative_ar",
        color="event_type",
        line_dash="vaccine_group",
        markers=True,
        title="Average Cumulative Abnormal Return Around Events",
        labels={"event_day": "Trading day relative to event", "cumulative_ar": "Average CAR"},
    )
    fig.update_layout(width=1150, height=650)
    _write_html(fig, "event_study_car_curves.html")
    if write_png:
        _write_png(fig, "event_study_car_curves.png")

    car_22 = car[car["window"].eq("[-2,2]")].copy()
    grouped = (
        car_22.groupby(["event_type", "vaccine_group"], as_index=False)["car"]
        .mean()
        .sort_values("car")
    )
    fig = px.bar(
        grouped,
        x="event_type",
        y="car",
        color="vaccine_group",
        barmode="group",
        title="Mean CAR by Event Type and Company Group, Window [-2,+2]",
        labels={"car": "Mean CAR"},
    )
    fig.update_layout(width=1150, height=650, xaxis_title="Event type")
    _write_html(fig, "event_study_car_by_type.html")
    if write_png:
        _write_png(fig, "event_study_car_by_type.png")

    timeline = (
        car_22.groupby(
            [
                "actual_event_trading_date",
                "event_name",
                "event_type",
                "event_direction",
                "event_importance",
            ],
            as_index=False,
        )["car"]
        .mean()
        .sort_values("actual_event_trading_date")
    )
    fig = px.scatter(
        timeline,
        x="actual_event_trading_date",
        y="car",
        color="event_type",
        symbol="event_direction",
        size="event_importance",
        hover_data=["event_name"],
        title="Event Timeline With Mean CAR, Window [-2,+2]",
        labels={"actual_event_trading_date": "Event trading date", "car": "Mean CAR"},
    )
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(width=1150, height=550)
    _write_html(fig, "event_study_timeline_car.html")
    if write_png:
        _write_png(fig, "event_study_timeline_car.png")

    heat = car_22.pivot_table(index="ticker", columns="event_name", values="car", aggfunc="mean")
    heat_abs_max = float(np.nanmax(np.abs(heat.to_numpy()))) if not heat.empty else 0.0
    fig = px.imshow(
        heat,
        color_continuous_scale="RdBu_r",
        zmin=-heat_abs_max,
        zmax=heat_abs_max,
        title="Ticker-Level CAR Heatmap, Window [-2,+2]",
        labels={"color": "CAR"},
        aspect="auto",
    )
    fig.update_layout(width=1200, height=650)
    _write_html(fig, "event_study_car_heatmap.html")

    sig = summary[summary["grouping"].eq("window+event_type")].copy()
    if not sig.empty:
        sig = sig.sort_values(["window", "mean_car"])
        fig = px.bar(
            sig,
            x="event_type",
            y="mean_car",
            color="p_value",
            facet_col="window",
            color_continuous_scale="Viridis_r",
            title="Mean CAR and p-values by Event Type",
            hover_data=["n", "t_stat", "p_value"],
        )
        fig.update_layout(width=1250, height=550)
        _write_html(fig, "event_study_summary_by_type.html")


def main() -> None:
    args = parse_args()
    config.ensure_directories()
    daily_ar, car, summary, model_params = run_event_study()

    daily_path = config.PROCESSED_DIR / "event_study_daily_ar.csv"
    car_path = config.PROCESSED_DIR / "event_study_car.csv"
    summary_path = config.TABLES_DIR / "event_study_summary.csv"
    params_path = config.TABLES_DIR / "event_study_market_model_params.csv"

    daily_ar.to_csv(daily_path, index=False)
    car.to_csv(car_path, index=False)
    summary.to_csv(summary_path, index=False)
    model_params.to_csv(params_path, index=False)

    make_plots(daily_ar, car, summary, write_png=args.png)

    print("Event study complete")
    print(f"Daily AR: {daily_path}")
    print(f"CAR: {car_path}")
    print(f"Summary: {summary_path}")
    print(f"Market model params: {params_path}")
    if not summary.empty:
        print()
        print("Summary preview:")
        preview = summary.sort_values(["window", "p_value"], na_position="last").head(12)
        print(preview.to_string(index=False))


if __name__ == "__main__":
    main()
