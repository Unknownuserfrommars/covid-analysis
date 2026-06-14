from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats

from . import config


ESTIMATION_WINDOWS = [(-120, -10), (-90, -10), (-60, -5)]
EVENT_WINDOWS = [(-1, 1), (-2, 2), (-5, 5)]
MARKET_BENCHMARKS = {
    "SPY": "SPY_return_1d",
    "XLV": "XLV_return_1d",
}
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel_path = config.PROCESSED_DIR / "modeling_dataset.csv"
    events_path = config.EXTERNAL_DIR / "covid_events.csv"
    for path in [panel_path, events_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    panel = pd.read_csv(panel_path, parse_dates=["Date"])
    events = pd.read_csv(events_path, parse_dates=["event_date"])
    return panel.sort_values(["Ticker", "Date"]).reset_index(drop=True), events


def fit_market_model(estimation: pd.DataFrame, benchmark_col: str) -> tuple[float, float, int, float] | None:
    est = estimation.dropna(subset=["return_1d", benchmark_col])
    if len(est) < 30:
        return None
    x = est[benchmark_col].to_numpy(dtype=float)
    y = est["return_1d"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    alpha, beta = np.linalg.lstsq(design, y, rcond=None)[0]
    expected = alpha + beta * x
    ss_res = float(np.sum((y - expected) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(alpha), float(beta), int(len(est)), float(r_squared)


def affected_tickers(event: pd.Series, available: list[str]) -> list[str]:
    affected = str(event["affected_company"]).strip()
    if affected.lower() == "all":
        return available
    requested = [item.strip() for item in affected.split(",") if item.strip()]
    return [ticker for ticker in requested if ticker in available]


def event_index(trading_days: pd.DataFrame, event_date: pd.Timestamp) -> int | None:
    match = trading_days[trading_days["Date"].ge(event_date)].head(1)
    if match.empty:
        return None
    return int(match["trading_index"].iloc[0])


def safe_ttest(values: pd.Series) -> tuple[float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if len(clean) < 2 or clean.std(ddof=1) == 0:
        return np.nan, np.nan
    result = stats.ttest_1samp(clean, popmean=0.0, nan_policy="omit")
    return float(result.statistic), float(result.pvalue)


def run_specification(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    benchmark_name: str,
    benchmark_col: str,
    estimation_window: tuple[int, int],
) -> pd.DataFrame:
    returns = panel[
        [
            "Date",
            "Ticker",
            "return_1d",
            benchmark_col,
            "Company_Group",
            "vaccine_exposure",
            "treatment_exposure",
        ]
    ].dropna(subset=["return_1d", benchmark_col]).copy()
    returns["vaccine_group"] = np.where(
        returns["vaccine_exposure"].fillna(0).gt(0),
        "vaccine_exposed",
        "comparison_or_treatment",
    )
    trading_days = returns[["Date"]].drop_duplicates().sort_values("Date").reset_index(drop=True)
    trading_days["trading_index"] = range(len(trading_days))
    indexed = returns.merge(trading_days, on="Date", how="left")
    available_tickers = sorted(indexed["Ticker"].unique())

    car_rows = []
    max_window = max(max(abs(start), abs(end)) for start, end in EVENT_WINDOWS)

    for _, event in events.iterrows():
        idx = event_index(trading_days, event["event_date"])
        if idx is None:
            continue
        actual_event_date = trading_days.loc[idx, "Date"]
        for ticker in affected_tickers(event, available_tickers):
            one = indexed[indexed["Ticker"].eq(ticker)].copy()
            if one.empty or idx not in set(one["trading_index"]):
                continue
            est_start = idx + estimation_window[0]
            est_end = idx + estimation_window[1]
            estimation = one[one["trading_index"].between(est_start, est_end)]
            model = fit_market_model(estimation, benchmark_col)
            if model is None:
                continue
            alpha, beta, n_obs, r_squared = model
            event_obs = one[one["trading_index"].between(idx - max_window, idx + max_window)].copy()
            event_obs["event_day"] = event_obs["trading_index"] - idx
            event_obs["expected_return"] = alpha + beta * event_obs[benchmark_col]
            event_obs["abnormal_return"] = event_obs["return_1d"] - event_obs["expected_return"]

            meta = event_obs[["Company_Group", "vaccine_group", "vaccine_exposure", "treatment_exposure"]].iloc[0]
            for window_start, window_end in EVENT_WINDOWS:
                window_obs = event_obs[event_obs["event_day"].between(window_start, window_end)]
                if window_obs.empty:
                    continue
                car_rows.append(
                    {
                        "benchmark": benchmark_name,
                        "benchmark_col": benchmark_col,
                        "estimation_window": f"[{estimation_window[0]},{estimation_window[1]}]",
                        "estimation_start": estimation_window[0],
                        "estimation_end": estimation_window[1],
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
                        "alpha": alpha,
                        "beta": beta,
                        "estimation_n_obs": n_obs,
                        "estimation_r_squared": r_squared,
                        **meta.to_dict(),
                    }
                )
    return pd.DataFrame(car_rows)


def summarize(car: pd.DataFrame) -> pd.DataFrame:
    groupings = [
        ["benchmark", "estimation_window", "window"],
        ["benchmark", "estimation_window", "window", "event_type"],
        ["benchmark", "estimation_window", "window", "event_type", "vaccine_group"],
    ]
    rows = []
    for grouping in groupings:
        for keys, group in car.groupby(grouping, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            values = group["car"].dropna()
            t_stat, p_value = safe_ttest(values)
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


def write_html(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(summary: pd.DataFrame) -> None:
    by_type = summary[summary["grouping"].eq("benchmark+estimation_window+window+event_type")].copy()
    if by_type.empty:
        return
    focus = by_type[by_type["window"].eq("[-1,1]")].copy()
    fig = px.bar(
        focus,
        x="event_type",
        y="mean_car",
        color="benchmark",
        facet_col="estimation_window",
        barmode="group",
        title="Event Study Robustness: Mean CAR by Event Type, Window [-1,+1]",
        hover_data=["n", "t_stat", "p_value"],
    )
    fig.update_layout(width=1300, height=600)
    write_html(fig, "event_study_robustness_event_type.html")

    pandemic = by_type[by_type["event_type"].eq("pandemic")].copy()
    fig = px.bar(
        pandemic,
        x="window",
        y="mean_car",
        color="benchmark",
        facet_col="estimation_window",
        barmode="group",
        title="Event Study Robustness: Pandemic Mean CAR",
        hover_data=["n", "t_stat", "p_value"],
    )
    fig.update_layout(width=1300, height=600)
    write_html(fig, "event_study_robustness_pandemic.html")


def main() -> None:
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    panel, events = load_inputs()
    frames = []
    for (benchmark_name, benchmark_col), estimation_window in itertools.product(
        MARKET_BENCHMARKS.items(), ESTIMATION_WINDOWS
    ):
        print(f"Running benchmark={benchmark_name}, estimation_window={estimation_window}")
        frames.append(run_specification(panel, events, benchmark_name, benchmark_col, estimation_window))
    car = pd.concat(frames, ignore_index=True)
    summary = summarize(car)

    car_path = config.PROCESSED_DIR / "event_study_robustness_car.csv"
    summary_path = config.TABLES_DIR / "event_study_robustness_summary.csv"
    car.to_csv(car_path, index=False)
    summary.to_csv(summary_path, index=False)
    save_plots(summary)

    print("Event-study robustness complete")
    print(f"CAR: {car_path}")
    print(f"Summary: {summary_path}")
    print()
    preview = summary[
        summary["grouping"].eq("benchmark+estimation_window+window+event_type")
        & summary["event_type"].isin(["pandemic", "vaccine_authorization", "vaccine_result"])
    ].sort_values(["event_type", "window", "benchmark", "estimation_window"])
    print(preview[["benchmark", "estimation_window", "window", "event_type", "n", "mean_car", "t_stat", "p_value"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
