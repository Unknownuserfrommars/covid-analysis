from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px

from . import config
from .feature_engineering import EVENT_FEATURES, MARKET_FEATURES, PRICE_FEATURES
from .models_baseline import COVID_FEATURES, EXPOSURE_FEATURES


INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


def _write(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def _load_modeling_dataset() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    df = pd.read_csv(path, parse_dates=["Date"])
    return df.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def _plot_feature_correlation(df: pd.DataFrame) -> None:
    features = (
        PRICE_FEATURES
        + MARKET_FEATURES
        + COVID_FEATURES
        + EVENT_FEATURES
        + EXPOSURE_FEATURES
        + ["target_next_5d_return"]
    )
    features = [feature for feature in features if feature in df.columns]
    corr = df[features].corr(numeric_only=True)
    fig = px.imshow(
        corr,
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Heatmap",
        labels={"color": "Correlation"},
        aspect="auto",
    )
    fig.update_layout(width=1150, height=900)
    _write(fig, "feature_correlation_heatmap.html")


def _plot_target_correlation(df: pd.DataFrame) -> None:
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr(numeric_only=True)["target_next_5d_return"].dropna()
    corr = corr.drop(labels=["target_next_5d_return"], errors="ignore")
    corr_df = (
        corr.reindex(corr.abs().sort_values(ascending=False).index)
        .head(30)
        .reset_index()
    )
    corr_df.columns = ["feature", "correlation_with_target"]
    fig = px.bar(
        corr_df.sort_values("correlation_with_target"),
        x="correlation_with_target",
        y="feature",
        orientation="h",
        color="correlation_with_target",
        color_continuous_scale="RdBu_r",
        title="Top Absolute Correlations With Next 5-Day Return",
    )
    fig.update_layout(width=1000, height=750, yaxis_title="")
    _write(fig, "target_correlation_bar.html")


def _plot_cumulative_returns(df: pd.DataFrame) -> None:
    ret = df[["Date", "Ticker", "return_1d", "Company_Group"]].dropna().copy()
    ret["cumulative_return"] = ret.groupby("Ticker")["return_1d"].transform(
        lambda s: (1 + s).cumprod() - 1
    )
    fig = px.line(
        ret,
        x="Date",
        y="cumulative_return",
        color="Ticker",
        hover_data=["Company_Group"],
        title="Cumulative Returns by Company",
        labels={"cumulative_return": "Cumulative return"},
    )
    fig.update_layout(width=1150, height=650)
    _write(fig, "cumulative_returns_by_company.html")


def _plot_group_cumulative_returns(df: pd.DataFrame) -> None:
    ret = df[["Date", "Ticker", "return_1d", "Company_Group"]].dropna().copy()
    daily_group = (
        ret.groupby(["Date", "Company_Group"], as_index=False)["return_1d"]
        .mean()
        .sort_values(["Company_Group", "Date"])
    )
    daily_group["cumulative_return"] = daily_group.groupby("Company_Group")[
        "return_1d"
    ].transform(lambda s: (1 + s).cumprod() - 1)
    fig = px.line(
        daily_group,
        x="Date",
        y="cumulative_return",
        color="Company_Group",
        title="Average Cumulative Returns by Company Group",
        labels={"cumulative_return": "Average cumulative return"},
    )
    fig.update_layout(width=1150, height=650)
    _write(fig, "cumulative_returns_by_group.html")


def _plot_covid_severity(df: pd.DataFrame) -> None:
    covid = (
        df[
            [
                "Date",
                "new_cases_smoothed",
                "new_deaths_smoothed",
                "vaccination_rate",
            ]
        ]
        .drop_duplicates("Date")
        .sort_values("Date")
    )
    long = covid.melt(
        id_vars="Date",
        value_vars=["new_cases_smoothed", "new_deaths_smoothed", "vaccination_rate"],
        var_name="series",
        value_name="value",
    )
    fig = px.line(
        long,
        x="Date",
        y="value",
        color="series",
        facet_row="series",
        title="COVID Severity and Vaccination Features",
        height=850,
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1150, showlegend=False)
    _write(fig, "covid_severity_vaccination.html")


def _plot_model_performance() -> None:
    path = config.TABLES_DIR / "baseline_model_results.csv"
    if not path.exists():
        print(f"Skipping model performance plot; missing {path}")
        return
    results = pd.read_csv(path)
    test = results[results["split"].eq("test")].copy()
    fig = px.bar(
        test,
        x="feature_group",
        y="rmse",
        color="model",
        barmode="group",
        title="Baseline Model Test RMSE",
        hover_data=["mae", "r2", "directional_accuracy"],
    )
    fig.update_layout(width=1150, height=650, xaxis_title="Feature group")
    _write(fig, "baseline_test_rmse.html")


def _plot_rf_importance() -> None:
    path = config.TABLES_DIR / "random_forest_feature_importances.csv"
    if not path.exists():
        print(f"Skipping RF importance plot; missing {path}")
        return
    rf = pd.read_csv(path)
    top = (
        rf[rf["feature_group"].eq("D_all_features")]
        .sort_values("importance", ascending=False)
        .head(25)
        .sort_values("importance")
    )
    fig = px.bar(
        top,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Viridis",
        title="Random Forest Feature Importances: Group D",
    )
    fig.update_layout(width=1000, height=800, yaxis_title="")
    _write(fig, "random_forest_group_d_importance.html")


def _plot_event_timeline(df: pd.DataFrame) -> None:
    path = config.EXTERNAL_DIR / "covid_events.csv"
    if not path.exists():
        print(f"Skipping event timeline; missing {path}")
        return
    events = pd.read_csv(path, parse_dates=["event_date"])
    events["importance_y"] = events["event_importance"].astype(float)
    fig = px.scatter(
        events,
        x="event_date",
        y="importance_y",
        color="event_type",
        symbol="event_direction",
        size="event_importance",
        hover_data=["event_name", "affected_company"],
        title="Curated COVID and Vaccine Event Timeline",
        labels={"event_date": "Event date", "importance_y": "Event importance"},
    )
    fig.update_layout(width=1150, height=500)
    _write(fig, "event_timeline.html")


def main() -> None:
    df = _load_modeling_dataset()
    _plot_feature_correlation(df)
    _plot_target_correlation(df)
    _plot_cumulative_returns(df)
    _plot_group_cumulative_returns(df)
    _plot_covid_severity(df)
    _plot_model_performance()
    _plot_rf_importance()
    _plot_event_timeline(df)


if __name__ == "__main__":
    main()
