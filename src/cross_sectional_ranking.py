from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .advanced_utils import ensure_output_dirs
from .models_baseline import FEATURE_GROUPS, TARGET


INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


def load_data() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    return pd.read_csv(path, parse_dates=["Date"]).sort_values(["Date", "Ticker"]).reset_index(drop=True)


def daily_rank_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, feature_group, split, date), group in predictions.groupby(["model", "feature_group", "split", "Date"]):
        if len(group) < 4:
            continue
        corr = spearmanr(group["prediction"], group["actual"], nan_policy="omit").correlation
        ranked = group.sort_values("prediction")
        bottom = ranked.head(2)["actual"].mean()
        top = ranked.tail(2)["actual"].mean()
        rows.append(
            {
                "model": model,
                "feature_group": feature_group,
                "split": split,
                "Date": date,
                "spearman_ic": float(corr) if pd.notna(corr) else np.nan,
                "top_minus_bottom_return": float(top - bottom),
                "n_tickers": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def run_ranking_models(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_specs = {
        "ridge_rank": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
        "rf_rank": RandomForestRegressor(
            n_estimators=400,
            max_depth=5,
            min_samples_leaf=20,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
        "momentum_return_5d": None,
    }

    prediction_rows = []
    for group_name, features in FEATURE_GROUPS.items():
        train = data[data["split"].eq("train")]
        for model_name, model in model_specs.items():
            if model_name == "momentum_return_5d":
                if "return_5d" not in data.columns:
                    continue
            else:
                model.fit(train[features], train[TARGET])
            for split in ["train", "validation", "test"]:
                one = data[data["split"].eq(split)].copy()
                if model_name == "momentum_return_5d":
                    pred = one["return_5d"].to_numpy()
                else:
                    pred = model.predict(one[features])
                frame = one[["Date", "Ticker", TARGET]].copy().rename(columns={TARGET: "actual"})
                frame["prediction"] = pred
                frame["model"] = model_name
                frame["feature_group"] = group_name
                frame["split"] = split
                prediction_rows.append(frame)

    predictions = pd.concat(prediction_rows, ignore_index=True)
    daily = daily_rank_metrics(predictions)
    results = (
        daily.groupby(["model", "feature_group", "split"], as_index=False)
        .agg(
            mean_spearman_ic=("spearman_ic", "mean"),
            median_spearman_ic=("spearman_ic", "median"),
            mean_top_minus_bottom_return=("top_minus_bottom_return", "mean"),
            hit_rate_positive_spread=("top_minus_bottom_return", lambda s: float((s > 0).mean())),
            n_dates=("Date", "nunique"),
        )
        .sort_values(["split", "mean_spearman_ic"], ascending=[True, False])
    )
    return results, daily, predictions


def write_html(fig, filename: str) -> None:
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame, daily: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].copy()
    fig = px.bar(
        test,
        x="feature_group",
        y="mean_spearman_ic",
        color="model",
        barmode="group",
        title="Cross-Sectional Ranking: Mean Test Spearman IC",
        hover_data=["mean_top_minus_bottom_return", "hit_rate_positive_spread"],
    )
    fig.update_layout(width=1150, height=650)
    write_html(fig, "cross_sectional_ranking_ic.html")

    best = test.sort_values("mean_spearman_ic", ascending=False).head(1)
    if not best.empty:
        model = best.iloc[0]["model"]
        feature_group = best.iloc[0]["feature_group"]
        plot_daily = daily[
            daily["split"].eq("test")
            & daily["model"].eq(model)
            & daily["feature_group"].eq(feature_group)
        ].copy()
        fig = px.line(
            plot_daily,
            x="Date",
            y="spearman_ic",
            title=f"Daily Test Spearman IC: {model} / {feature_group}",
        )
        fig.add_hline(y=0, line_color="black", line_width=1)
        fig.update_layout(width=1150, height=550)
        write_html(fig, "cross_sectional_ranking_daily_ic.html")

    pivot = test.pivot_table(index="feature_group", columns="model", values="mean_spearman_ic", aggfunc="max")
    fig_static, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Cross-Sectional Ranking: Mean Test Spearman IC")
    ax.set_ylabel("Mean Spearman IC")
    ax.axhline(0, color="black", linewidth=1)
    ax.tick_params(axis="x", rotation=25)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "cross_sectional_ranking_ic.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def main() -> None:
    ensure_output_dirs()
    data = load_data()
    results, daily, predictions = run_ranking_models(data)
    results_path = config.TABLES_DIR / "cross_sectional_ranking_results.csv"
    daily_path = config.TABLES_DIR / "cross_sectional_ranking_daily.csv"
    predictions_path = config.PROCESSED_DIR / "cross_sectional_ranking_predictions.csv"
    results.to_csv(results_path, index=False)
    daily.to_csv(daily_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    save_plots(results, daily)
    print("Cross-sectional ranking complete")
    print(f"Results: {results_path}")
    print(f"Daily metrics: {daily_path}")
    print(f"Predictions: {predictions_path}")
    print()
    print("Test ranking metrics:")
    print(
        results[results["split"].eq("test")]
        .sort_values("mean_spearman_ic", ascending=False)
        .head(12)
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
