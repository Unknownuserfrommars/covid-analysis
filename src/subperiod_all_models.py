from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from . import config


INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"
MIN_OBS = 20


@dataclass(frozen=True)
class Subperiod:
    regime: str
    label: str
    start: str
    end: str
    note: str


SUBPERIODS = [
    Subperiod("year_2020", "Calendar 2020", "2020-01-01", "2020-12-31", "Full first pandemic year."),
    Subperiod("year_2021", "Calendar 2021", "2021-01-01", "2021-12-31", "Vaccine rollout and reopening year."),
    Subperiod("year_2022", "Calendar 2022", "2022-01-01", "2022-12-31", "First post-acute COVID test year."),
    Subperiod("year_2023", "Calendar 2023", "2023-01-01", "2023-12-31", "Second post-acute COVID test year."),
    Subperiod("covid_crash", "COVID crash", "2020-02-15", "2020-04-30", "Immediate pandemic market crash."),
    Subperiod("acute_covid", "Acute COVID", "2020-01-01", "2020-12-31", "First pandemic year."),
    Subperiod(
        "vaccine_result_authorization",
        "Vaccine results/auth.",
        "2020-11-01",
        "2021-03-31",
        "Vaccine efficacy result and early emergency authorization window.",
    ),
    Subperiod(
        "vaccine_rollout",
        "Vaccine rollout",
        "2021-01-01",
        "2021-12-31",
        "Vaccine rollout, reopening, and full approval year.",
    ),
    Subperiod("delta_wave", "Delta wave", "2021-06-01", "2021-10-31", "Delta wave approximation."),
    Subperiod("omicron_wave", "Omicron wave", "2021-11-01", "2022-03-31", "Omicron classification and early wave."),
    Subperiod(
        "post_acute_2022_2023",
        "Post-acute 2022-2023",
        "2022-01-01",
        "2023-12-31",
        "Original final test period.",
    ),
    Subperiod("full_2020_2023", "Full 2020-2023", "2020-01-01", "2023-12-31", "All COVID-era rows in the dataset."),
]


REGRESSION_SOURCES = [
    ("baseline", "baseline_predictions.csv", "Main naive/Lasso/RF baseline predictions."),
    ("tree_ensemble", "tree_ensemble_predictions.csv", "Decision Tree, ExtraTrees, Gradient Boosting, HistGradientBoosting."),
    ("lstm", "lstm_predictions.csv", "Base LSTM sequence model predictions."),
    ("gru", "gru_predictions.csv", "Base GRU sequence model predictions."),
    ("transformer", "transformer_predictions.csv", "Transformer sequence model predictions."),
    ("neural_tuning", "neural_tuning_predictions.csv", "Tuned LSTM/GRU sweep predictions."),
    ("hybrid_lstm", "hybrid_lstm_predictions.csv", "Hybrid LSTM family predictions."),
    ("cross_sectional_ranking_scores", "cross_sectional_ranking_predictions.csv", "Ranking model scores also evaluated as return predictions."),
]

CLASSIFICATION_SOURCES = [
    ("direction_classification", "direction_classification_predictions.csv", "Direction classifiers for target_next_5d_return > 0."),
]

RANKING_SOURCES = [
    ("cross_sectional_ranking", "cross_sectional_ranking_predictions.csv", "Cross-sectional ranking scores."),
]

EVENT_WINDOW_SOURCES = [
    ("event_window_prediction", "event_window_prediction_predictions.csv", "Event-window CAR prediction models."),
]


def ensure_dirs() -> None:
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)


def subperiod_mask(frame: pd.DataFrame, period: Subperiod) -> pd.Series:
    return frame["Date"].between(pd.Timestamp(period.start), pd.Timestamp(period.end))


def split_mix(frame: pd.DataFrame) -> str:
    if "split" not in frame.columns:
        return "not_applicable"
    return ",".join(sorted(frame["split"].dropna().astype(str).unique()))


def is_strict_oos(frame: pd.DataFrame) -> bool:
    if "split" not in frame.columns:
        return False
    unique = set(frame["split"].dropna().astype(str).unique())
    return unique == {"test"}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
        "directional_accuracy": float((np.sign(y_true) == np.sign(y_pred)).mean()),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None) -> dict[str, float]:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        out["roc_auc"] = np.nan
    return out


def normalize_regression_predictions(path: Path, source: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    if "actual" not in df.columns or "prediction" not in df.columns:
        raise ValueError(f"{path} does not contain actual/prediction columns.")
    out = df.copy()
    out["prediction_source"] = source
    if "feature_group" not in out.columns:
        out["feature_group"] = "not_applicable"
    if "model" not in out.columns:
        out["model"] = source
    if "run_id" in out.columns:
        out["model_detail"] = out["run_id"].astype(str)
    elif "method" in out.columns:
        out["model_detail"] = out["method"].astype(str)
    else:
        out["model_detail"] = out["model"].astype(str)
    return out


def evaluate_regression_source(source: str, file_name: str, note: str) -> tuple[pd.DataFrame, dict[str, object]]:
    path = config.PROCESSED_DIR / file_name
    coverage: dict[str, object] = {
        "task_type": "regression",
        "prediction_source": source,
        "prediction_file": file_name,
        "file_exists": path.exists(),
        "note": note,
    }
    if not path.exists():
        coverage.update({"rows": 0, "scored_rows": 0, "model_variants": 0, "status": "missing_prediction_file"})
        return pd.DataFrame(), coverage

    pred = normalize_regression_predictions(path, source)
    coverage["rows"] = int(len(pred))
    rows = []
    group_cols = ["prediction_source", "model", "model_detail", "feature_group"]
    for period in SUBPERIODS:
        period_frame = pred[subperiod_mask(pred, period)].copy()
        if period_frame.empty:
            continue
        for keys, group in period_frame.groupby(group_cols, dropna=False):
            clean = group.dropna(subset=["actual", "prediction"])
            if len(clean) < MIN_OBS:
                continue
            record = {col: value for col, value in zip(group_cols, keys)}
            record.update(
                {
                    "regime": period.regime,
                    "regime_label": period.label,
                    "regime_start": period.start,
                    "regime_end": period.end,
                    "regime_note": period.note,
                    "n_obs": int(len(clean)),
                    "source_split_mix": split_mix(clean),
                    "strict_original_oos": is_strict_oos(clean),
                    "mean_actual": float(clean["actual"].mean()),
                    "std_actual": float(clean["actual"].std(ddof=1)) if len(clean) > 1 else np.nan,
                }
            )
            record.update(regression_metrics(clean["actual"].to_numpy(float), clean["prediction"].to_numpy(float)))
            rows.append(record)
    result = pd.DataFrame(rows)
    coverage.update(
        {
            "scored_rows": int(result["n_obs"].sum()) if not result.empty else 0,
            "model_variants": int(result[group_cols].drop_duplicates().shape[0]) if not result.empty else 0,
            "status": "scored" if not result.empty else "no_subperiod_rows",
        }
    )
    return result, coverage


def evaluate_classification_source(source: str, file_name: str, note: str) -> tuple[pd.DataFrame, dict[str, object]]:
    path = config.PROCESSED_DIR / file_name
    coverage: dict[str, object] = {
        "task_type": "classification",
        "prediction_source": source,
        "prediction_file": file_name,
        "file_exists": path.exists(),
        "note": note,
    }
    if not path.exists():
        coverage.update({"rows": 0, "scored_rows": 0, "model_variants": 0, "status": "missing_prediction_file"})
        return pd.DataFrame(), coverage
    df = pd.read_csv(path, parse_dates=["Date"])
    df["prediction_source"] = source
    df["model_detail"] = df["model"].astype(str)
    coverage["rows"] = int(len(df))
    rows = []
    group_cols = ["prediction_source", "model", "model_detail", "feature_group"]
    for period in SUBPERIODS:
        period_frame = df[subperiod_mask(df, period)].copy()
        if period_frame.empty:
            continue
        for keys, group in period_frame.groupby(group_cols, dropna=False):
            clean = group.dropna(subset=["target_up", "prediction"])
            if len(clean) < MIN_OBS:
                continue
            y_prob = clean["prob_up"].to_numpy(float) if "prob_up" in clean.columns else None
            record = {col: value for col, value in zip(group_cols, keys)}
            record.update(
                {
                    "regime": period.regime,
                    "regime_label": period.label,
                    "regime_start": period.start,
                    "regime_end": period.end,
                    "regime_note": period.note,
                    "n_obs": int(len(clean)),
                    "source_split_mix": split_mix(clean),
                    "strict_original_oos": is_strict_oos(clean),
                    "positive_rate": float(clean["target_up"].mean()),
                }
            )
            record.update(classification_metrics(clean["target_up"].to_numpy(int), clean["prediction"].to_numpy(int), y_prob))
            rows.append(record)
    result = pd.DataFrame(rows)
    coverage.update(
        {
            "scored_rows": int(result["n_obs"].sum()) if not result.empty else 0,
            "model_variants": int(result[group_cols].drop_duplicates().shape[0]) if not result.empty else 0,
            "status": "scored" if not result.empty else "no_subperiod_rows",
        }
    )
    return result, coverage


def daily_ranking_metrics(group: pd.DataFrame) -> dict[str, float]:
    daily_rows = []
    for _, day in group.groupby("Date"):
        clean = day.dropna(subset=["actual", "prediction"])
        if len(clean) < 3 or clean["prediction"].nunique() < 2 or clean["actual"].nunique() < 2:
            continue
        rho = spearmanr(clean["prediction"], clean["actual"]).statistic
        ranked = clean.sort_values("prediction")
        bottom = ranked.head(max(1, len(ranked) // 3))["actual"].mean()
        top = ranked.tail(max(1, len(ranked) // 3))["actual"].mean()
        spread = top - bottom
        daily_rows.append({"spearman_ic": rho, "top_minus_bottom_return": spread})
    if not daily_rows:
        return {
            "n_dates": 0,
            "mean_spearman_ic": np.nan,
            "median_spearman_ic": np.nan,
            "mean_top_minus_bottom_return": np.nan,
            "hit_rate_positive_spread": np.nan,
        }
    daily = pd.DataFrame(daily_rows)
    return {
        "n_dates": int(len(daily)),
        "mean_spearman_ic": float(daily["spearman_ic"].mean()),
        "median_spearman_ic": float(daily["spearman_ic"].median()),
        "mean_top_minus_bottom_return": float(daily["top_minus_bottom_return"].mean()),
        "hit_rate_positive_spread": float(daily["top_minus_bottom_return"].gt(0).mean()),
    }


def evaluate_ranking_source(source: str, file_name: str, note: str) -> tuple[pd.DataFrame, dict[str, object]]:
    path = config.PROCESSED_DIR / file_name
    coverage: dict[str, object] = {
        "task_type": "ranking",
        "prediction_source": source,
        "prediction_file": file_name,
        "file_exists": path.exists(),
        "note": note,
    }
    if not path.exists():
        coverage.update({"rows": 0, "scored_rows": 0, "model_variants": 0, "status": "missing_prediction_file"})
        return pd.DataFrame(), coverage
    df = pd.read_csv(path, parse_dates=["Date"])
    df["prediction_source"] = source
    df["model_detail"] = df["model"].astype(str)
    coverage["rows"] = int(len(df))
    rows = []
    group_cols = ["prediction_source", "model", "model_detail", "feature_group"]
    for period in SUBPERIODS:
        period_frame = df[subperiod_mask(df, period)].copy()
        if period_frame.empty:
            continue
        for keys, group in period_frame.groupby(group_cols, dropna=False):
            clean = group.dropna(subset=["actual", "prediction"])
            metrics = daily_ranking_metrics(clean)
            if metrics["n_dates"] < 5:
                continue
            record = {col: value for col, value in zip(group_cols, keys)}
            record.update(
                {
                    "regime": period.regime,
                    "regime_label": period.label,
                    "regime_start": period.start,
                    "regime_end": period.end,
                    "regime_note": period.note,
                    "n_obs": int(len(clean)),
                    "source_split_mix": split_mix(clean),
                    "strict_original_oos": is_strict_oos(clean),
                }
            )
            record.update(metrics)
            rows.append(record)
    result = pd.DataFrame(rows)
    coverage.update(
        {
            "scored_rows": int(result["n_obs"].sum()) if not result.empty else 0,
            "model_variants": int(result[group_cols].drop_duplicates().shape[0]) if not result.empty else 0,
            "status": "scored" if not result.empty else "no_subperiod_rows",
        }
    )
    return result, coverage


def evaluate_event_window_source(source: str, file_name: str, note: str) -> tuple[pd.DataFrame, dict[str, object]]:
    path = config.PROCESSED_DIR / file_name
    coverage: dict[str, object] = {
        "task_type": "event_window_regression",
        "prediction_source": source,
        "prediction_file": file_name,
        "file_exists": path.exists(),
        "note": note,
    }
    if not path.exists():
        coverage.update({"rows": 0, "scored_rows": 0, "model_variants": 0, "status": "missing_prediction_file"})
        return pd.DataFrame(), coverage
    df = pd.read_csv(path)
    events_path = config.EXTERNAL_DIR / "covid_events.csv"
    if not events_path.exists():
        coverage.update({"rows": int(len(df)), "scored_rows": 0, "model_variants": 0, "status": "missing_event_table"})
        return pd.DataFrame(), coverage
    events = pd.read_csv(events_path, parse_dates=["event_date"])[["event_name", "event_date"]]
    df = df.merge(events, on="event_name", how="left").rename(columns={"event_date": "Date"})
    df["prediction_source"] = source
    df["feature_group"] = "event_metadata"
    df["model_detail"] = df["model"].astype(str)
    coverage["rows"] = int(len(df))
    rows = []
    group_cols = ["prediction_source", "model", "model_detail", "feature_group"]
    for period in SUBPERIODS:
        period_frame = df[subperiod_mask(df, period)].copy()
        if period_frame.empty:
            continue
        for keys, group in period_frame.groupby(group_cols, dropna=False):
            clean = group.dropna(subset=["actual", "prediction"])
            if len(clean) < 2:
                continue
            record = {col: value for col, value in zip(group_cols, keys)}
            record.update(
                {
                    "regime": period.regime,
                    "regime_label": period.label,
                    "regime_start": period.start,
                    "regime_end": period.end,
                    "regime_note": period.note,
                    "n_obs": int(len(clean)),
                    "source_split_mix": "leave_one_event_out",
                    "strict_original_oos": True,
                    "mean_actual": float(clean["actual"].mean()),
                    "std_actual": float(clean["actual"].std(ddof=1)) if len(clean) > 1 else np.nan,
                }
            )
            record.update(regression_metrics(clean["actual"].to_numpy(float), clean["prediction"].to_numpy(float)))
            rows.append(record)
    result = pd.DataFrame(rows)
    coverage.update(
        {
            "scored_rows": int(result["n_obs"].sum()) if not result.empty else 0,
            "model_variants": int(result[group_cols].drop_duplicates().shape[0]) if not result.empty else 0,
            "status": "scored" if not result.empty else "no_subperiod_rows",
        }
    )
    return result, coverage


def add_unscored_known_models(coverage: list[dict[str, object]]) -> None:
    results_path = config.TABLES_DIR / "neural_tuning_results.csv"
    predictions_path = config.PROCESSED_DIR / "neural_tuning_predictions.csv"
    if results_path.exists() and not predictions_path.exists():
        results = pd.read_csv(results_path)
        coverage.append(
            {
                "task_type": "regression",
                "prediction_source": "neural_tuning",
                "prediction_file": "neural_tuning_predictions.csv",
                "file_exists": False,
                "rows": 0,
                "scored_rows": 0,
                "model_variants": int(results[["model", "run_id", "feature_group"]].drop_duplicates().shape[0]),
                "status": "not_scored_no_row_level_predictions",
                "note": "neural_tuning_results.csv exists but row-level predictions are required for subperiod scoring.",
            }
        )


def write_html(fig, filename: str) -> None:
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def model_plot_label(row: pd.Series) -> str:
    detail = str(row["model_detail"])
    feature_group = str(row["feature_group"])
    source = str(row["prediction_source"])
    if len(detail) > 44:
        detail = detail[:41] + "..."
    return f"{source} | {detail} | {feature_group}"


def save_plots(regression: pd.DataFrame, classification: pd.DataFrame, ranking: pd.DataFrame) -> None:
    if not regression.empty:
        core_regimes = ["year_2020", "year_2021", "year_2022", "year_2023", "post_acute_2022_2023"]
        focus = regression[regression["regime"].isin(core_regimes)].copy()
        focus["model_label"] = focus.apply(model_plot_label, axis=1)
        best = focus.sort_values("rmse").groupby("regime", as_index=False).head(12)
        fig = px.bar(
            best,
            x="regime_label",
            y="rmse",
            color="model_detail",
            pattern_shape="prediction_source",
            barmode="group",
            title="All Regression Models: Best Subperiod RMSE",
            hover_data=["prediction_source", "model", "feature_group", "mae", "r2", "directional_accuracy", "n_obs", "source_split_mix", "strict_original_oos"],
        )
        fig.update_layout(width=1500, height=760, xaxis_title="Subperiod")
        write_html(fig, "subperiod_all_models_regression_best_rmse.html")

        every_model = focus.sort_values(["regime", "rmse"]).copy()
        every_model["facet_label"] = every_model["regime_label"] + np.where(
            every_model["strict_original_oos"],
            " (strict OOS)",
            " (diagnostic)",
        )
        fig = px.bar(
            every_model,
            x="rmse",
            y="model_label",
            color="prediction_source",
            orientation="h",
            facet_col="facet_label",
            facet_col_wrap=2,
            title="Every Saved Regression Model by Subperiod RMSE",
            hover_data=[
                "model",
                "model_detail",
                "feature_group",
                "mae",
                "r2",
                "directional_accuracy",
                "n_obs",
                "source_split_mix",
                "strict_original_oos",
            ],
        )
        fig.update_yaxes(matches=None, title="")
        fig.update_xaxes(matches=None, title="RMSE")
        fig.update_layout(width=1850, height=2600, showlegend=True)
        write_html(fig, "subperiod_all_models_regression_facet_rmse.html")

        strict_focus = every_model[every_model["strict_original_oos"].eq(True)].copy()
        if not strict_focus.empty:
            fig = px.bar(
                strict_focus,
                x="rmse",
                y="model_label",
                color="prediction_source",
                orientation="h",
                facet_col="regime_label",
                facet_col_wrap=1,
                title="Every Saved Regression Model by Strict Test Subperiod RMSE",
                hover_data=[
                    "model",
                    "model_detail",
                    "feature_group",
                    "mae",
                    "r2",
                    "directional_accuracy",
                    "n_obs",
                    "source_split_mix",
                ],
            )
            fig.update_yaxes(matches=None, title="")
            fig.update_xaxes(matches=None, title="RMSE")
            fig.update_layout(width=1650, height=2100, showlegend=True)
            write_html(fig, "subperiod_all_models_regression_facet_rmse_strict_oos.html")

        top = focus.sort_values("rmse").groupby("regime", as_index=False).head(1)
        fig_static, ax = plt.subplots(figsize=(10, 5))
        ax.bar(top["regime_label"], top["rmse"], color="#5179A8")
        ax.set_title("All Models: Best Regression RMSE by Calendar/Post-Acute Subperiod")
        ax.set_xlabel("Subperiod")
        ax.set_ylabel("RMSE")
        ax.tick_params(axis="x", rotation=25)
        fig_static.tight_layout()
        path = config.FIGURES_DIR / "subperiod_all_models_best_rmse.png"
        fig_static.savefig(path, dpi=200)
        plt.close(fig_static)
        print(f"Wrote {path}")

    if not classification.empty:
        focus = classification[classification["regime"].isin(["year_2020", "year_2021", "year_2022", "year_2023", "post_acute_2022_2023"])].copy()
        best = focus.sort_values("accuracy", ascending=False).groupby("regime", as_index=False).head(8)
        fig = px.bar(
            best,
            x="regime_label",
            y="accuracy",
            color="model",
            barmode="group",
            title="Direction Classifiers: Best Subperiod Accuracy",
            hover_data=["feature_group", "f1", "roc_auc", "positive_rate", "n_obs", "source_split_mix", "strict_original_oos"],
        )
        fig.update_layout(width=1300, height=650, xaxis_title="Subperiod")
        write_html(fig, "subperiod_all_models_direction_accuracy.html")

    if not ranking.empty:
        focus = ranking[ranking["regime"].isin(["year_2020", "year_2021", "year_2022", "year_2023", "post_acute_2022_2023"])].copy()
        best = focus.sort_values("mean_spearman_ic", ascending=False).groupby("regime", as_index=False).head(8)
        fig = px.bar(
            best,
            x="regime_label",
            y="mean_spearman_ic",
            color="model",
            barmode="group",
            title="Ranking Models: Best Subperiod Mean Spearman IC",
            hover_data=["feature_group", "mean_top_minus_bottom_return", "hit_rate_positive_spread", "n_dates", "source_split_mix", "strict_original_oos"],
        )
        fig.update_layout(width=1300, height=650, xaxis_title="Subperiod")
        write_html(fig, "subperiod_all_models_ranking_ic.html")


def save_period_definitions() -> None:
    pd.DataFrame(
        [
            {
                "regime": period.regime,
                "regime_label": period.label,
                "start": period.start,
                "end": period.end,
                "note": period.note,
            }
            for period in SUBPERIODS
        ]
    ).to_csv(config.TABLES_DIR / "subperiod_all_models_definitions.csv", index=False)


def main() -> None:
    ensure_dirs()
    coverage: list[dict[str, object]] = []

    regression_frames = []
    for source, file_name, note in REGRESSION_SOURCES:
        result, item = evaluate_regression_source(source, file_name, note)
        coverage.append(item)
        if not result.empty:
            regression_frames.append(result)

    classification_frames = []
    for source, file_name, note in CLASSIFICATION_SOURCES:
        result, item = evaluate_classification_source(source, file_name, note)
        coverage.append(item)
        if not result.empty:
            classification_frames.append(result)

    ranking_frames = []
    for source, file_name, note in RANKING_SOURCES:
        result, item = evaluate_ranking_source(source, file_name, note)
        coverage.append(item)
        if not result.empty:
            ranking_frames.append(result)

    event_frames = []
    for source, file_name, note in EVENT_WINDOW_SOURCES:
        result, item = evaluate_event_window_source(source, file_name, note)
        coverage.append(item)
        if not result.empty:
            event_frames.append(result)

    add_unscored_known_models(coverage)

    regression = pd.concat(regression_frames, ignore_index=True) if regression_frames else pd.DataFrame()
    classification = pd.concat(classification_frames, ignore_index=True) if classification_frames else pd.DataFrame()
    ranking = pd.concat(ranking_frames, ignore_index=True) if ranking_frames else pd.DataFrame()
    event_window = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    coverage_df = pd.DataFrame(coverage)

    regression_path = config.TABLES_DIR / "subperiod_all_models_regression_results.csv"
    classification_path = config.TABLES_DIR / "subperiod_all_models_classification_results.csv"
    ranking_path = config.TABLES_DIR / "subperiod_all_models_ranking_results.csv"
    event_path = config.TABLES_DIR / "subperiod_all_models_event_window_results.csv"
    coverage_path = config.TABLES_DIR / "subperiod_all_models_coverage.csv"

    regression.to_csv(regression_path, index=False)
    classification.to_csv(classification_path, index=False)
    ranking.to_csv(ranking_path, index=False)
    event_window.to_csv(event_path, index=False)
    coverage_df.to_csv(coverage_path, index=False)
    save_period_definitions()
    save_plots(regression, classification, ranking)

    print("All-model subperiod evaluation complete")
    print(f"Regression results: {regression_path}")
    print(f"Classification results: {classification_path}")
    print(f"Ranking results: {ranking_path}")
    print(f"Event-window results: {event_path}")
    print(f"Coverage: {coverage_path}")
    print()
    print("Coverage summary:")
    print(coverage_df[["task_type", "prediction_source", "status", "rows", "model_variants"]].to_string(index=False))
    if not regression.empty:
        print()
        print("Best regression RMSE by core 2020-2023 subperiod:")
        focus_regimes = ["year_2020", "year_2021", "year_2022", "year_2023", "post_acute_2022_2023"]
        best = (
            regression[regression["regime"].isin(focus_regimes)]
            .sort_values("rmse")
            .groupby("regime", as_index=False)
            .head(5)
            [
                [
                    "regime_label",
                    "prediction_source",
                    "model_detail",
                    "feature_group",
                    "rmse",
                    "mae",
                    "r2",
                    "directional_accuracy",
                    "n_obs",
                    "source_split_mix",
                    "strict_original_oos",
                ]
            ]
        )
        print(best.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
