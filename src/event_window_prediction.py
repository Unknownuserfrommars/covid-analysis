from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .advanced_utils import ensure_output_dirs


INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"
TARGET = "car"


def load_car() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "event_study_car.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.event_study` first.")
    return pd.read_csv(path, parse_dates=["event_date", "actual_event_trading_date"])


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "directional_accuracy": float((np.sign(y_true) == np.sign(y_pred)).mean()),
    }


def feature_pipeline(model) -> Pipeline:
    categorical = ["event_type", "event_direction", "vaccine_group", "window", "Company_Group"]
    numeric = ["event_importance", "vaccine_exposure", "treatment_exposure", "window_start", "window_end"]
    preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numeric),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def run_event_window_prediction(car: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [
        "event_type",
        "event_direction",
        "vaccine_group",
        "window",
        "Company_Group",
        "event_importance",
        "vaccine_exposure",
        "treatment_exposure",
        "window_start",
        "window_end",
    ]
    data = car.dropna(subset=[TARGET]).copy()
    groups = data["event_name"].astype(str)
    logo = LeaveOneGroupOut()

    models = {
        "event_mean": None,
        "ridge_event_metadata": feature_pipeline(Ridge(alpha=10.0)),
        "rf_event_metadata": feature_pipeline(
            RandomForestRegressor(
                n_estimators=300,
                max_depth=4,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            )
        ),
    }

    prediction_rows = []
    for model_name, model in models.items():
        for fold, (train_idx, test_idx) in enumerate(logo.split(data[features], data[TARGET], groups), start=1):
            train = data.iloc[train_idx]
            test = data.iloc[test_idx]
            if model is None:
                pred = np.full(len(test), train[TARGET].mean())
            else:
                model.fit(train[features], train[TARGET])
                pred = model.predict(test[features])
            fold_pred = test[
                [
                    "event_name",
                    "event_type",
                    "event_direction",
                    "ticker",
                    "window",
                    "vaccine_group",
                    TARGET,
                ]
            ].copy()
            fold_pred = fold_pred.rename(columns={TARGET: "actual"})
            fold_pred["prediction"] = pred
            fold_pred["model"] = model_name
            fold_pred["fold"] = fold
            prediction_rows.append(fold_pred)

    predictions = pd.concat(prediction_rows, ignore_index=True)
    results = []
    for model_name, group in predictions.groupby("model"):
        results.append({"model": model_name, "validation": "leave_one_event_out", **metrics(group["actual"], group["prediction"]), "n_obs": len(group)})
    return pd.DataFrame(results).sort_values("rmse"), predictions


def write_html(fig, filename: str) -> None:
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame, predictions: pd.DataFrame) -> None:
    fig = px.bar(
        results,
        x="model",
        y="rmse",
        color="model",
        title="Event-Window CAR Prediction: Leave-One-Event-Out RMSE",
        hover_data=["mae", "r2", "directional_accuracy"],
    )
    fig.update_layout(width=900, height=550, showlegend=False)
    write_html(fig, "event_window_prediction_rmse.html")

    best_model = results.sort_values("rmse").iloc[0]["model"]
    plot_data = predictions[predictions["model"].eq(best_model)].copy()
    fig = px.scatter(
        plot_data,
        x="actual",
        y="prediction",
        color="event_type",
        symbol="window",
        hover_data=["event_name", "ticker", "vaccine_group"],
        title=f"Event-Window CAR Actual vs Predicted, {best_model}",
    )
    min_val = float(min(plot_data["actual"].min(), plot_data["prediction"].min()))
    max_val = float(max(plot_data["actual"].max(), plot_data["prediction"].max()))
    fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val, line={"color": "black"})
    fig.update_layout(width=850, height=750)
    write_html(fig, "event_window_prediction_actual_vs_predicted.html")

    fig_static, ax = plt.subplots(figsize=(7, 5))
    ax.bar(results["model"], results["rmse"])
    ax.set_title("Event-Window CAR Prediction RMSE")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=20)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "event_window_prediction_rmse.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def main() -> None:
    ensure_output_dirs()
    car = load_car()
    results, predictions = run_event_window_prediction(car)
    results_path = config.TABLES_DIR / "event_window_prediction_results.csv"
    predictions_path = config.PROCESSED_DIR / "event_window_prediction_predictions.csv"
    results.to_csv(results_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    save_plots(results, predictions)
    print("Event-window prediction complete")
    print(f"Results: {results_path}")
    print(f"Predictions: {predictions_path}")
    print(results.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
