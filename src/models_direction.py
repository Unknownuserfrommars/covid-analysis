from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .advanced_utils import classification_metrics, ensure_output_dirs
from .models_baseline import FEATURE_GROUPS, TARGET


INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


def load_data() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    df = pd.read_csv(path, parse_dates=["Date"])
    df["target_up"] = (df[TARGET] > 0).astype(int)
    return df.sort_values(["Date", "Ticker"]).reset_index(drop=True)


def split_xy(data: pd.DataFrame, features: list[str], split: str) -> tuple[pd.DataFrame, pd.Series]:
    one = data[data["split"].eq(split)].copy()
    return one[features], one["target_up"]


def prediction_frame(
    data: pd.DataFrame,
    split: str,
    model: str,
    feature_group: str,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> pd.DataFrame:
    base = data[data["split"].eq(split)][["Date", "Ticker", TARGET, "target_up"]].copy()
    base["prediction"] = y_pred
    base["prob_up"] = y_prob
    base["model"] = model
    base["feature_group"] = feature_group
    base["split"] = split
    return base


def run_direction_models(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    results = []
    predictions = []
    for group_name, features in FEATURE_GROUPS.items():
        x_train, y_train = split_xy(data, features, "train")
        models = {
            "naive_majority": None,
            "logistic": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            C=0.3,
                            max_iter=2000,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "random_forest_classifier": RandomForestClassifier(
                n_estimators=400,
                max_depth=5,
                min_samples_leaf=20,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        }
        majority_class = int(y_train.mean() >= 0.5)
        majority_prob = float(y_train.mean())

        for model_name, model in models.items():
            if model is not None:
                model.fit(x_train, y_train)
            for split in ["train", "validation", "test"]:
                x_split, y_split = split_xy(data, features, split)
                if model is None:
                    y_prob = np.full(len(y_split), majority_prob)
                    y_pred = np.full(len(y_split), majority_class)
                else:
                    y_prob = model.predict_proba(x_split)[:, 1]
                    y_pred = (y_prob >= 0.5).astype(int)
                row = {
                    "model": model_name,
                    "feature_group": group_name,
                    "split": split,
                    **classification_metrics(y_split.to_numpy(), y_pred, y_prob),
                    "positive_rate": float(y_split.mean()),
                    "n_obs": int(len(y_split)),
                }
                results.append(row)
                predictions.append(prediction_frame(data, split, model_name, group_name, y_pred, y_prob))

    return pd.DataFrame(results), pd.concat(predictions, ignore_index=True)


def write_html(fig, filename: str) -> None:
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].copy()
    fig = px.bar(
        test,
        x="feature_group",
        y="accuracy",
        color="model",
        barmode="group",
        title="Direction Classification Test Accuracy",
        hover_data=["f1", "roc_auc", "positive_rate"],
    )
    fig.update_layout(width=1150, height=650)
    write_html(fig, "direction_classification_accuracy.html")

    fig = px.bar(
        test,
        x="feature_group",
        y="roc_auc",
        color="model",
        barmode="group",
        title="Direction Classification Test ROC-AUC",
        hover_data=["accuracy", "f1", "positive_rate"],
    )
    fig.update_layout(width=1150, height=650)
    write_html(fig, "direction_classification_auc.html")

    pivot = test.pivot_table(index="feature_group", columns="model", values="accuracy", aggfunc="max")
    fig_static, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Direction Classification Test Accuracy")
    ax.set_ylabel("Accuracy")
    ax.tick_params(axis="x", rotation=25)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "direction_classification_accuracy.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def main() -> None:
    ensure_output_dirs()
    data = load_data()
    results, predictions = run_direction_models(data)

    results_path = config.TABLES_DIR / "direction_classification_results.csv"
    predictions_path = config.PROCESSED_DIR / "direction_classification_predictions.csv"
    results.to_csv(results_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    save_plots(results)

    print("Direction classification complete")
    print(f"Results: {results_path}")
    print(f"Predictions: {predictions_path}")
    print()
    print("Test metrics:")
    print(
        results[results["split"].eq("test")]
        .sort_values(["accuracy", "roc_auc"], ascending=False)
        [["model", "feature_group", "accuracy", "f1", "roc_auc", "positive_rate", "n_obs"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
