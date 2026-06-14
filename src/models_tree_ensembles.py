from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

from . import config
from .evaluation import metric_row
from .models_baseline import FEATURE_GROUPS, TARGET


MODEL_FAMILIES = {
    "decision_tree": [
        {"max_depth": 3, "min_samples_leaf": 20},
        {"max_depth": 5, "min_samples_leaf": 20},
        {"max_depth": 7, "min_samples_leaf": 50},
    ],
    "extra_trees": [
        {"n_estimators": 400, "max_depth": 4, "min_samples_leaf": 20, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 6, "min_samples_leaf": 30, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 50, "max_features": 0.7},
    ],
    "gradient_boosting": [
        {"n_estimators": 150, "learning_rate": 0.03, "max_depth": 2, "min_samples_leaf": 20, "subsample": 0.8},
        {"n_estimators": 250, "learning_rate": 0.02, "max_depth": 2, "min_samples_leaf": 30, "subsample": 0.8},
        {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 3, "min_samples_leaf": 40, "subsample": 0.7},
    ],
    "hist_gradient_boosting": [
        {"max_iter": 150, "learning_rate": 0.03, "max_leaf_nodes": 15, "l2_regularization": 0.1},
        {"max_iter": 250, "learning_rate": 0.02, "max_leaf_nodes": 15, "l2_regularization": 1.0},
        {"max_iter": 200, "learning_rate": 0.03, "max_leaf_nodes": 31, "l2_regularization": 1.0},
    ],
}

INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


def load_data() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    return pd.read_csv(path, parse_dates=["Date"]).sort_values(["Date", "Ticker"]).reset_index(drop=True)


def build_model(model_name: str, params: dict[str, object]):
    if model_name == "decision_tree":
        return DecisionTreeRegressor(**params, random_state=42)
    if model_name == "extra_trees":
        return ExtraTreesRegressor(**params, random_state=42, n_jobs=-1)
    if model_name == "gradient_boosting":
        return GradientBoostingRegressor(**params, random_state=42)
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**params, random_state=42)
    raise ValueError(f"Unknown model: {model_name}")


def split_xy(data: pd.DataFrame, features: list[str], split: str) -> tuple[pd.DataFrame, pd.Series]:
    one = data[data["split"].eq(split)].copy()
    return one[features], one[TARGET]


def tune_model(
    model_name: str,
    feature_group: str,
    features: list[str],
    data: pd.DataFrame,
) -> tuple[object, dict[str, object]]:
    x_train, y_train = split_xy(data, features, "train")
    x_val, y_val = split_xy(data, features, "validation")
    best_model = None
    best_params: dict[str, object] = {}
    best_rmse = float("inf")
    for params in MODEL_FAMILIES[model_name]:
        model = build_model(model_name, params)
        model.fit(x_train, y_train)
        pred = model.predict(x_val)
        rmse = float(np.sqrt(np.mean((y_val.to_numpy() - pred) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = dict(params)
            best_params["validation_rmse_for_selection"] = best_rmse
    if best_model is None:
        raise RuntimeError(f"Tuning failed for {model_name} / {feature_group}")
    return best_model, best_params


def prediction_frame(
    data: pd.DataFrame,
    split: str,
    model_name: str,
    feature_group: str,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    base = data[data["split"].eq(split)][["Date", "Ticker", TARGET]].copy()
    base = base.rename(columns={TARGET: "actual"})
    base["prediction"] = y_pred
    base["model"] = model_name
    base["feature_group"] = feature_group
    base["split"] = split
    return base


def run_tree_ensembles(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    result_rows = []
    prediction_rows = []
    importance_rows = []

    for feature_group, features in FEATURE_GROUPS.items():
        for model_name in MODEL_FAMILIES:
            print(f"Tuning {model_name} / {feature_group}")
            model, params = tune_model(model_name, feature_group, features, data)
            for split in ["train", "validation", "test"]:
                x_split, y_split = split_xy(data, features, split)
                pred = model.predict(x_split)
                result_rows.append(
                    metric_row(
                        model_name,
                        feature_group,
                        split,
                        y_split.to_numpy(),
                        pred,
                        params,
                    )
                )
                prediction_rows.append(prediction_frame(data, split, model_name, feature_group, pred))

            importances = getattr(model, "feature_importances_", None)
            if importances is not None:
                for feature, importance in zip(features, importances):
                    importance_rows.append(
                        {
                            "model": model_name,
                            "feature_group": feature_group,
                            "feature": feature,
                            "importance": float(importance),
                            **params,
                        }
                    )

    return (
        pd.DataFrame(result_rows),
        pd.concat(prediction_rows, ignore_index=True),
        pd.DataFrame(importance_rows),
    )


def write_html(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame, importances: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].copy()
    rows = [test[["model", "feature_group", "rmse"]]]
    baseline_path = config.TABLES_DIR / "baseline_model_results.csv"
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        baseline = baseline[
            baseline["split"].eq("test") & baseline["model"].isin(["naive_zero", "random_forest", "lasso"])
        ][["model", "feature_group", "rmse"]]
        rows.insert(0, baseline)
    plot_data = pd.concat(rows, ignore_index=True)

    fig = px.bar(
        plot_data,
        x="feature_group",
        y="rmse",
        color="model",
        barmode="group",
        title="Tree Ensemble Test RMSE",
        hover_data=["model"],
    )
    fig.update_layout(width=1200, height=650, xaxis_title="Feature group")
    write_html(fig, "tree_ensemble_rmse.html")

    pivot = plot_data.pivot_table(index="feature_group", columns="model", values="rmse", aggfunc="min")
    fig_static, ax = plt.subplots(figsize=(11, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Tree Ensemble Test RMSE")
    ax.set_xlabel("Feature group")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=25)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "tree_ensemble_rmse.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")

    if not importances.empty:
        top = (
            importances[importances["feature_group"].eq("D_all_features")]
            .sort_values("importance", ascending=False)
            .groupby("model")
            .head(15)
            .sort_values(["model", "importance"])
        )
        fig = px.bar(
            top,
            x="importance",
            y="feature",
            color="model",
            facet_col="model",
            facet_col_wrap=2,
            orientation="h",
            title="Tree Ensemble Feature Importances, Group D",
        )
        fig.update_yaxes(matches=None)
        fig.update_layout(width=1200, height=850)
        write_html(fig, "tree_ensemble_importances_group_d.html")


def main() -> None:
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    results, predictions, importances = run_tree_ensembles(data)

    results_path = config.TABLES_DIR / "tree_ensemble_results.csv"
    predictions_path = config.PROCESSED_DIR / "tree_ensemble_predictions.csv"
    importances_path = config.TABLES_DIR / "tree_ensemble_feature_importances.csv"
    results.to_csv(results_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    importances.to_csv(importances_path, index=False)
    save_plots(results, importances)

    print("Tree ensemble experiments complete")
    print(f"Results: {results_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Feature importances: {importances_path}")
    print()
    print("Test metrics:")
    print(
        results[results["split"].eq("test")]
        .sort_values("rmse")
        [["model", "feature_group", "rmse", "mae", "r2", "directional_accuracy"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
