from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .evaluation import summarize_best_models
from .models_baseline import FEATURE_GROUPS, run_baselines


def _save_performance_plot(results: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].copy()
    pivot = test.pivot_table(index="feature_group", columns="model", values="rmse", aggfunc="min")
    pivot = pivot.reindex(FEATURE_GROUPS.keys())
    ax = pivot.plot(kind="bar", figsize=(10, 5))
    ax.set_title("Test RMSE by Model and Feature Group")
    ax.set_xlabel("Feature group")
    ax.set_ylabel("RMSE")
    ax.legend(title="Model")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "model_performance_rmse.png", dpi=200)
    plt.close()


def _save_top_feature_plot(table: pd.DataFrame, value_col: str, output_name: str, title: str) -> None:
    group_d = table[table["feature_group"].eq("D_all_features")].copy()
    if value_col == "coefficient":
        group_d["plot_value"] = group_d["abs_coefficient"]
    else:
        group_d["plot_value"] = group_d[value_col]
    top = group_d.sort_values("plot_value", ascending=False).head(20).sort_values("plot_value")
    if top.empty:
        return
    ax = top.plot.barh(x="feature", y="plot_value", figsize=(8, 6), legend=False)
    ax.set_title(title)
    ax.set_xlabel("Absolute coefficient" if value_col == "coefficient" else "Importance")
    ax.set_ylabel("")
    if float(top["plot_value"].max()) == 0.0:
        ax.text(
            0.5,
            0.5,
            "All selected coefficients are zero",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / output_name, dpi=200)
    plt.close()


def _save_actual_vs_predicted(predictions: pd.DataFrame, results: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].sort_values(["rmse", "mae"]).head(1)
    if test.empty:
        return
    best = test.iloc[0]
    pred = predictions[
        predictions["split"].eq("test")
        & predictions["model"].eq(best["model"])
        & predictions["feature_group"].eq(best["feature_group"])
    ].copy()
    if pred.empty:
        return
    sample = pred.sample(n=min(2500, len(pred)), random_state=42)
    ax = sample.plot.scatter(x="actual", y="prediction", alpha=0.35, figsize=(6, 6))
    min_val = min(sample["actual"].min(), sample["prediction"].min())
    max_val = max(sample["actual"].max(), sample["prediction"].max())
    ax.plot([min_val, max_val], [min_val, max_val], color="black", linewidth=1)
    ax.set_title(f"Actual vs Predicted: {best['model']} / {best['feature_group']}")
    ax.set_xlabel("Actual next 5-day return")
    ax.set_ylabel("Predicted next 5-day return")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "actual_vs_predicted_best_baseline.png", dpi=200)
    plt.close()


def main() -> None:
    config.ensure_directories()
    modeling_path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not modeling_path.exists():
        raise FileNotFoundError(
            f"Missing {modeling_path}. Run `python -m src.build_dataset` first."
        )

    data = pd.read_csv(modeling_path)
    artifacts = run_baselines(data)

    results_path = config.TABLES_DIR / "baseline_model_results.csv"
    predictions_path = config.PROCESSED_DIR / "baseline_predictions.csv"
    lasso_path = config.TABLES_DIR / "lasso_coefficients.csv"
    rf_path = config.TABLES_DIR / "random_forest_feature_importances.csv"
    best_path = config.TABLES_DIR / "best_validation_models.csv"

    artifacts.results.to_csv(results_path, index=False)
    artifacts.predictions.to_csv(predictions_path, index=False)
    artifacts.lasso_coefficients.sort_values(
        ["feature_group", "abs_coefficient"], ascending=[True, False]
    ).to_csv(lasso_path, index=False)
    artifacts.rf_importances.sort_values(
        ["feature_group", "importance"], ascending=[True, False]
    ).to_csv(rf_path, index=False)
    summarize_best_models(artifacts.results, split="validation").to_csv(best_path, index=False)

    _save_performance_plot(artifacts.results)
    _save_top_feature_plot(
        artifacts.lasso_coefficients,
        "coefficient",
        "lasso_top_coefficients_group_d.png",
        "Top Lasso Coefficients: Feature Group D",
    )
    _save_top_feature_plot(
        artifacts.rf_importances,
        "importance",
        "random_forest_top_importances_group_d.png",
        "Top Random Forest Importances: Feature Group D",
    )
    _save_actual_vs_predicted(artifacts.predictions, artifacts.results)

    print("Baseline experiments complete")
    print(f"Results: {results_path}")
    print(f"Lasso coefficients: {lasso_path}")
    print(f"Random Forest importances: {rf_path}")
    print()
    test = artifacts.results[artifacts.results["split"].eq("test")]
    print("Test RMSE by feature group/model:")
    print(
        test.pivot_table(index="feature_group", columns="model", values="rmse", aggfunc="min")
        .reindex(FEATURE_GROUPS.keys())
        .round(6)
        .to_string()
    )


if __name__ == "__main__":
    main()
