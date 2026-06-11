from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    directional_accuracy = float((np.sign(y_true) == np.sign(y_pred)).mean())
    return {
        "mse": float(mse),
        "rmse": rmse,
        "mae": float(mae),
        "r2": float(r2),
        "directional_accuracy": directional_accuracy,
    }


def metric_row(
    model_name: str,
    feature_group: str,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "model": model_name,
        "feature_group": feature_group,
        "split": split,
    }
    row.update(regression_metrics(y_true, y_pred))
    if extra:
        row.update(extra)
    return row


def summarize_best_models(results: pd.DataFrame, split: str = "validation") -> pd.DataFrame:
    subset = results[results["split"].eq(split)].copy()
    if subset.empty:
        return subset
    return subset.sort_values(["rmse", "mae"]).groupby("feature_group", as_index=False).head(1)

