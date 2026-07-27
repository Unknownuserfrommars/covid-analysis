from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

from .evaluation import metric_row
from .feature_engineering import EVENT_FEATURES, MARKET_FEATURES, PRICE_FEATURES


COVID_FEATURES = [
    "new_cases_smoothed",
    "new_deaths_smoothed",
    "case_growth_7d",
    "death_growth_7d",
    "log_new_cases",
    "log_new_deaths",
    "vaccination_rate",
    "vaccination_growth_7d",
    "daily_vaccinations",
    "people_vaccinated_per_hundred",
    "people_fully_vaccinated_per_hundred",
]

EXPOSURE_FEATURES = [
    "vaccine_exposure",
    "treatment_exposure",
    "diversification_level_encoded",
    "market_region_encoded",
]

FEATURE_GROUPS = {
    "A_price_only": PRICE_FEATURES,
    "B_price_market": PRICE_FEATURES + MARKET_FEATURES,
    "C_price_market_covid": PRICE_FEATURES + MARKET_FEATURES + COVID_FEATURES,
    "D_all_features": PRICE_FEATURES + MARKET_FEATURES + COVID_FEATURES + EVENT_FEATURES + EXPOSURE_FEATURES,
}

TARGET = "target_next_5d_return"


@dataclass
class BaselineArtifacts:
    results: pd.DataFrame
    predictions: pd.DataFrame
    lasso_coefficients: pd.DataFrame
    rf_importances: pd.DataFrame


def _split_xy(data: pd.DataFrame, features: list[str]) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    out = {}
    for split in ["train", "validation", "test"]:
        one = data[data["split"].eq(split)].copy().sort_values(["Date", "Ticker"])
        out[split] = (one[features], one[TARGET])
    return out


def _prediction_frame(
    data: pd.DataFrame,
    split: str,
    model_name: str,
    feature_group: str,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    # Must use the same row order as `_split_xy`, which sorts by (Date, Ticker).
    # `data` arrives sorted by (Ticker, Date), so without this sort `y_pred` is
    # assigned positionally to the wrong rows and the saved predictions file
    # pairs each actual with another row's forecast.
    base = (
        data[data["split"].eq(split)][["Date", "Ticker", TARGET]]
        .sort_values(["Date", "Ticker"])
        .reset_index(drop=True)
    )
    base = base.rename(columns={TARGET: "actual"})
    base["prediction"] = y_pred
    base["model"] = model_name
    base["feature_group"] = feature_group
    base["split"] = split
    return base


def _fit_lasso(x_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lasso",
                LassoCV(
                    alphas=np.logspace(-5, -1, 60),
                    cv=TimeSeriesSplit(n_splits=5),
                    max_iter=20000,
                    random_state=42,
                    n_jobs=None,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def _fit_random_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> tuple[RandomForestRegressor, dict[str, object]]:
    candidates = [
        {"n_estimators": 300, "max_depth": 4, "min_samples_leaf": 10},
        {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 10},
        {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 20},
        {"n_estimators": 500, "max_depth": 6, "min_samples_leaf": 20},
    ]
    best_model = None
    best_params: dict[str, object] = {}
    best_rmse = float("inf")
    for params in candidates:
        model = RandomForestRegressor(
            **params,
            random_state=42,
            n_jobs=-1,
            max_features="sqrt",
        )
        model.fit(x_train, y_train)
        pred = model.predict(x_validation)
        rmse = float(np.sqrt(np.mean((y_validation.to_numpy() - pred) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = dict(params)
            best_params["validation_rmse_for_selection"] = best_rmse
    if best_model is None:
        raise RuntimeError("Random Forest tuning failed.")
    return best_model, best_params


def run_baselines(data: pd.DataFrame) -> BaselineArtifacts:
    results = []
    predictions = []
    lasso_coefficients = []
    rf_importances = []

    for group_name, features in FEATURE_GROUPS.items():
        missing = [feature for feature in features if feature not in data.columns]
        if missing:
            raise KeyError(f"Missing features for {group_name}: {missing}")

        split_xy = _split_xy(data, features)
        x_train, y_train = split_xy["train"]
        x_validation, y_validation = split_xy["validation"]
        x_test, y_test = split_xy["test"]

        naive_values = {
            "naive_zero": 0.0,
            "naive_train_mean": float(y_train.mean()),
        }
        for model_name, value in naive_values.items():
            for split, (_, y_split) in split_xy.items():
                y_pred = np.full(len(y_split), value)
                results.append(metric_row(model_name, group_name, split, y_split.to_numpy(), y_pred))
                predictions.append(_prediction_frame(data, split, model_name, group_name, y_pred))

        lasso = _fit_lasso(x_train, y_train)
        lasso_extra = {"alpha": float(lasso.named_steps["lasso"].alpha_)}
        for split, (x_split, y_split) in split_xy.items():
            y_pred = lasso.predict(x_split)
            results.append(metric_row("lasso", group_name, split, y_split.to_numpy(), y_pred, lasso_extra))
            predictions.append(_prediction_frame(data, split, "lasso", group_name, y_pred))
        for feature, coefficient in zip(features, lasso.named_steps["lasso"].coef_):
            lasso_coefficients.append(
                {
                    "feature_group": group_name,
                    "feature": feature,
                    "coefficient": float(coefficient),
                    "abs_coefficient": float(abs(coefficient)),
                    "alpha": lasso_extra["alpha"],
                }
            )

        rf, rf_params = _fit_random_forest(x_train, y_train, x_validation, y_validation)
        for split, (x_split, y_split) in split_xy.items():
            y_pred = rf.predict(x_split)
            results.append(metric_row("random_forest", group_name, split, y_split.to_numpy(), y_pred, rf_params))
            predictions.append(_prediction_frame(data, split, "random_forest", group_name, y_pred))
        for feature, importance in zip(features, rf.feature_importances_):
            rf_importances.append(
                {
                    "feature_group": group_name,
                    "feature": feature,
                    "importance": float(importance),
                    **rf_params,
                }
            )

    return BaselineArtifacts(
        results=pd.DataFrame(results),
        predictions=pd.concat(predictions, ignore_index=True),
        lasso_coefficients=pd.DataFrame(lasso_coefficients),
        rf_importances=pd.DataFrame(rf_importances),
    )
