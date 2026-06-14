from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .evaluation import metric_row
from .models_baseline import FEATURE_GROUPS


HORIZONS = [1, 5, 10, 20]
TARGET_TEMPLATE = "target_next_{horizon}d_return"
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


def load_panel() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "price_market_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    return pd.read_csv(path, parse_dates=["Date"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)


def add_targets(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    group = out.groupby("Ticker", group_keys=False)
    for horizon in HORIZONS:
        target = TARGET_TEMPLATE.format(horizon=horizon)
        out[target] = group["Adjusted Close"].shift(-horizon) / out["Adjusted Close"] - 1
    return out


def required_features() -> list[str]:
    features = set()
    for group_features in FEATURE_GROUPS.values():
        features.update(group_features)
    return sorted(features)


def prepare_horizon_data(panel: pd.DataFrame, horizon: int, features: list[str]) -> pd.DataFrame:
    target = TARGET_TEMPLATE.format(horizon=horizon)
    required = [target, *features]
    data = panel.dropna(subset=required).copy()
    return data.sort_values(["Date", "Ticker"]).reset_index(drop=True)


def split_xy(data: pd.DataFrame, features: list[str], target: str, split: str) -> tuple[pd.DataFrame, pd.Series]:
    one = data[data["split"].eq(split)].copy()
    return one[features], one[target]


def fit_lasso(x_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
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
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def fit_extra_trees(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[ExtraTreesRegressor, dict[str, object]]:
    candidates = [
        {"n_estimators": 400, "max_depth": 4, "min_samples_leaf": 20, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 6, "min_samples_leaf": 30, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 50, "max_features": 0.7},
    ]
    best_model = None
    best_params: dict[str, object] = {}
    best_rmse = float("inf")
    for params in candidates:
        model = ExtraTreesRegressor(**params, random_state=42, n_jobs=-1)
        model.fit(x_train, y_train)
        pred = model.predict(x_val)
        rmse = float(np.sqrt(np.mean((y_val.to_numpy() - pred) ** 2)))
        if rmse < best_rmse:
            best_model = model
            best_rmse = rmse
            best_params = dict(params)
            best_params["validation_rmse_for_selection"] = best_rmse
    if best_model is None:
        raise RuntimeError("ExtraTrees tuning failed.")
    return best_model, best_params


def run_horizon_models(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon in HORIZONS:
        target = TARGET_TEMPLATE.format(horizon=horizon)
        for feature_group, features in FEATURE_GROUPS.items():
            data = prepare_horizon_data(panel, horizon, features)
            x_train, y_train = split_xy(data, features, target, "train")
            x_val, y_val = split_xy(data, features, target, "validation")

            naive_values = {
                "naive_zero": 0.0,
                "naive_train_mean": float(y_train.mean()),
            }
            for model_name, value in naive_values.items():
                for split in ["train", "validation", "test"]:
                    _, y_split = split_xy(data, features, target, split)
                    pred = np.full(len(y_split), value)
                    rows.append(
                        {
                            "horizon": horizon,
                            "target": target,
                            **metric_row(model_name, feature_group, split, y_split.to_numpy(), pred),
                            "n_obs": int(len(y_split)),
                        }
                    )

            lasso = fit_lasso(x_train, y_train)
            for split in ["train", "validation", "test"]:
                x_split, y_split = split_xy(data, features, target, split)
                pred = lasso.predict(x_split)
                rows.append(
                    {
                        "horizon": horizon,
                        "target": target,
                        **metric_row(
                            "lasso",
                            feature_group,
                            split,
                            y_split.to_numpy(),
                            pred,
                            {"alpha": float(lasso.named_steps["lasso"].alpha_)},
                        ),
                        "n_obs": int(len(y_split)),
                    }
                )

            extra, params = fit_extra_trees(x_train, y_train, x_val, y_val)
            for split in ["train", "validation", "test"]:
                x_split, y_split = split_xy(data, features, target, split)
                pred = extra.predict(x_split)
                rows.append(
                    {
                        "horizon": horizon,
                        "target": target,
                        **metric_row(
                            "extra_trees",
                            feature_group,
                            split,
                            y_split.to_numpy(),
                            pred,
                            params,
                        ),
                        "n_obs": int(len(y_split)),
                    }
                )
    return pd.DataFrame(rows)


def write_html(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].copy()
    fig = px.line(
        test,
        x="horizon",
        y="rmse",
        color="model",
        line_dash="feature_group",
        markers=True,
        title="Target Horizon Robustness: Test RMSE",
        hover_data=["mae", "r2", "directional_accuracy", "n_obs"],
    )
    fig.update_layout(width=1200, height=700)
    write_html(fig, "target_horizon_rmse.html")

    best = test.sort_values("rmse").groupby("horizon", as_index=False).head(1)
    fig = px.bar(
        best,
        x="horizon",
        y="rmse",
        color="model",
        text="feature_group",
        title="Best Test RMSE by Return Horizon",
        hover_data=["mae", "r2", "directional_accuracy"],
    )
    fig.update_layout(width=950, height=550)
    write_html(fig, "target_horizon_best_models.html")

    pivot = test.pivot_table(index="horizon", columns="model", values="rmse", aggfunc="min")
    fig_static, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(marker="o", ax=ax)
    ax.set_title("Target Horizon Robustness: Best Test RMSE by Model")
    ax.set_xlabel("Prediction horizon, trading days")
    ax.set_ylabel("RMSE")
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "target_horizon_rmse.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def main() -> None:
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    panel = add_targets(load_panel())
    results = run_horizon_models(panel)
    results_path = config.TABLES_DIR / "target_horizon_results.csv"
    results.to_csv(results_path, index=False)
    save_plots(results)

    print("Target-horizon robustness complete")
    print(f"Results: {results_path}")
    print()
    print("Best test RMSE by horizon:")
    best = (
        results[results["split"].eq("test")]
        .sort_values("rmse")
        .groupby("horizon", as_index=False)
        .head(5)
        [["horizon", "model", "feature_group", "rmse", "mae", "r2", "directional_accuracy", "n_obs"]]
    )
    print(best.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
