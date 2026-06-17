from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .evaluation import metric_row


RAW_COLUMNS = ["Date", "Ticker", "Open", "High", "Low", "Close", "Adjusted Close", "Volume"]
RAW_FEATURES = ["Open", "High", "Low", "Close", "Adjusted Close", "Volume"]
TARGET = "target_next_5d_return"
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Debug one-stock prediction using only raw OHLCV price columns."
    )
    parser.add_argument("--ticker", default="PFE", help="Single stock ticker to evaluate. Default: PFE.")
    parser.add_argument("--horizon", type=int, default=5, help="Future return horizon in trading days. Default: 5.")
    return parser.parse_args()


def load_raw_stock(ticker: str, horizon: int) -> pd.DataFrame:
    if not config.RAW_PRICE_PATH.exists():
        raise FileNotFoundError(f"Missing {config.RAW_PRICE_PATH}. Run the price downloader first.")
    raw = pd.read_csv(config.RAW_PRICE_PATH, parse_dates=["Date"])
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise KeyError(f"Missing raw price columns: {missing}")
    data = raw[RAW_COLUMNS].copy()
    data = data[data["Ticker"].eq(ticker.upper())].sort_values("Date").reset_index(drop=True)
    if data.empty:
        available = ", ".join(sorted(raw["Ticker"].dropna().unique()))
        raise ValueError(f"No rows for ticker {ticker!r}. Available tickers: {available}")

    for column in RAW_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[TARGET] = data["Adjusted Close"].shift(-horizon) / data["Adjusted Close"] - 1
    data["split"] = np.select(
        [
            data["Date"].le(pd.Timestamp(config.TRAIN_END)),
            data["Date"].le(pd.Timestamp(config.VALIDATION_END)),
        ],
        ["train", "validation"],
        default="test",
    )
    return data.dropna(subset=[*RAW_FEATURES, TARGET]).reset_index(drop=True)


def split_xy(data: pd.DataFrame, split: str) -> tuple[pd.DataFrame, pd.Series]:
    one = data[data["split"].eq(split)].copy().sort_values("Date")
    return one[RAW_FEATURES], one[TARGET]


def prediction_frame(data: pd.DataFrame, split: str, model: str, y_pred: np.ndarray) -> pd.DataFrame:
    out = data[data["split"].eq(split)][["Date", "Ticker", *RAW_FEATURES, TARGET]].copy()
    out = out.rename(columns={TARGET: "actual"})
    out["prediction"] = y_pred
    out["model"] = model
    out["feature_group"] = "raw_ohlcv_single_stock"
    out["split"] = split
    return out


def fit_lasso(x_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    n_splits = min(5, max(2, len(x_train) // 120))
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lasso",
                LassoCV(
                    alphas=np.logspace(-6, -1, 80),
                    cv=TimeSeriesSplit(n_splits=n_splits),
                    max_iter=50000,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def tune_tree(
    model_name: str,
    candidates: list[dict[str, object]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
):
    best_model = None
    best_params: dict[str, object] = {}
    best_rmse = float("inf")
    for params in candidates:
        if model_name == "random_forest":
            model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        elif model_name == "extra_trees":
            model = ExtraTreesRegressor(**params, random_state=42, n_jobs=-1)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        model.fit(x_train, y_train)
        pred = model.predict(x_validation)
        rmse = float(np.sqrt(np.mean((y_validation.to_numpy() - pred) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = dict(params)
            best_params["validation_rmse_for_selection"] = best_rmse
    if best_model is None:
        raise RuntimeError(f"{model_name} tuning failed.")
    return best_model, best_params


def run_models(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x_train, y_train = split_xy(data, "train")
    x_validation, y_validation = split_xy(data, "validation")
    x_test, y_test = split_xy(data, "test")
    split_data = {
        "train": (x_train, y_train),
        "validation": (x_validation, y_validation),
        "test": (x_test, y_test),
    }

    result_rows = []
    prediction_rows = []
    feature_rows = []
    feature_group = "raw_ohlcv_single_stock"

    naive_values = {
        "naive_zero": 0.0,
        "naive_train_mean": float(y_train.mean()),
    }
    for model_name, value in naive_values.items():
        for split, (_, y_split) in split_data.items():
            pred = np.full(len(y_split), value)
            result_rows.append(metric_row(model_name, feature_group, split, y_split.to_numpy(), pred))
            prediction_rows.append(prediction_frame(data, split, model_name, pred))

    lasso = fit_lasso(x_train, y_train)
    lasso_alpha = float(lasso.named_steps["lasso"].alpha_)
    for split, (x_split, y_split) in split_data.items():
        pred = lasso.predict(x_split)
        result_rows.append(
            metric_row("lasso", feature_group, split, y_split.to_numpy(), pred, {"alpha": lasso_alpha})
        )
        prediction_rows.append(prediction_frame(data, split, "lasso", pred))
    for feature, coef in zip(RAW_FEATURES, lasso.named_steps["lasso"].coef_):
        feature_rows.append(
            {
                "model": "lasso",
                "feature": feature,
                "value": float(coef),
                "abs_value": float(abs(coef)),
                "alpha": lasso_alpha,
            }
        )

    tree_specs = {
        "random_forest": [
            {"n_estimators": 300, "max_depth": 2, "min_samples_leaf": 10, "max_features": "sqrt"},
            {"n_estimators": 300, "max_depth": 3, "min_samples_leaf": 20, "max_features": "sqrt"},
            {"n_estimators": 500, "max_depth": 4, "min_samples_leaf": 30, "max_features": 0.75},
        ],
        "extra_trees": [
            {"n_estimators": 300, "max_depth": 2, "min_samples_leaf": 10, "max_features": "sqrt"},
            {"n_estimators": 300, "max_depth": 3, "min_samples_leaf": 20, "max_features": "sqrt"},
            {"n_estimators": 500, "max_depth": 4, "min_samples_leaf": 30, "max_features": 0.75},
        ],
    }
    for model_name, candidates in tree_specs.items():
        model, params = tune_tree(model_name, candidates, x_train, y_train, x_validation, y_validation)
        for split, (x_split, y_split) in split_data.items():
            pred = model.predict(x_split)
            result_rows.append(metric_row(model_name, feature_group, split, y_split.to_numpy(), pred, params))
            prediction_rows.append(prediction_frame(data, split, model_name, pred))
        for feature, importance in zip(RAW_FEATURES, model.feature_importances_):
            feature_rows.append(
                {
                    "model": model_name,
                    "feature": feature,
                    "value": float(importance),
                    "abs_value": float(importance),
                    **params,
                }
            )

    return (
        pd.DataFrame(result_rows),
        pd.concat(prediction_rows, ignore_index=True),
        pd.DataFrame(feature_rows),
    )


def write_html(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame, predictions: pd.DataFrame, ticker: str) -> None:
    test = results[results["split"].eq("test")].copy()
    fig = px.bar(
        test.sort_values("rmse"),
        x="model",
        y="rmse",
        color="model",
        title=f"{ticker}: Raw OHLCV Only, Test RMSE",
        hover_data=["mae", "r2", "directional_accuracy"],
    )
    fig.update_layout(width=950, height=550, showlegend=False)
    write_html(fig, f"debug_single_stock_raw_price_rmse_{ticker}.html")

    fig_static, ax = plt.subplots(figsize=(8, 4.5))
    plot_data = test.sort_values("rmse")
    ax.bar(plot_data["model"], plot_data["rmse"], color="#5179A8")
    ax.set_title(f"{ticker}: Raw OHLCV Only, Test RMSE")
    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=25)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / f"debug_single_stock_raw_price_rmse_{ticker}.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")

    best = test.sort_values(["rmse", "mae"]).iloc[0]
    pred = predictions[
        predictions["split"].eq("test")
        & predictions["model"].eq(best["model"])
    ].copy()
    fig = px.scatter(
        pred,
        x="actual",
        y="prediction",
        title=f"{ticker}: Actual vs Predicted, {best['model']}",
        hover_data=["Date"],
    )
    min_val = float(min(pred["actual"].min(), pred["prediction"].min()))
    max_val = float(max(pred["actual"].max(), pred["prediction"].max()))
    fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val, line={"color": "black"})
    fig.update_layout(width=750, height=650)
    write_html(fig, f"debug_single_stock_raw_price_actual_vs_predicted_{ticker}.html")


def main() -> None:
    args = parse_args()
    ticker = args.ticker.upper()
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)

    data = load_raw_stock(ticker, args.horizon)
    results, predictions, features = run_models(data)

    result_path = config.TABLES_DIR / f"debug_single_stock_raw_price_results_{ticker}.csv"
    prediction_path = config.PROCESSED_DIR / f"debug_single_stock_raw_price_predictions_{ticker}.csv"
    feature_path = config.TABLES_DIR / f"debug_single_stock_raw_price_feature_values_{ticker}.csv"
    data_path = config.PROCESSED_DIR / f"debug_single_stock_raw_price_dataset_{ticker}.csv"

    data.to_csv(data_path, index=False)
    results.to_csv(result_path, index=False)
    predictions.to_csv(prediction_path, index=False)
    features.to_csv(feature_path, index=False)
    save_plots(results, predictions, ticker)

    print("Single-stock raw-price debug experiment complete")
    print(f"Ticker: {ticker}")
    print(f"Raw features used as model inputs: {RAW_FEATURES}")
    print("Date and Ticker are kept as row identifiers, not model features.")
    print(f"Dataset: {data_path}")
    print(f"Results: {result_path}")
    print(f"Predictions: {prediction_path}")
    print(f"Feature values: {feature_path}")
    print()
    print("Rows by split:")
    print(data["split"].value_counts().reindex(["train", "validation", "test"]).to_string())
    print()
    print("Test metrics:")
    print(
        results[results["split"].eq("test")]
        .sort_values("rmse")
        [["model", "rmse", "mae", "r2", "directional_accuracy"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
