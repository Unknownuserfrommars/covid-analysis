from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .advanced_utils import choose_device
from .evaluation import metric_row
from .models_baseline import FEATURE_GROUPS, TARGET
from .models_lstm import (
    BATCH_SIZE as RNN_BATCH_SIZE,
    DROPOUT as RNN_DROPOUT,
    HIDDEN_SIZE as RNN_HIDDEN_SIZE,
    LEARNING_RATE as RNN_LEARNING_RATE,
    MAX_EPOCHS as RNN_MAX_EPOCHS,
    NUM_LAYERS as RNN_NUM_LAYERS,
    PATIENCE as RNN_PATIENCE,
)
from .models_transformer import (
    BATCH_SIZE as TRANSFORMER_BATCH_SIZE,
    D_MODEL,
    DROPOUT as TRANSFORMER_DROPOUT,
    LEARNING_RATE as TRANSFORMER_LEARNING_RATE,
    MAX_EPOCHS as TRANSFORMER_MAX_EPOCHS,
    N_HEADS,
    NUM_LAYERS as TRANSFORMER_NUM_LAYERS,
    PATIENCE as TRANSFORMER_PATIENCE,
)


SEED = 42
LOOKBACK_WINDOWS = [10, 20, 40, 50, 60]
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"

BASELINE_MODELS = ["naive_zero", "naive_train_mean"]
ML_MODELS = [
    "lasso",
    "random_forest",
    "decision_tree",
    "extra_trees",
    "gradient_boosting",
    "hist_gradient_boosting",
]
DEEP_MODELS = ["lstm", "gru", "transformer"]
ALL_MODELS = BASELINE_MODELS + ML_MODELS + DEEP_MODELS


TREE_MODEL_FAMILIES = {
    "random_forest": [
        {"n_estimators": 300, "max_depth": 4, "min_samples_leaf": 10, "max_features": "sqrt"},
        {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 10, "max_features": "sqrt"},
        {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 20, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 6, "min_samples_leaf": 20, "max_features": "sqrt"},
    ],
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


@dataclass
class WindowData:
    x_sequence: np.ndarray
    x_flat: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    flat_feature_names: list[str]


class LookbackLSTM(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=RNN_HIDDEN_SIZE,
            num_layers=RNN_NUM_LAYERS,
            dropout=RNN_DROPOUT if RNN_NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(RNN_DROPOUT)
        self.head = nn.Linear(RNN_HIDDEN_SIZE, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


class LookbackGRU(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=RNN_HIDDEN_SIZE,
            num_layers=RNN_NUM_LAYERS,
            dropout=RNN_DROPOUT if RNN_NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(RNN_DROPOUT)
        self.head = nn.Linear(RNN_HIDDEN_SIZE, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


class LookbackTransformer(nn.Module):
    def __init__(self, input_size: int, sequence_length: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, D_MODEL)
        self.position = nn.Parameter(torch.zeros(1, sequence_length, D_MODEL))
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=D_MODEL * 4,
            dropout=TRANSFORMER_DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=TRANSFORMER_NUM_LAYERS)
        self.head = nn.Sequential(
            nn.LayerNorm(D_MODEL),
            nn.Dropout(TRANSFORMER_DROPOUT),
            nn.Linear(D_MODEL, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(x) + self.position
        encoded = self.encoder(hidden)
        return self.head(encoded[:, -1, :]).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lookback-window sensitivity experiments.")
    parser.add_argument(
        "--lookbacks",
        default=",".join(str(item) for item in LOOKBACK_WINDOWS),
        help=f"Comma-separated lookback windows. Default: {','.join(str(item) for item in LOOKBACK_WINDOWS)}.",
    )
    parser.add_argument(
        "--models",
        default=",".join(ALL_MODELS),
        help=f"Comma-separated models. Default: {','.join(ALL_MODELS)}",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    return parser.parse_args()


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_lookbacks(value: str) -> list[int]:
    windows = [int(item) for item in parse_csv_list(value)]
    if not windows or any(window <= 0 for window in windows):
        raise ValueError("Lookback windows must be positive integers.")
    return windows


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    data = pd.read_csv(path, parse_dates=["Date"])
    return data.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def train_scaled_data(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = data.copy()
    missing = [feature for feature in features if feature not in out.columns]
    if missing:
        raise KeyError(f"Missing features: {missing}")
    for feature in features:
        out[feature] = pd.to_numeric(out[feature], errors="coerce").astype("float64")
    scaler = StandardScaler()
    train_mask = out["split"].eq("train")
    scaler.fit(out.loc[train_mask, features])
    scaled = scaler.transform(out[features])
    for index, feature in enumerate(features):
        out[feature] = scaled[:, index]
    return out


def flatten_feature_names(features: list[str], lookback: int) -> list[str]:
    return [
        f"{feature}_lag{lag}"
        for lag in range(lookback - 1, -1, -1)
        for feature in features
    ]


def build_window_data(data: pd.DataFrame, features: list[str], lookback: int) -> WindowData:
    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    meta_rows: list[dict[str, object]] = []

    for ticker, ticker_data in data.groupby("Ticker", sort=True):
        one = ticker_data.sort_values("Date").reset_index(drop=True)
        feature_values = one[features].to_numpy(dtype=np.float32)
        targets = one[TARGET].to_numpy(dtype=np.float32)
        for end_idx in range(lookback - 1, len(one)):
            sequence = feature_values[end_idx - lookback + 1 : end_idx + 1]
            target = targets[end_idx]
            if np.isnan(sequence).any() or np.isnan(target):
                continue
            x_rows.append(sequence)
            y_rows.append(float(target))
            meta_rows.append(
                {
                    "Date": one.loc[end_idx, "Date"],
                    "Ticker": ticker,
                    "split": one.loc[end_idx, "split"],
                    "actual": float(target),
                }
            )

    if not x_rows:
        raise RuntimeError(f"No windows were created for lookback={lookback}.")

    x_sequence = np.stack(x_rows).astype(np.float32)
    y = np.asarray(y_rows, dtype=np.float32)
    meta = pd.DataFrame(meta_rows)
    order = meta.sort_values(["Date", "Ticker"]).index.to_numpy()
    x_sequence = x_sequence[order]
    y = y[order]
    meta = meta.iloc[order].reset_index(drop=True)
    x_flat = x_sequence.reshape(x_sequence.shape[0], x_sequence.shape[1] * x_sequence.shape[2])
    return WindowData(
        x_sequence=x_sequence,
        x_flat=x_flat,
        y=y,
        meta=meta,
        flat_feature_names=flatten_feature_names(features, lookback),
    )


def split_masks(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    return {split: meta["split"].eq(split).to_numpy() for split in ["train", "validation", "test"]}


def prediction_frame(window_data: WindowData, split: str, model: str, feature_group: str, lookback: int, pred: np.ndarray) -> pd.DataFrame:
    mask = split_masks(window_data.meta)[split]
    out = window_data.meta.loc[mask, ["Date", "Ticker", "actual"]].copy()
    out["prediction"] = pred
    out["model"] = model
    out["feature_group"] = feature_group
    out["lookback"] = lookback
    out["split"] = split
    return out


def add_result(
    rows: list[dict[str, object]],
    model: str,
    feature_group: str,
    lookback: int,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    extra: dict[str, object] | None = None,
) -> None:
    row = metric_row(model, feature_group, split, y_true, y_pred, extra)
    row["lookback"] = lookback
    row["n_sequences"] = int(len(y_true))
    rows.append(row)


def fit_lasso(x_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    n_splits = min(5, max(2, len(y_train) // 700))
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lasso",
                LassoCV(
                    alphas=np.logspace(-5, -1, 60),
                    cv=TimeSeriesSplit(n_splits=n_splits),
                    max_iter=20000,
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def build_tree_model(model_name: str, params: dict[str, object]):
    if model_name == "random_forest":
        return RandomForestRegressor(**params, random_state=SEED, n_jobs=-1)
    if model_name == "decision_tree":
        return DecisionTreeRegressor(**params, random_state=SEED)
    if model_name == "extra_trees":
        return ExtraTreesRegressor(**params, random_state=SEED, n_jobs=-1)
    if model_name == "gradient_boosting":
        return GradientBoostingRegressor(**params, random_state=SEED)
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**params, random_state=SEED)
    raise ValueError(f"Unknown tree model: {model_name}")


def fit_and_score_tree_candidate(
    model_name: str,
    params: dict[str, object],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[float, object, dict[str, object]]:
    model = build_tree_model(model_name, params)
    model.fit(x_train, y_train)
    pred = model.predict(x_val)
    rmse = float(math.sqrt(np.mean((y_val - pred) ** 2)))
    return rmse, model, dict(params)


def tune_tree_model(
    model_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[object, dict[str, object]]:
    best_model = None
    best_params: dict[str, object] = {}
    best_rmse = float("inf")
    params_grid = TREE_MODEL_FAMILIES[model_name]
    if model_name in {"decision_tree", "gradient_boosting", "hist_gradient_boosting"}:
        candidates = Parallel(n_jobs=-1)(
            delayed(fit_and_score_tree_candidate)(model_name, params, x_train, y_train, x_val, y_val)
            for params in params_grid
        )
    else:
        candidates = [
            fit_and_score_tree_candidate(model_name, params, x_train, y_train, x_val, y_val)
            for params in params_grid
        ]
    for rmse, model, params in candidates:
        if rmse < best_rmse:
            best_model = model
            best_rmse = rmse
            best_params = dict(params)
            best_params["validation_rmse_for_selection"] = best_rmse
    if best_model is None:
        raise RuntimeError(f"Tuning failed for {model_name}.")
    return best_model, best_params


def run_naive_and_ml(
    window_data: WindowData,
    feature_group: str,
    lookback: int,
    selected_models: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    masks = split_masks(window_data.meta)
    result_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    x_train = window_data.x_flat[masks["train"]]
    y_train = window_data.y[masks["train"]]
    x_val = window_data.x_flat[masks["validation"]]
    y_val = window_data.y[masks["validation"]]

    naive_values = {
        "naive_zero": 0.0,
        "naive_train_mean": float(y_train.mean()),
    }
    for model_name, value in naive_values.items():
        if model_name not in selected_models:
            continue
        print(f"  Scoring {model_name} / {feature_group} / {lookback}d", flush=True)
        for split, mask in masks.items():
            pred = np.full(int(mask.sum()), value, dtype=float)
            add_result(result_rows, model_name, feature_group, lookback, split, window_data.y[mask], pred)
            prediction_rows.append(prediction_frame(window_data, split, model_name, feature_group, lookback, pred))

    if "lasso" in selected_models:
        print(f"  Fitting lasso / {feature_group} / {lookback}d", flush=True)
        model = fit_lasso(x_train, y_train)
        extra = {"alpha": float(model.named_steps["lasso"].alpha_)}
        for split, mask in masks.items():
            pred = model.predict(window_data.x_flat[mask])
            add_result(result_rows, "lasso", feature_group, lookback, split, window_data.y[mask], pred, extra)
            prediction_rows.append(prediction_frame(window_data, split, "lasso", feature_group, lookback, pred))

    for model_name in TREE_MODEL_FAMILIES:
        if model_name not in selected_models:
            continue
        print(f"  Tuning {model_name} / {feature_group} / {lookback}d", flush=True)
        model, params = tune_tree_model(model_name, x_train, y_train, x_val, y_val)
        print(
            f"    selected validation rmse={params['validation_rmse_for_selection']:.6f}",
            flush=True,
        )
        for split, mask in masks.items():
            pred = model.predict(window_data.x_flat[mask])
            add_result(result_rows, model_name, feature_group, lookback, split, window_data.y[mask], pred, params)
            prediction_rows.append(prediction_frame(window_data, split, model_name, feature_group, lookback, pred))

    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True)


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def predict_neural(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), batch_size=batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds).astype(float)


def neural_config(model_name: str) -> dict[str, object]:
    if model_name in {"lstm", "gru"}:
        return {
            "batch_size": RNN_BATCH_SIZE,
            "learning_rate": RNN_LEARNING_RATE,
            "max_epochs": RNN_MAX_EPOCHS,
            "patience": RNN_PATIENCE,
            "loss_name": "mse",
            "loss_fn": nn.MSELoss(),
            "hidden_size": RNN_HIDDEN_SIZE,
            "num_layers": RNN_NUM_LAYERS,
            "dropout": RNN_DROPOUT,
        }
    if model_name == "transformer":
        return {
            "batch_size": TRANSFORMER_BATCH_SIZE,
            "learning_rate": TRANSFORMER_LEARNING_RATE,
            "max_epochs": TRANSFORMER_MAX_EPOCHS,
            "patience": TRANSFORMER_PATIENCE,
            "loss_name": "huber",
            "loss_fn": nn.HuberLoss(delta=0.03),
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "num_layers": TRANSFORMER_NUM_LAYERS,
            "dropout": TRANSFORMER_DROPOUT,
        }
    raise ValueError(f"Unknown neural model: {model_name}")


def build_neural_model(model_name: str, input_size: int, lookback: int) -> nn.Module:
    if model_name == "lstm":
        return LookbackLSTM(input_size)
    if model_name == "gru":
        return LookbackGRU(input_size)
    if model_name == "transformer":
        return LookbackTransformer(input_size, lookback)
    raise ValueError(f"Unknown neural model: {model_name}")


def run_deep_model(
    model_name: str,
    window_data: WindowData,
    feature_group: str,
    lookback: int,
    input_size: int,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = neural_config(model_name)
    masks = split_masks(window_data.meta)
    x_train = window_data.x_sequence[masks["train"]]
    y_train = window_data.y[masks["train"]]
    x_val = window_data.x_sequence[masks["validation"]]
    y_val = window_data.y[masks["validation"]]

    model = build_neural_model(model_name, input_size, lookback).to(device)
    optimizer_cls = torch.optim.AdamW if model_name == "transformer" else torch.optim.Adam
    optimizer_kwargs = {"lr": cfg["learning_rate"]}
    if model_name == "transformer":
        optimizer_kwargs["weight_decay"] = 1e-4
    optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)
    loss_fn = cfg["loss_fn"]
    batch_size = int(cfg["batch_size"])
    train_loader = make_loader(x_train, y_train, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size=batch_size, shuffle=False)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    patience_used = 0
    loss_rows: list[dict[str, object]] = []

    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                val_losses.append(float(loss_fn(model(xb), yb).item()))

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        loss_rows.append(
            {
                "model": model_name,
                "feature_group": feature_group,
                "lookback": lookback,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_loss,
            }
        )
        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_used = 0
        else:
            patience_used += 1
            if patience_used >= int(cfg["patience"]):
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    result_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    extra = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "loss": cfg["loss_name"],
    }
    for key in ["hidden_size", "d_model", "n_heads", "num_layers", "dropout"]:
        if key in cfg:
            extra[key] = cfg[key]

    for split, mask in masks.items():
        pred = predict_neural(model, window_data.x_sequence[mask], batch_size=batch_size, device=device)
        add_result(result_rows, model_name, feature_group, lookback, split, window_data.y[mask], pred, extra)
        prediction_rows.append(prediction_frame(window_data, split, model_name, feature_group, lookback, pred))

    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(loss_rows)


def write_html(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}", flush=True)


def save_plots(results: pd.DataFrame, losses: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].copy()
    test["model_type"] = np.select(
        [
            test["model"].isin(BASELINE_MODELS),
            test["model"].isin(ML_MODELS),
            test["model"].isin(DEEP_MODELS),
        ],
        ["naive", "ml", "deep_learning"],
        default="other",
    )

    fig = px.line(
        test,
        x="lookback",
        y="rmse",
        color="model",
        line_dash="feature_group",
        facet_col="feature_group",
        facet_col_wrap=2,
        markers=True,
        title="Lookback Window Sensitivity: Test RMSE by Model and Feature Group",
        hover_data=["mae", "r2", "directional_accuracy", "n_sequences"],
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1300, height=850)
    write_html(fig, "lookback_window_test_rmse.html")

    best_by_window = test.sort_values(["lookback", "rmse", "mae"]).groupby("lookback", as_index=False).head(8)
    fig = px.bar(
        best_by_window,
        x="lookback",
        y="rmse",
        color="model",
        barmode="group",
        facet_col="feature_group",
        title="Lookback Window Sensitivity: Best Test RMSE Candidates",
        hover_data=["feature_group", "directional_accuracy"],
    )
    fig.update_layout(width=1350, height=650)
    write_html(fig, "lookback_window_best_candidates.html")

    best_model_group = test.sort_values(["lookback", "model", "rmse", "mae"]).groupby(
        ["lookback", "model"], as_index=False
    ).head(1)
    fig = px.imshow(
        best_model_group.pivot(index="model", columns="lookback", values="rmse"),
        text_auto=".4f",
        aspect="auto",
        color_continuous_scale="Viridis_r",
        title="Best Feature Group per Model and Lookback: Test RMSE",
    )
    fig.update_layout(width=950, height=700)
    write_html(fig, "lookback_window_model_heatmap.html")

    model_type_best = test.sort_values(["model_type", "lookback", "rmse", "mae"]).groupby(
        ["model_type", "lookback"], as_index=False
    ).head(1)
    fig = px.line(
        model_type_best,
        x="lookback",
        y="rmse",
        color="model_type",
        markers=True,
        title="Best Test RMSE by Model Family and Lookback",
        hover_data=["model", "feature_group", "directional_accuracy"],
    )
    fig.update_layout(width=1000, height=600)
    write_html(fig, "lookback_window_family_best_rmse.html")

    fig_static, ax = plt.subplots(figsize=(10, 5))
    pivot = model_type_best.pivot(index="lookback", columns="model_type", values="rmse")
    pivot.plot(marker="o", ax=ax)
    ax.set_title("Best Test RMSE by Model Family and Lookback")
    ax.set_xlabel("Lookback window")
    ax.set_ylabel("RMSE")
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "lookback_window_family_best_rmse.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}", flush=True)

    best_overall = test.sort_values(["rmse", "mae"]).head(20)
    fig_static, ax = plt.subplots(figsize=(11, 6))
    labels = best_overall.apply(
        lambda row: f"{row['model']} | {row['feature_group']} | {int(row['lookback'])}d",
        axis=1,
    )
    ax.barh(labels[::-1], best_overall["rmse"].iloc[::-1])
    ax.set_title("Top 20 Lookback Runs by Test RMSE")
    ax.set_xlabel("RMSE")
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "lookback_window_top20_rmse.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}", flush=True)

    if not losses.empty:
        best_deep_keys = (
            test[test["model"].isin(DEEP_MODELS)]
            .sort_values("rmse")
            .head(10)[["model", "feature_group", "lookback"]]
        )
        merged = losses.merge(best_deep_keys, on=["model", "feature_group", "lookback"], how="inner")
        if not merged.empty:
            long = merged.melt(
                id_vars=["model", "feature_group", "lookback", "epoch"],
                value_vars=["train_loss", "validation_loss"],
                var_name="series",
                value_name="loss",
            )
            long["run"] = long.apply(
                lambda row: f"{row['model']} | {row['feature_group']} | {int(row['lookback'])}d",
                axis=1,
            )
            fig = px.line(
                long,
                x="epoch",
                y="loss",
                color="run",
                line_dash="series",
                title="Loss Curves for Best Deep Lookback Runs",
            )
            fig.update_layout(width=1300, height=700)
            write_html(fig, "lookback_window_best_deep_loss.html")


def write_conclusion(results: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].copy()
    lookbacks = [int(value) for value in sorted(test["lookback"].unique())]
    lookbacks_text = ", ".join(str(value) for value in lookbacks)
    best = test.sort_values(["rmse", "mae"]).iloc[0]
    best_by_family = (
        test.assign(
            model_family=np.select(
                [test["model"].isin(BASELINE_MODELS), test["model"].isin(ML_MODELS), test["model"].isin(DEEP_MODELS)],
                ["naive", "ml", "deep_learning"],
                default="other",
            )
        )
        .sort_values(["model_family", "rmse", "mae"])
        .groupby("model_family", as_index=False)
        .head(1)
    )
    best_by_lookback = test.sort_values(["lookback", "rmse", "mae"]).groupby("lookback", as_index=False).head(1)
    naive_best = test[test["model"].eq("naive_zero")].sort_values(["lookback", "rmse", "mae"]).groupby(
        "lookback", as_index=False
    ).head(1)
    comparison = best_by_lookback.merge(
        naive_best[["lookback", "rmse"]].rename(columns={"rmse": "naive_zero_rmse"}),
        on="lookback",
        how="left",
    )
    comparison["rmse_delta_vs_naive_zero"] = comparison["rmse"] - comparison["naive_zero_rmse"]

    lines = [
        "# Lookback Window Sensitivity Results",
        "",
        "Command:",
        "",
        "```powershell",
        f"python -m src.lookback_window_experiments --lookbacks {','.join(str(value) for value in lookbacks)}",
        "```",
        "",
        f"This experiment compares lookback windows of {lookbacks_text} trading days.",
        "For each lookback, it evaluates feature groups A-D across naive baselines, tabular ML models using flattened lag windows, and deep sequence models using the same windows.",
        "",
        "Models included:",
        "",
        "- Naive zero and naive train mean.",
        "- Lasso and Random Forest.",
        "- Decision Tree, ExtraTrees, Gradient Boosting, and HistGradientBoosting.",
        "- LSTM, GRU, and Transformer.",
        "",
        "The target remains `target_next_5d_return`. Windows are built within ticker only and never cross ticker boundaries.",
        "",
        "## Main Result",
        "",
        f"Best overall test RMSE: `{best['rmse']:.6f}` from `{best['model']}` using `{best['feature_group']}` with a `{int(best['lookback'])}`-day lookback.",
        "",
        "Best by model family:",
        "",
        "| Family | Model | Feature group | Lookback | RMSE | MAE | Directional accuracy |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for _, row in best_by_family.iterrows():
        lines.append(
            f"| {row['model_family']} | {row['model']} | {row['feature_group']} | {int(row['lookback'])} | "
            f"{row['rmse']:.6f} | {row['mae']:.6f} | {row['directional_accuracy']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Best by lookback window:",
            "",
            "| Lookback | Best model | Feature group | RMSE | Naive-zero RMSE | Delta vs naive zero |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for _, row in comparison.iterrows():
        lines.append(
            f"| {int(row['lookback'])} | {row['model']} | {row['feature_group']} | "
            f"{row['rmse']:.6f} | {row['naive_zero_rmse']:.6f} | {row['rmse_delta_vs_naive_zero']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
        ]
    )
    if (comparison["rmse_delta_vs_naive_zero"] < 0).any():
        gains = comparison[comparison["rmse_delta_vs_naive_zero"] < 0].copy()
        best_gain = gains.sort_values("rmse_delta_vs_naive_zero").iloc[0]
        lines.append(
            "At least one lookback/model combination beats the zero-return benchmark, but the size and stability of the gain should be judged by the table above."
        )
        lines.append(
            f"The largest improvement is `{best_gain['rmse_delta_vs_naive_zero']:.6f}` RMSE at the `{int(best_gain['lookback'])}`-day window."
        )
    else:
        lines.append(
            "None of the tested lookback windows beats the zero-return benchmark on test RMSE. This supports the earlier interpretation that increasing input history alone does not solve short-horizon return prediction."
        )
    lines.extend(
        [
            "",
            "This is a lookback-window robustness check, not a new target or new train/test split. It should be used to discuss whether 30 trading days was an arbitrary weak choice. The answer is empirical: the tested alternatives do not by themselves guarantee a stable predictive improvement.",
            "",
            "## Larger Hidden-Size Feasibility",
            "",
            "The current recurrent neural networks use `hidden_size=64` with `num_layers=2`. This means the LSTM/GRU hidden state has 64 units per recurrent layer; it does not mean 64 hidden layers.",
            "",
            "A `hidden_size=128` run is technically feasible on the available RTX 4090-class GPU and should roughly increase recurrent-parameter count and runtime, but it is unlikely to be the first fix for weak predictability because the existing errors are close to the zero-return benchmark and larger models can overfit noisy daily returns.",
            "",
            "A `128+64` design is also feasible, but it is a different architecture choice. It could mean either stacked recurrent layers with different hidden widths, or a neural head such as `Linear(128 -> 64 -> 1)` after the recurrent encoder. Because the current scripts use a uniform hidden size across recurrent layers, testing `128+64` should be implemented as a separate architecture experiment rather than silently changing the baseline LSTM/GRU.",
            "",
            "Recommended doability conclusion: run `hidden_size=128` only as a separate robustness experiment after this lookback-window grid is complete. Keep the same target, splits, feature groups, early stopping, and metrics, and compare it against the 64-unit result and the same-lookback naive-zero benchmark.",
            "",
            "Generated outputs:",
            "",
            "- `outputs/tables/lookback_window_results.csv`",
            "- `outputs/tables/lookback_window_test_rmse_comprehensive.csv`",
            "- `outputs/tables/lookback_window_best_test_rmse_by_model_range.csv`",
            "- `outputs/tables/lookback_window_best_test_by_window.csv`",
            "- `outputs/tables/lookback_window_best_test_by_model.csv`",
            "- `outputs/tables/lookback_window_family_summary.csv`",
            "- `data/processed/lookback_window_predictions.csv`",
            "- `outputs/tables/lookback_window_training_history.csv`",
            "- `outputs/figures/interactive/lookback_window_test_rmse.html`",
            "- `outputs/figures/interactive/lookback_window_best_candidates.html`",
            "- `outputs/figures/interactive/lookback_window_model_heatmap.html`",
            "- `outputs/figures/interactive/lookback_window_family_best_rmse.html`",
            "- `outputs/figures/interactive/lookback_window_best_deep_loss.html`",
            "- `outputs/figures/lookback_window_family_best_rmse.png`",
            "- `outputs/figures/lookback_window_top20_rmse.png`",
            "",
        ]
    )
    path = config.ROOT / "paper" / "lookback_window_results.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}", flush=True)


def save_checkpoint(
    result_frames: list[pd.DataFrame],
    prediction_frames: list[pd.DataFrame],
    loss_frames: list[pd.DataFrame],
) -> None:
    if not result_frames:
        return
    results = pd.concat(result_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    losses = pd.concat(loss_frames, ignore_index=True) if loss_frames else pd.DataFrame()
    results.to_csv(config.TABLES_DIR / "lookback_window_results_checkpoint.csv", index=False)
    predictions.to_csv(config.PROCESSED_DIR / "lookback_window_predictions_checkpoint.csv", index=False)
    losses.to_csv(config.TABLES_DIR / "lookback_window_training_history_checkpoint.csv", index=False)


def save_rmse_pivot_tables(results: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].copy()
    feature_columns = list(FEATURE_GROUPS.keys())
    comprehensive_rows = []
    for lookback in sorted(test["lookback"].unique()):
        one = test[test["lookback"].eq(lookback)]
        table = one.pivot_table(index="model", columns="feature_group", values="rmse", aggfunc="min")
        table = table.reindex([model for model in ALL_MODELS if model in table.index])
        table = table.reindex(columns=feature_columns)
        table.index.name = "model"
        path = config.TABLES_DIR / f"lookback_{int(lookback)}d_test_rmse_by_model_feature_group.csv"
        table.to_csv(path)
        print(f"Wrote {path}", flush=True)
        for model_name, row in table.iterrows():
            best_feature = row.astype(float).idxmin()
            comprehensive_rows.append(
                {
                    "lookback": int(lookback),
                    "model": model_name,
                    **{feature: row[feature] for feature in feature_columns},
                    "best_rmse": row[best_feature],
                    "best_feature_group": best_feature,
                }
            )
    if comprehensive_rows:
        comprehensive = pd.DataFrame(comprehensive_rows)
        comprehensive.to_csv(config.TABLES_DIR / "lookback_window_test_rmse_comprehensive.csv", index=False)
        best_matrix = comprehensive.pivot(index="model", columns="lookback", values="best_rmse")
        best_matrix = best_matrix.reindex([model for model in ALL_MODELS if model in best_matrix.index])
        best_matrix.to_csv(config.TABLES_DIR / "lookback_window_best_test_rmse_by_model_range.csv")
        print(f"Wrote {config.TABLES_DIR / 'lookback_window_test_rmse_comprehensive.csv'}", flush=True)
        print(f"Wrote {config.TABLES_DIR / 'lookback_window_best_test_rmse_by_model_range.csv'}", flush=True)


def save_tables(results: pd.DataFrame, predictions: pd.DataFrame, losses: pd.DataFrame) -> None:
    results_path = config.TABLES_DIR / "lookback_window_results.csv"
    predictions_path = config.PROCESSED_DIR / "lookback_window_predictions.csv"
    losses_path = config.TABLES_DIR / "lookback_window_training_history.csv"
    best_by_window_path = config.TABLES_DIR / "lookback_window_best_test_by_window.csv"
    best_by_model_path = config.TABLES_DIR / "lookback_window_best_test_by_model.csv"
    family_path = config.TABLES_DIR / "lookback_window_family_summary.csv"

    results.to_csv(results_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    losses.to_csv(losses_path, index=False)

    test = results[results["split"].eq("test")].copy()
    test["model_family"] = np.select(
        [test["model"].isin(BASELINE_MODELS), test["model"].isin(ML_MODELS), test["model"].isin(DEEP_MODELS)],
        ["naive", "ml", "deep_learning"],
        default="other",
    )
    test.sort_values(["lookback", "rmse", "mae"]).groupby("lookback", as_index=False).head(1).to_csv(
        best_by_window_path, index=False
    )
    test.sort_values(["model", "rmse", "mae"]).groupby("model", as_index=False).head(1).to_csv(
        best_by_model_path, index=False
    )
    test.sort_values(["model_family", "lookback", "rmse", "mae"]).groupby(
        ["model_family", "lookback"], as_index=False
    ).head(1).to_csv(family_path, index=False)
    save_rmse_pivot_tables(results)

    print(f"Wrote {results_path}", flush=True)
    print(f"Wrote {predictions_path}", flush=True)
    print(f"Wrote {losses_path}", flush=True)
    print(f"Wrote {best_by_window_path}", flush=True)
    print(f"Wrote {best_by_model_path}", flush=True)
    print(f"Wrote {family_path}", flush=True)


def run_experiment(lookbacks: list[int], selected_models: set[str], device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = load_data()
    result_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    loss_frames: list[pd.DataFrame] = []
    total_runs = len(lookbacks) * len(FEATURE_GROUPS)
    run_index = 0

    for lookback in lookbacks:
        for feature_group, features in FEATURE_GROUPS.items():
            run_index += 1
            print(f"[{run_index}/{total_runs}] Building {lookback}d windows for {feature_group}", flush=True)
            raw_windows = build_window_data(data, features, lookback)
            print(
                "  sequences: "
                + ", ".join(
                    f"{split}={int(mask.sum())}"
                    for split, mask in split_masks(raw_windows.meta).items()
                ),
                flush=True,
            )
            ml_results, ml_predictions = run_naive_and_ml(raw_windows, feature_group, lookback, selected_models)
            if not ml_results.empty:
                result_frames.append(ml_results)
                prediction_frames.append(ml_predictions)

            deep_selected = [model for model in DEEP_MODELS if model in selected_models]
            if deep_selected:
                scaled = train_scaled_data(data, features)
                deep_windows = build_window_data(scaled, features, lookback)
                for model_name in deep_selected:
                    print(f"  Training {model_name} / {feature_group} / {lookback}d", flush=True)
                    deep_results, deep_predictions, deep_losses = run_deep_model(
                        model_name,
                        deep_windows,
                        feature_group,
                        lookback,
                        input_size=len(features),
                        device=device,
                    )
                    result_frames.append(deep_results)
                    prediction_frames.append(deep_predictions)
                    loss_frames.append(deep_losses)
                    test_row = deep_results[deep_results["split"].eq("test")].iloc[0]
                    print(
                        f"    test rmse={test_row['rmse']:.6f}, "
                        f"directional_accuracy={test_row['directional_accuracy']:.4f}, "
                        f"best_epoch={int(test_row['best_epoch'])}",
                        flush=True,
                    )
            save_checkpoint(result_frames, prediction_frames, loss_frames)

    return (
        pd.concat(result_frames, ignore_index=True),
        pd.concat(prediction_frames, ignore_index=True),
        pd.concat(loss_frames, ignore_index=True) if loss_frames else pd.DataFrame(),
    )


def main() -> None:
    args = parse_args()
    selected_models = set(parse_csv_list(args.models))
    unknown = selected_models - set(ALL_MODELS)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    lookbacks = parse_lookbacks(args.lookbacks)
    set_seed(SEED)
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    print(f"Using device: {device}", flush=True)
    print(f"Lookbacks: {lookbacks}", flush=True)
    print(f"Models: {sorted(selected_models)}", flush=True)

    results, predictions, losses = run_experiment(lookbacks, selected_models, device)
    save_tables(results, predictions, losses)
    save_plots(results, losses)
    write_conclusion(results)

    test = results[results["split"].eq("test")].sort_values(["rmse", "mae"])
    print("Lookback experiment complete", flush=True)
    print("Best test runs:", flush=True)
    print(
        test[["model", "feature_group", "lookback", "rmse", "mae", "r2", "directional_accuracy"]]
        .head(20)
        .round(6)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
