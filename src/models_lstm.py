from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .models_baseline import FEATURE_GROUPS, TARGET


SEED = 42
SEQUENCE_LENGTH = 30
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 256
MAX_EPOCHS = 80
PATIENCE = 10
LEARNING_RATE = 1e-3
MODEL_NAME = "lstm"
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


@dataclass
class SequenceData:
    x: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame


class ReturnLSTM(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(self.dropout(last)).squeeze(-1)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mse": float(mse),
        "rmse": float(math.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "directional_accuracy": float((np.sign(y_true) == np.sign(y_pred)).mean()),
    }


def load_modeling_dataset() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    return pd.read_csv(path, parse_dates=["Date"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)


def scale_features(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    missing = [feature for feature in features if feature not in data.columns]
    if missing:
        raise KeyError(f"Missing LSTM features: {missing}")

    out = data.copy()
    for feature in features:
        out[feature] = out[feature].astype("float64")
    scaler = StandardScaler()
    train_mask = out["split"].eq("train")
    scaler.fit(out.loc[train_mask, features])
    scaled = scaler.transform(out[features])
    for index, feature in enumerate(features):
        out[feature] = scaled[:, index]
    return out


def build_sequences(data: pd.DataFrame, features: list[str]) -> SequenceData:
    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    meta_rows: list[dict[str, object]] = []

    for ticker, ticker_data in data.groupby("Ticker", sort=True):
        one = ticker_data.sort_values("Date").reset_index(drop=True)
        feature_values = one[features].to_numpy(dtype=np.float32)
        targets = one[TARGET].to_numpy(dtype=np.float32)
        for end_idx in range(SEQUENCE_LENGTH - 1, len(one)):
            sequence = feature_values[end_idx - SEQUENCE_LENGTH + 1 : end_idx + 1]
            if np.isnan(sequence).any() or np.isnan(targets[end_idx]):
                continue
            x_rows.append(sequence)
            y_rows.append(float(targets[end_idx]))
            meta_rows.append(
                {
                    "Date": one.loc[end_idx, "Date"],
                    "Ticker": ticker,
                    "split": one.loc[end_idx, "split"],
                    "actual": float(targets[end_idx]),
                }
            )

    if not x_rows:
        raise RuntimeError("No LSTM sequences were created.")

    return SequenceData(
        x=np.stack(x_rows).astype(np.float32),
        y=np.asarray(y_rows, dtype=np.float32),
        meta=pd.DataFrame(meta_rows),
    )


def make_loader(x: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator)


def train_one_group(
    feature_group: str,
    features: list[str],
    data: pd.DataFrame,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scaled = scale_features(data, features)
    sequences = build_sequences(scaled, features)

    masks = {split: sequences.meta["split"].eq(split).to_numpy() for split in ["train", "validation", "test"]}
    x_train, y_train = sequences.x[masks["train"]], sequences.y[masks["train"]]
    x_val, y_val = sequences.x[masks["validation"]], sequences.y[masks["validation"]]
    x_test, y_test = sequences.x[masks["test"]], sequences.y[masks["test"]]

    model = ReturnLSTM(input_size=len(features)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    train_loader = make_loader(x_train, y_train, shuffle=True)
    val_loader = make_loader(x_val, y_val, shuffle=False)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    patience_used = 0
    loss_rows = []

    for epoch in range(1, MAX_EPOCHS + 1):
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
                "model": MODEL_NAME,
                "feature_group": feature_group,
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
            if patience_used >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    prediction_rows = []
    result_rows = []
    for split, mask in masks.items():
        split_x = sequences.x[mask]
        split_y = sequences.y[mask]
        y_pred = predict(model, split_x, device)
        split_meta = sequences.meta.loc[mask, ["Date", "Ticker", "actual"]].copy()
        split_meta["prediction"] = y_pred
        split_meta["model"] = MODEL_NAME
        split_meta["feature_group"] = feature_group
        split_meta["split"] = split
        prediction_rows.append(split_meta)

        row = {
            "model": MODEL_NAME,
            "feature_group": feature_group,
            "split": split,
            **regression_metrics(split_y, y_pred),
            "sequence_length": SEQUENCE_LENGTH,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val,
            "n_sequences": int(len(split_y)),
        }
        result_rows.append(row)

    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(loss_rows)


def predict(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), shuffle=False)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds).astype(float)


def write_html(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_loss_plots(losses: pd.DataFrame) -> None:
    long = losses.melt(
        id_vars=["model", "feature_group", "epoch"],
        value_vars=["train_loss", "validation_loss"],
        var_name="series",
        value_name="loss",
    )
    fig = px.line(
        long,
        x="epoch",
        y="loss",
        color="series",
        facet_col="feature_group",
        facet_col_wrap=2,
        title="LSTM Train and Validation Loss",
        markers=True,
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1200, height=750)
    write_html(fig, "lstm_loss_curves.html")

    groups = list(losses["feature_group"].drop_duplicates())
    fig_static, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    for ax, group in zip(axes.ravel(), groups):
        one = losses[losses["feature_group"].eq(group)]
        ax.plot(one["epoch"], one["train_loss"], label="train")
        ax.plot(one["epoch"], one["validation_loss"], label="validation")
        ax.set_title(group)
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE loss")
        ax.legend()
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "lstm_loss_curves.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def save_actual_vs_predicted(predictions: pd.DataFrame, results: pd.DataFrame) -> None:
    best = results[results["split"].eq("test")].sort_values(["rmse", "mae"]).head(1)
    if best.empty:
        return
    group = str(best.iloc[0]["feature_group"])
    plot_data = predictions[predictions["feature_group"].eq(group) & predictions["split"].eq("test")].copy()
    plot_data = plot_data.sample(n=min(2500, len(plot_data)), random_state=SEED)
    fig = px.scatter(
        plot_data,
        x="actual",
        y="prediction",
        color="Ticker",
        title=f"LSTM Actual vs Predicted, {group}",
        opacity=0.55,
    )
    min_val = float(min(plot_data["actual"].min(), plot_data["prediction"].min()))
    max_val = float(max(plot_data["actual"].max(), plot_data["prediction"].max()))
    fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val, line={"color": "black"})
    fig.update_layout(width=850, height=750)
    write_html(fig, "lstm_actual_vs_predicted.html")

    fig_static, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(plot_data["actual"], plot_data["prediction"], s=10, alpha=0.35)
    ax.plot([min_val, max_val], [min_val, max_val], color="black", linewidth=1)
    ax.set_title(f"LSTM Actual vs Predicted, {group}")
    ax.set_xlabel("Actual next 5-day return")
    ax.set_ylabel("Predicted next 5-day return")
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "lstm_actual_vs_predicted.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def save_rmse_comparison(lstm_results: pd.DataFrame) -> None:
    rows = [lstm_results[lstm_results["split"].eq("test")][["model", "feature_group", "rmse"]]]
    baseline_path = config.TABLES_DIR / "baseline_model_results.csv"
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        baseline = baseline[
            baseline["split"].eq("test") & baseline["model"].isin(["lasso", "random_forest"])
        ][["model", "feature_group", "rmse"]]
        rows.insert(0, baseline)
    plot_data = pd.concat(rows, ignore_index=True)
    fig = px.bar(
        plot_data,
        x="feature_group",
        y="rmse",
        color="model",
        barmode="group",
        title="Test RMSE Comparison: Lasso, Random Forest, and LSTM",
    )
    fig.update_layout(width=1150, height=650, xaxis_title="Feature group")
    write_html(fig, "lstm_baseline_rmse_comparison.html")

    pivot = plot_data.pivot_table(index="feature_group", columns="model", values="rmse", aggfunc="min")
    fig_static, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Test RMSE Comparison: Lasso, Random Forest, and LSTM")
    ax.set_xlabel("Feature group")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=25)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "lstm_baseline_rmse_comparison.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def main() -> None:
    set_seed(SEED)
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    # CPU is the default for reproducible local runs. CUDA worked for training
    # in this workspace but returned an unstable Windows process exit code.
    device = torch.device("cpu")
    print(f"Using device: {device}")

    data = load_modeling_dataset()
    results = []
    predictions = []
    losses = []

    for feature_group, features in FEATURE_GROUPS.items():
        print(f"Training LSTM for {feature_group} ({len(features)} features)")
        group_results, group_predictions, group_losses = train_one_group(feature_group, features, data, device)
        results.append(group_results)
        predictions.append(group_predictions)
        losses.append(group_losses)
        test_row = group_results[group_results["split"].eq("test")].iloc[0]
        print(
            f"  test rmse={test_row['rmse']:.6f}, "
            f"directional_accuracy={test_row['directional_accuracy']:.4f}, "
            f"best_epoch={int(test_row['best_epoch'])}"
        )

    results_df = pd.concat(results, ignore_index=True)
    predictions_df = pd.concat(predictions, ignore_index=True)
    losses_df = pd.concat(losses, ignore_index=True)

    results_path = config.TABLES_DIR / "lstm_results.csv"
    predictions_path = config.PROCESSED_DIR / "lstm_predictions.csv"
    losses_path = config.TABLES_DIR / "lstm_training_history.csv"
    results_df.to_csv(results_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    losses_df.to_csv(losses_path, index=False)

    save_loss_plots(losses_df)
    save_actual_vs_predicted(predictions_df, results_df)
    save_rmse_comparison(results_df)

    print("LSTM experiments complete")
    print(f"Results: {results_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Training history: {losses_path}")
    print()
    print("Test metrics:")
    print(
        results_df[results_df["split"].eq("test")][
            ["model", "feature_group", "rmse", "mae", "r2", "directional_accuracy", "best_epoch"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
