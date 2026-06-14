from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import torch
from torch import nn

from . import config
from .advanced_utils import (
    INTERACTIVE_DIR,
    build_sequences,
    choose_device,
    ensure_output_dirs,
    fit_train_scaler,
    load_modeling_dataset,
    make_loader,
    regression_metrics,
    set_seed,
    split_arrays,
)
from .models_baseline import FEATURE_GROUPS


MODEL_NAME = "transformer"
SEQUENCE_LENGTH = 30
D_MODEL = 64
N_HEADS = 4
NUM_LAYERS = 2
DROPOUT = 0.2
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
MAX_EPOCHS = 60
PATIENCE = 8


class ReturnTransformer(nn.Module):
    def __init__(self, input_size: int, sequence_length: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, D_MODEL)
        self.position = nn.Parameter(torch.zeros(1, sequence_length, D_MODEL))
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=D_MODEL * 4,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=NUM_LAYERS)
        self.head = nn.Sequential(
            nn.LayerNorm(D_MODEL),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(x) + self.position
        encoded = self.encoder(hidden)
        pooled = encoded[:, -1, :]
        return self.head(pooled).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Transformer sequence return models.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    return parser.parse_args()


def predict(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), shuffle=False, batch_size=BATCH_SIZE)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds).astype(float)


def train_one_group(
    feature_group: str,
    features: list[str],
    data: pd.DataFrame,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scaled = fit_train_scaler(data, features)
    sequences = build_sequences(scaled, features, sequence_length=SEQUENCE_LENGTH)
    splits = split_arrays(sequences)
    x_train, y_train, _ = splits["train"]
    x_val, y_val, _ = splits["validation"]

    model = ReturnTransformer(input_size=len(features), sequence_length=SEQUENCE_LENGTH).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.HuberLoss(delta=0.03)
    train_loader = make_loader(x_train, y_train, shuffle=True, batch_size=BATCH_SIZE)
    val_loader = make_loader(x_val, y_val, shuffle=False, batch_size=BATCH_SIZE)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    patience_used = 0
    loss_rows = []

    for epoch in range(1, max_epochs + 1):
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
            if patience_used >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    result_rows = []
    prediction_rows = []
    for split, (x_split, y_split, meta) in splits.items():
        y_pred = predict(model, x_split, device)
        prediction = meta[["Date", "Ticker", "actual"]].copy()
        prediction["prediction"] = y_pred
        prediction["model"] = MODEL_NAME
        prediction["feature_group"] = feature_group
        prediction["split"] = split
        prediction_rows.append(prediction)
        result_rows.append(
            {
                "model": MODEL_NAME,
                "feature_group": feature_group,
                "split": split,
                **regression_metrics(y_split, y_pred),
                "sequence_length": SEQUENCE_LENGTH,
                "d_model": D_MODEL,
                "n_heads": N_HEADS,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "loss": "huber",
                "best_epoch": best_epoch,
                "best_validation_loss": best_val,
                "n_sequences": int(len(y_split)),
            }
        )

    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(loss_rows)


def write_html(fig, filename: str) -> None:
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame, predictions: pd.DataFrame, losses: pd.DataFrame) -> None:
    loss_long = losses.melt(
        id_vars=["model", "feature_group", "epoch"],
        value_vars=["train_loss", "validation_loss"],
        var_name="series",
        value_name="loss",
    )
    fig = px.line(
        loss_long,
        x="epoch",
        y="loss",
        color="series",
        facet_col="feature_group",
        facet_col_wrap=2,
        title="Transformer Train and Validation Loss",
        markers=True,
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1200, height=750)
    write_html(fig, "transformer_loss_curves.html")

    groups = list(losses["feature_group"].drop_duplicates())
    fig_static, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    for ax, group in zip(axes.ravel(), groups):
        one = losses[losses["feature_group"].eq(group)]
        ax.plot(one["epoch"], one["train_loss"], label="train")
        ax.plot(one["epoch"], one["validation_loss"], label="validation")
        ax.set_title(group)
        ax.set_xlabel("epoch")
        ax.set_ylabel("Huber loss")
        ax.legend()
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "transformer_loss_curves.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")

    best = results[results["split"].eq("test")].sort_values(["rmse", "mae"]).head(1)
    if not best.empty:
        group = str(best.iloc[0]["feature_group"])
        plot_data = predictions[predictions["split"].eq("test") & predictions["feature_group"].eq(group)].copy()
        plot_data = plot_data.sample(n=min(2500, len(plot_data)), random_state=42)
        fig = px.scatter(
            plot_data,
            x="actual",
            y="prediction",
            color="Ticker",
            title=f"Transformer Actual vs Predicted, {group}",
            opacity=0.55,
        )
        min_val = float(min(plot_data["actual"].min(), plot_data["prediction"].min()))
        max_val = float(max(plot_data["actual"].max(), plot_data["prediction"].max()))
        fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val, line={"color": "black"})
        fig.update_layout(width=850, height=750)
        write_html(fig, "transformer_actual_vs_predicted.html")

    rows = [results[results["split"].eq("test")][["model", "feature_group", "rmse"]]]
    for filename in ["baseline_model_results.csv", "lstm_results.csv", "gru_results.csv"]:
        path = config.TABLES_DIR / filename
        if path.exists():
            frame = pd.read_csv(path)
            rows.insert(0, frame[frame["split"].eq("test")][["model", "feature_group", "rmse"]])
    compare = pd.concat(rows, ignore_index=True)
    compare = compare[compare["model"].isin(["naive_zero", "lasso", "random_forest", "lstm", "gru", MODEL_NAME])]
    fig = px.bar(
        compare,
        x="feature_group",
        y="rmse",
        color="model",
        barmode="group",
        title="Test RMSE Comparison Including Transformer",
    )
    fig.update_layout(width=1200, height=650)
    write_html(fig, "transformer_model_rmse_comparison.html")


def main() -> None:
    args = parse_args()
    set_seed()
    ensure_output_dirs()
    device = choose_device(args.device)
    print(f"Using device: {device}")

    data = load_modeling_dataset()
    results = []
    predictions = []
    losses = []
    for feature_group, features in FEATURE_GROUPS.items():
        print(f"Training Transformer for {feature_group} ({len(features)} features)")
        group_results, group_predictions, group_losses = train_one_group(
            feature_group, features, data, device, max_epochs=args.epochs, patience=args.patience
        )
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

    results_path = config.TABLES_DIR / "transformer_results.csv"
    predictions_path = config.PROCESSED_DIR / "transformer_predictions.csv"
    losses_path = config.TABLES_DIR / "transformer_training_history.csv"
    results_df.to_csv(results_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    losses_df.to_csv(losses_path, index=False)
    save_plots(results_df, predictions_df, losses_df)

    print("Transformer experiments complete")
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
