from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import torch
from torch import nn

from . import config
from .models_baseline import FEATURE_GROUPS
from .models_lstm import (
    BATCH_SIZE,
    DROPOUT,
    HIDDEN_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    NUM_LAYERS,
    PATIENCE,
    SEED,
    SEQUENCE_LENGTH,
    build_sequences,
    load_modeling_dataset,
    make_loader,
    predict,
    regression_metrics,
    scale_features,
    set_seed,
)


MODEL_NAME = "gru"
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


class ReturnGRU(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.head(self.dropout(last)).squeeze(-1)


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

    model = ReturnGRU(input_size=len(features)).to(device)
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
        title="GRU Train and Validation Loss",
        markers=True,
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1200, height=750)
    write_html(fig, "gru_loss_curves.html")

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
    path = config.FIGURES_DIR / "gru_loss_curves.png"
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
        title=f"GRU Actual vs Predicted, {group}",
        opacity=0.55,
    )
    min_val = float(min(plot_data["actual"].min(), plot_data["prediction"].min()))
    max_val = float(max(plot_data["actual"].max(), plot_data["prediction"].max()))
    fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val, line={"color": "black"})
    fig.update_layout(width=850, height=750)
    write_html(fig, "gru_actual_vs_predicted.html")

    fig_static, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(plot_data["actual"], plot_data["prediction"], s=10, alpha=0.35)
    ax.plot([min_val, max_val], [min_val, max_val], color="black", linewidth=1)
    ax.set_title(f"GRU Actual vs Predicted, {group}")
    ax.set_xlabel("Actual next 5-day return")
    ax.set_ylabel("Predicted next 5-day return")
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "gru_actual_vs_predicted.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def save_rmse_comparison(gru_results: pd.DataFrame) -> None:
    rows = [gru_results[gru_results["split"].eq("test")][["model", "feature_group", "rmse"]]]

    lstm_path = config.TABLES_DIR / "lstm_results.csv"
    if lstm_path.exists():
        lstm = pd.read_csv(lstm_path)
        rows.insert(0, lstm[lstm["split"].eq("test")][["model", "feature_group", "rmse"]])

    baseline_path = config.TABLES_DIR / "baseline_model_results.csv"
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        baseline = baseline[
            baseline["split"].eq("test") & baseline["model"].isin(["lasso", "random_forest", "naive_zero"])
        ][["model", "feature_group", "rmse"]]
        rows.insert(0, baseline)

    plot_data = pd.concat(rows, ignore_index=True)
    fig = px.bar(
        plot_data,
        x="feature_group",
        y="rmse",
        color="model",
        barmode="group",
        title="Test RMSE Comparison: Baselines, LSTM, and GRU",
    )
    fig.update_layout(width=1150, height=650, xaxis_title="Feature group")
    write_html(fig, "gru_model_rmse_comparison.html")

    pivot = plot_data.pivot_table(index="feature_group", columns="model", values="rmse", aggfunc="min")
    fig_static, ax = plt.subplots(figsize=(11, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Test RMSE Comparison: Baselines, LSTM, and GRU")
    ax.set_xlabel("Feature group")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=25)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "gru_model_rmse_comparison.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def main() -> None:
    set_seed(SEED)
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    print(f"Using device: {device}")

    data = load_modeling_dataset()
    results = []
    predictions = []
    losses = []

    for feature_group, features in FEATURE_GROUPS.items():
        print(f"Training GRU for {feature_group} ({len(features)} features)")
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

    results_path = config.TABLES_DIR / "gru_results.csv"
    predictions_path = config.PROCESSED_DIR / "gru_predictions.csv"
    losses_path = config.TABLES_DIR / "gru_training_history.csv"
    results_df.to_csv(results_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    losses_df.to_csv(losses_path, index=False)

    save_loss_plots(losses_df)
    save_actual_vs_predicted(predictions_df, results_df)
    save_rmse_comparison(results_df)

    print("GRU experiments complete")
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
