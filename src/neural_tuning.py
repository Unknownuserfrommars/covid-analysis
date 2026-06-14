from __future__ import annotations

import argparse
from dataclasses import dataclass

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


MODEL_NAME = "neural_sweep"
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
MAX_EPOCHS = 50
PATIENCE = 7


@dataclass(frozen=True)
class SweepConfig:
    architecture: str
    feature_group: str
    sequence_length: int
    hidden_size: int
    num_layers: int
    dropout: float
    loss: str


class RecurrentRegressor(nn.Module):
    def __init__(self, architecture: str, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        rnn_cls = nn.LSTM if architecture == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune small recurrent neural return models.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--full", action="store_true", help="Run a larger sweep.")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    return parser.parse_args()


def default_configs(full: bool) -> list[SweepConfig]:
    if full:
        configs = []
        for architecture in ["lstm", "gru"]:
            for feature_group in ["B_price_market", "C_price_market_covid", "D_all_features"]:
                for sequence_length in [10, 30, 60]:
                    for hidden_size in [32, 64, 128]:
                        for dropout in [0.1, 0.3]:
                            configs.append(
                                SweepConfig(architecture, feature_group, sequence_length, hidden_size, 2, dropout, "huber")
                            )
        return configs
    return [
        SweepConfig("lstm", "C_price_market_covid", 10, 64, 2, 0.2, "huber"),
        SweepConfig("lstm", "C_price_market_covid", 60, 64, 2, 0.2, "huber"),
        SweepConfig("lstm", "C_price_market_covid", 30, 128, 2, 0.3, "huber"),
        SweepConfig("gru", "C_price_market_covid", 10, 64, 2, 0.2, "huber"),
        SweepConfig("gru", "C_price_market_covid", 60, 64, 2, 0.2, "huber"),
        SweepConfig("gru", "D_all_features", 30, 64, 2, 0.4, "huber"),
    ]


def loss_function(name: str) -> nn.Module:
    if name == "huber":
        return nn.HuberLoss(delta=0.03)
    return nn.MSELoss()


def predict(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), shuffle=False, batch_size=BATCH_SIZE)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds).astype(float)


def train_config(
    cfg: SweepConfig,
    data: pd.DataFrame,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = FEATURE_GROUPS[cfg.feature_group]
    scaled = fit_train_scaler(data, features)
    sequences = build_sequences(scaled, features, sequence_length=cfg.sequence_length)
    splits = split_arrays(sequences)
    x_train, y_train, _ = splits["train"]
    x_val, y_val, _ = splits["validation"]
    x_test, y_test, _ = splits["test"]

    model = RecurrentRegressor(
        cfg.architecture,
        input_size=len(features),
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = loss_function(cfg.loss)
    train_loader = make_loader(x_train, y_train, shuffle=True, batch_size=BATCH_SIZE)
    val_loader = make_loader(x_val, y_val, shuffle=False, batch_size=BATCH_SIZE)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    patience_used = 0
    history = []
    run_id = (
        f"{cfg.architecture}_{cfg.feature_group}_seq{cfg.sequence_length}_"
        f"h{cfg.hidden_size}_d{cfg.dropout}_{cfg.loss}"
    )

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
        history.append({"run_id": run_id, "epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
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
    for split, (split_x, split_y, split_meta) in splits.items():
        split_pred = predict(model, split_x, device)
        prediction = split_meta[["Date", "Ticker", "actual"]].copy()
        prediction["prediction"] = split_pred
        prediction["model"] = f"{cfg.architecture}_tuned"
        prediction["run_id"] = run_id
        prediction["feature_group"] = cfg.feature_group
        prediction["split"] = split
        prediction_rows.append(prediction)
        result_rows.append(
            {
                "model": f"{cfg.architecture}_tuned",
                "run_id": run_id,
                "feature_group": cfg.feature_group,
                "split": split,
                **regression_metrics(split_y, split_pred),
                "sequence_length": cfg.sequence_length,
                "hidden_size": cfg.hidden_size,
                "num_layers": cfg.num_layers,
                "dropout": cfg.dropout,
                "loss": cfg.loss,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val,
                "n_sequences": int(len(split_y)),
            }
        )
    return pd.DataFrame(result_rows), pd.DataFrame(history), pd.concat(prediction_rows, ignore_index=True)


def write_html(fig, filename: str) -> None:
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame, history: pd.DataFrame) -> None:
    test_results = results[results["split"].eq("test")].copy()
    fig = px.bar(
        test_results.sort_values("rmse"),
        x="run_id",
        y="rmse",
        color="model",
        title="Neural Tuning Sweep: Test RMSE",
        hover_data=["feature_group", "sequence_length", "hidden_size", "dropout", "best_epoch", "directional_accuracy"],
    )
    fig.update_layout(width=1250, height=650, xaxis_tickangle=-30)
    write_html(fig, "neural_tuning_rmse.html")

    best_ids = test_results.sort_values("rmse").head(6)["run_id"].tolist()
    plot_history = history[history["run_id"].isin(best_ids)].copy()
    long = plot_history.melt(
        id_vars=["run_id", "epoch"],
        value_vars=["train_loss", "validation_loss"],
        var_name="series",
        value_name="loss",
    )
    fig = px.line(
        long,
        x="epoch",
        y="loss",
        color="run_id",
        line_dash="series",
        title="Neural Tuning Sweep: Loss Curves for Best Runs",
    )
    fig.update_layout(width=1250, height=650)
    write_html(fig, "neural_tuning_loss_curves.html")

    fig_static, ax = plt.subplots(figsize=(12, 5))
    plot = test_results.sort_values("rmse")
    ax.bar(plot["run_id"], plot["rmse"])
    ax.set_title("Neural Tuning Sweep: Test RMSE")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=35)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "neural_tuning_rmse.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def main() -> None:
    args = parse_args()
    set_seed()
    ensure_output_dirs()
    device = choose_device(args.device)
    print(f"Using device: {device}")

    data = load_modeling_dataset()
    rows = []
    histories = []
    predictions = []
    configs = default_configs(args.full)
    for index, cfg in enumerate(configs, start=1):
        print(f"[{index}/{len(configs)}] {cfg}")
        result, history, prediction = train_config(cfg, data, device, max_epochs=args.epochs, patience=args.patience)
        rows.append(result)
        histories.append(history)
        predictions.append(prediction)
        test_row = result[result["split"].eq("test")].iloc[0]
        print(f"  test rmse={test_row['rmse']:.6f}, directional_accuracy={test_row['directional_accuracy']:.4f}")

    results = pd.concat(rows, ignore_index=True).sort_values(["split", "rmse"]).reset_index(drop=True)
    history = pd.concat(histories, ignore_index=True)
    predictions_df = pd.concat(predictions, ignore_index=True)
    results_path = config.TABLES_DIR / "neural_tuning_results.csv"
    history_path = config.TABLES_DIR / "neural_tuning_history.csv"
    predictions_path = config.PROCESSED_DIR / "neural_tuning_predictions.csv"
    results.to_csv(results_path, index=False)
    history.to_csv(history_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    save_plots(results, history)

    print("Neural tuning complete")
    print(f"Results: {results_path}")
    print(f"History: {history_path}")
    print(f"Predictions: {predictions_path}")
    print(
        results[results["split"].eq("test")][
            ["model", "run_id", "rmse", "mae", "r2", "directional_accuracy", "best_epoch"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
