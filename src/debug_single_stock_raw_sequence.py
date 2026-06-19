from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .debug_single_stock_raw_price import RAW_FEATURES, TARGET, load_raw_stock
from .evaluation import metric_row


SEED = 42
DEFAULT_SEQUENCE_LENGTH = 30
DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_LAYERS = 2
DEFAULT_DROPOUT = 0.3
DEFAULT_BATCH_SIZE = 128
DEFAULT_MAX_EPOCHS = 80
DEFAULT_PATIENCE = 10
DEFAULT_LEARNING_RATE = 1e-3
FEATURE_GROUP = "raw_ohlcv_single_stock_sequence"
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


@dataclass
class SequenceData:
    x: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame


class RawLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


class RawGRU(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Debug one-stock LSTM/GRU prediction using only raw OHLCV sequences."
    )
    parser.add_argument("--ticker", default="PFE", help="Single stock ticker to evaluate. Default: PFE.")
    parser.add_argument("--horizon", type=int, default=5, help="Future return horizon in trading days. Default: 5.")
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=DEFAULT_SEQUENCE_LENGTH,
        help="Number of past trading days in each sequence. Default: 30.",
    )
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Training device. Default: cpu for reproducible small debug runs.",
    )
    return parser.parse_args()


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def scale_raw_features(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    for feature in RAW_FEATURES:
        out[feature] = out[feature].astype("float64")
    scaler = StandardScaler()
    train_mask = out["split"].eq("train")
    scaler.fit(out.loc[train_mask, RAW_FEATURES])
    out.loc[:, RAW_FEATURES] = scaler.transform(out[RAW_FEATURES])
    return out


def build_sequences(data: pd.DataFrame, sequence_length: int) -> SequenceData:
    one = data.sort_values("Date").reset_index(drop=True)
    feature_values = one[RAW_FEATURES].to_numpy(dtype=np.float32)
    targets = one[TARGET].to_numpy(dtype=np.float32)

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    meta_rows: list[dict[str, object]] = []

    for end_idx in range(sequence_length - 1, len(one)):
        sequence = feature_values[end_idx - sequence_length + 1 : end_idx + 1]
        target = targets[end_idx]
        if np.isnan(sequence).any() or np.isnan(target):
            continue
        x_rows.append(sequence)
        y_rows.append(float(target))
        meta_rows.append(
            {
                "Date": one.loc[end_idx, "Date"],
                "Ticker": one.loc[end_idx, "Ticker"],
                "split": one.loc[end_idx, "split"],
                "actual": float(target),
            }
        )

    if not x_rows:
        raise RuntimeError("No raw OHLCV sequences were created.")

    return SequenceData(
        x=np.stack(x_rows).astype(np.float32),
        y=np.asarray(y_rows, dtype=np.float32),
        meta=pd.DataFrame(meta_rows),
    )


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(SEED)
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def predict(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), batch_size=batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds).astype(float)


def build_model(model_name: str, input_size: int, args: argparse.Namespace) -> nn.Module:
    if model_name == "lstm":
        return RawLSTM(input_size, args.hidden_size, args.num_layers, args.dropout)
    if model_name == "gru":
        return RawGRU(input_size, args.hidden_size, args.num_layers, args.dropout)
    raise ValueError(f"Unknown sequence model: {model_name}")


def train_sequence_model(
    model_name: str,
    sequences: SequenceData,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    masks = {split: sequences.meta["split"].eq(split).to_numpy() for split in ["train", "validation", "test"]}
    x_train, y_train = sequences.x[masks["train"]], sequences.y[masks["train"]]
    x_val, y_val = sequences.x[masks["validation"]], sequences.y[masks["validation"]]

    model = build_model(model_name, len(RAW_FEATURES), args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()
    train_loader = make_loader(x_train, y_train, batch_size=args.batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size=args.batch_size, shuffle=False)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    patience_used = 0
    loss_rows = []

    for epoch in range(1, args.max_epochs + 1):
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
        validation_loss = float(np.mean(val_losses))
        loss_rows.append(
            {
                "model": model_name,
                "feature_group": FEATURE_GROUP,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )

        if validation_loss < best_val - 1e-7:
            best_val = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_used = 0
        else:
            patience_used += 1
            if patience_used >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    result_rows = []
    prediction_rows = []
    for split, mask in masks.items():
        split_x = sequences.x[mask]
        split_y = sequences.y[mask]
        y_pred = predict(model, split_x, batch_size=args.batch_size, device=device)
        result_rows.append(
            metric_row(
                model_name,
                FEATURE_GROUP,
                split,
                split_y,
                y_pred,
                {
                    "sequence_length": args.sequence_length,
                    "hidden_size": args.hidden_size,
                    "num_layers": args.num_layers,
                    "dropout": args.dropout,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_val,
                    "n_sequences": int(len(split_y)),
                },
            )
        )

        split_meta = sequences.meta.loc[mask, ["Date", "Ticker", "actual"]].copy()
        split_meta["prediction"] = y_pred
        split_meta["model"] = model_name
        split_meta["feature_group"] = FEATURE_GROUP
        split_meta["split"] = split
        prediction_rows.append(split_meta)

    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(loss_rows)


def sequence_naive_results(sequences: SequenceData, sequence_length: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_mask = sequences.meta["split"].eq("train").to_numpy()
    train_mean = float(sequences.y[train_mask].mean())
    naive_values = {
        "sequence_naive_zero": 0.0,
        "sequence_naive_train_mean": train_mean,
    }
    result_rows = []
    prediction_rows = []

    for model_name, value in naive_values.items():
        for split in ["train", "validation", "test"]:
            mask = sequences.meta["split"].eq(split).to_numpy()
            split_y = sequences.y[mask]
            y_pred = np.full(len(split_y), value, dtype=float)
            result_rows.append(
                metric_row(
                    model_name,
                    FEATURE_GROUP,
                    split,
                    split_y,
                    y_pred,
                    {"sequence_length": sequence_length, "n_sequences": int(len(split_y))},
                )
            )
            split_meta = sequences.meta.loc[mask, ["Date", "Ticker", "actual"]].copy()
            split_meta["prediction"] = y_pred
            split_meta["model"] = model_name
            split_meta["feature_group"] = FEATURE_GROUP
            split_meta["split"] = split
            prediction_rows.append(split_meta)

    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True)


def write_html(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame, predictions: pd.DataFrame, losses: pd.DataFrame, ticker: str) -> None:
    test = results[results["split"].eq("test")].copy()

    fig = px.bar(
        test.sort_values("rmse"),
        x="model",
        y="rmse",
        color="model",
        title=f"{ticker}: Raw OHLCV Sequence Models, Test RMSE",
        hover_data=["mae", "r2", "directional_accuracy", "n_sequences"],
    )
    fig.update_layout(width=950, height=550, showlegend=False)
    write_html(fig, f"debug_single_stock_raw_sequence_rmse_{ticker}.html")

    fig_static, ax = plt.subplots(figsize=(8, 4.5))
    plot_data = test.sort_values("rmse")
    ax.bar(plot_data["model"], plot_data["rmse"], color="#6F7F3F")
    ax.set_title(f"{ticker}: Raw OHLCV Sequence Models, Test RMSE")
    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=25)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / f"debug_single_stock_raw_sequence_rmse_{ticker}.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")

    neural = predictions[predictions["model"].isin(["lstm", "gru"]) & predictions["split"].eq("test")].copy()
    fig = px.scatter(
        neural,
        x="actual",
        y="prediction",
        color="model",
        title=f"{ticker}: Raw OHLCV LSTM/GRU Actual vs Predicted",
        hover_data=["Date"],
        opacity=0.65,
    )
    min_val = float(min(neural["actual"].min(), neural["prediction"].min()))
    max_val = float(max(neural["actual"].max(), neural["prediction"].max()))
    fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val, line={"color": "black"})
    fig.update_layout(width=800, height=700)
    write_html(fig, f"debug_single_stock_raw_sequence_actual_vs_predicted_{ticker}.html")

    long_losses = losses.melt(
        id_vars=["model", "feature_group", "epoch"],
        value_vars=["train_loss", "validation_loss"],
        var_name="series",
        value_name="loss",
    )
    fig = px.line(
        long_losses,
        x="epoch",
        y="loss",
        color="series",
        facet_col="model",
        title=f"{ticker}: Raw OHLCV LSTM/GRU Train and Validation Loss",
        markers=True,
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1100, height=520)
    write_html(fig, f"debug_single_stock_raw_sequence_loss_{ticker}.html")


def save_combined_plot(results: pd.DataFrame, ticker: str) -> None:
    baseline_path = config.TABLES_DIR / f"debug_single_stock_raw_price_results_{ticker}.csv"
    rows = [results[results["split"].eq("test")][["model", "feature_group", "rmse", "mae", "directional_accuracy"]]]
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        rows.insert(0, baseline[baseline["split"].eq("test")][["model", "feature_group", "rmse", "mae", "directional_accuracy"]])

    combined = pd.concat(rows, ignore_index=True)
    combined_path = config.TABLES_DIR / f"debug_single_stock_raw_all_model_results_{ticker}.csv"
    combined.to_csv(combined_path, index=False)
    print(f"Wrote {combined_path}")

    fig = px.bar(
        combined.sort_values("rmse"),
        x="model",
        y="rmse",
        color="feature_group",
        title=f"{ticker}: Raw OHLCV Debug, All Test RMSE Results",
        hover_data=["mae", "directional_accuracy"],
    )
    fig.update_layout(width=1100, height=600)
    write_html(fig, f"debug_single_stock_raw_all_model_rmse_{ticker}.html")


def main() -> None:
    args = parse_args()
    ticker = args.ticker.upper()
    set_seed(SEED)
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    print(f"Using device: {device}")

    raw = load_raw_stock(ticker, args.horizon)
    scaled = scale_raw_features(raw)
    sequences = build_sequences(scaled, args.sequence_length)
    print("Raw OHLCV inputs only:", RAW_FEATURES)
    print("Date and Ticker are row identifiers, not model features.")
    print("Sequences by split:")
    print(sequences.meta["split"].value_counts().reindex(["train", "validation", "test"]).to_string())

    naive_results, naive_predictions = sequence_naive_results(sequences, args.sequence_length)
    results = [naive_results]
    predictions = [naive_predictions]
    losses = []

    for model_name in ["lstm", "gru"]:
        print(f"Training {model_name.upper()} for {ticker}")
        model_results, model_predictions, model_losses = train_sequence_model(model_name, sequences, args, device)
        results.append(model_results)
        predictions.append(model_predictions)
        losses.append(model_losses)
        test_row = model_results[model_results["split"].eq("test")].iloc[0]
        print(
            f"  test rmse={test_row['rmse']:.6f}, "
            f"directional_accuracy={test_row['directional_accuracy']:.4f}, "
            f"best_epoch={int(test_row['best_epoch'])}"
        )

    results_df = pd.concat(results, ignore_index=True)
    predictions_df = pd.concat(predictions, ignore_index=True)
    losses_df = pd.concat(losses, ignore_index=True)

    results_path = config.TABLES_DIR / f"debug_single_stock_raw_sequence_results_{ticker}.csv"
    predictions_path = config.PROCESSED_DIR / f"debug_single_stock_raw_sequence_predictions_{ticker}.csv"
    losses_path = config.TABLES_DIR / f"debug_single_stock_raw_sequence_training_history_{ticker}.csv"

    results_df.to_csv(results_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    losses_df.to_csv(losses_path, index=False)
    save_plots(results_df, predictions_df, losses_df, ticker)
    save_combined_plot(results_df, ticker)

    print("Single-stock raw sequence experiment complete")
    print(f"Ticker: {ticker}")
    print(f"Results: {results_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Training history: {losses_path}")
    print()
    print("Test metrics:")
    print(
        results_df[results_df["split"].eq("test")]
        .sort_values("rmse")
        [["model", "rmse", "mae", "r2", "directional_accuracy", "best_epoch"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
