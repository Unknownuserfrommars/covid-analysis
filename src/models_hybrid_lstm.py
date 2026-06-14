from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import torch
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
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


MODEL_GROUPS = ["C_price_market_covid", "D_all_features"]
SEQUENCE_LENGTH = 30
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
MAX_EPOCHS = 50
PATIENCE = 8


@dataclass
class GroupData:
    feature_group: str
    features: list[str]
    scaled: pd.DataFrame
    splits: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]]
    latest_features: dict[str, np.ndarray]


@dataclass
class BaseModelBundle:
    model: nn.Module
    history: pd.DataFrame
    predictions: dict[str, np.ndarray]
    embeddings: dict[str, np.ndarray]


class BaseLSTM(nn.Module):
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

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return out[:, -1, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.encode(x))).squeeze(-1)


class CNNLSTM(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_size, HIDDEN_SIZE, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Conv1d(HIDDEN_SIZE, HIDDEN_SIZE, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=HIDDEN_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(conv)
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


class AttentionLSTM(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.attention = nn.Linear(HIDDEN_SIZE, 1)
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        weights = torch.softmax(self.attention(out).squeeze(-1), dim=1)
        context = torch.sum(out * weights.unsqueeze(-1), dim=1)
        return self.head(self.dropout(context)).squeeze(-1)


class MixtureExpertsLSTM(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.normal = BaseLSTM(input_size)
        self.event = BaseLSTM(input_size)
        self.gate = nn.Sequential(
            nn.Linear(input_size, HIDDEN_SIZE // 2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_SIZE // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normal_pred = self.normal(x)
        event_pred = self.event(x)
        gate = self.gate(x[:, -1, :]).squeeze(-1)
        return gate * event_pred + (1.0 - gate) * normal_pred


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hybrid LSTM experiments sequentially.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    return parser.parse_args()


def prepare_group_data(raw: pd.DataFrame, feature_group: str) -> GroupData:
    features = FEATURE_GROUPS[feature_group]
    scaled = fit_train_scaler(raw, features)
    sequences = build_sequences(scaled, features, sequence_length=SEQUENCE_LENGTH)
    splits = split_arrays(sequences)
    latest = {}
    lookup = scaled[["Date", "Ticker", *features]].copy()
    for split, (_, _, meta) in splits.items():
        merged = meta[["Date", "Ticker"]].merge(lookup, on=["Date", "Ticker"], how="left")
        latest[split] = merged[features].to_numpy(dtype=np.float32)
    return GroupData(feature_group, features, scaled, splits, latest)


def train_torch_model(
    method: str,
    feature_group: str,
    model: nn.Module,
    group_data: GroupData,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> tuple[nn.Module, pd.DataFrame]:
    x_train, y_train, _ = group_data.splits["train"]
    x_val, y_val, _ = group_data.splits["validation"]
    train_loader = make_loader(x_train, y_train, shuffle=True, batch_size=BATCH_SIZE)
    val_loader = make_loader(x_val, y_val, shuffle=False, batch_size=BATCH_SIZE)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.HuberLoss(delta=0.03)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    patience_used = 0
    rows = []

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
        rows.append(
            {
                "method": method,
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
    history = pd.DataFrame(rows)
    history["best_epoch"] = best_epoch
    history["best_validation_loss"] = best_val
    return model, history


def predict_torch(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), shuffle=False, batch_size=BATCH_SIZE)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds).astype(float)


def encode_lstm(model: BaseLSTM, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), shuffle=False, batch_size=BATCH_SIZE)
    embeddings = []
    with torch.no_grad():
        for xb, _ in loader:
            embeddings.append(model.encode(xb.to(device)).cpu().numpy())
    return np.vstack(embeddings).astype(np.float32)


def add_result_rows(
    rows: list[dict[str, object]],
    predictions: list[pd.DataFrame],
    method: str,
    feature_group: str,
    group_data: GroupData,
    split_preds: dict[str, np.ndarray],
    extra: dict[str, object] | None = None,
) -> None:
    for split, pred in split_preds.items():
        _, y, meta = group_data.splits[split]
        row = {
            "model": method,
            "method": method,
            "feature_group": feature_group,
            "split": split,
            **regression_metrics(y, pred),
            "sequence_length": SEQUENCE_LENGTH,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "n_sequences": int(len(y)),
        }
        if extra:
            row.update(extra)
        rows.append(row)

        frame = meta[["Date", "Ticker", "actual"]].copy()
        frame["prediction"] = pred
        frame["model"] = method
        frame["method"] = method
        frame["feature_group"] = feature_group
        frame["split"] = split
        predictions.append(frame)


def tree_candidates() -> dict[str, object]:
    return {
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=180,
            learning_rate=0.025,
            max_depth=2,
            min_samples_leaf=30,
            subsample=0.8,
            random_state=42,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=500,
            max_depth=5,
            min_samples_leaf=25,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
    }


def fit_residual_boost(
    group_data: GroupData,
    base_predictions: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    x_train = group_data.latest_features["train"]
    y_train = group_data.splits["train"][1]
    train_residual = y_train - base_predictions["train"]
    y_val = group_data.splits["validation"][1]

    best_name = ""
    best_model = None
    best_rmse = float("inf")
    for name, model in tree_candidates().items():
        model.fit(x_train, train_residual)
        val_pred = base_predictions["validation"] + model.predict(group_data.latest_features["validation"])
        rmse = regression_metrics(y_val, val_pred)["rmse"]
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = model
    if best_model is None:
        raise RuntimeError("Residual booster selection failed.")

    preds = {
        split: base_predictions[split] + best_model.predict(group_data.latest_features[split])
        for split in ["train", "validation", "test"]
    }
    return preds, {"residual_model": best_name, "validation_rmse_for_selection": best_rmse}


def fit_embedding_tree(
    group_data: GroupData,
    embeddings: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    train_x = np.hstack([embeddings["train"], group_data.latest_features["train"]])
    val_x = np.hstack([embeddings["validation"], group_data.latest_features["validation"]])
    y_train = group_data.splits["train"][1]
    y_val = group_data.splits["validation"][1]

    best_name = ""
    best_model = None
    best_rmse = float("inf")
    for name, model in tree_candidates().items():
        model.fit(train_x, y_train)
        val_pred = model.predict(val_x)
        rmse = regression_metrics(y_val, val_pred)["rmse"]
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = model
    if best_model is None:
        raise RuntimeError("Embedding tree selection failed.")

    preds = {
        split: best_model.predict(np.hstack([embeddings[split], group_data.latest_features[split]]))
        for split in ["train", "validation", "test"]
    }
    return preds, {"embedding_tree_model": best_name, "validation_rmse_for_selection": best_rmse}


def train_base_lstm_bundle(
    group_data: GroupData,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> BaseModelBundle:
    model, history = train_torch_model(
        "base_lstm_for_hybrid",
        group_data.feature_group,
        BaseLSTM(input_size=len(group_data.features)),
        group_data,
        device,
        max_epochs,
        patience,
    )
    predictions = {}
    embeddings = {}
    assert isinstance(model, BaseLSTM)
    for split, (x, _, _) in group_data.splits.items():
        predictions[split] = predict_torch(model, x, device)
        embeddings[split] = encode_lstm(model, x, device)
    return BaseModelBundle(model, history, predictions, embeddings)


def train_direct_neural(
    method: str,
    model: nn.Module,
    group_data: GroupData,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, object]]:
    trained, history = train_torch_model(
        method,
        group_data.feature_group,
        model,
        group_data,
        device,
        max_epochs,
        patience,
    )
    preds = {
        split: predict_torch(trained, group_data.splits[split][0], device)
        for split in ["train", "validation", "test"]
    }
    best_epoch = int(history["best_epoch"].iloc[-1])
    best_val = float(history["best_validation_loss"].iloc[-1])
    return preds, history, {"best_epoch": best_epoch, "best_validation_loss": best_val}


def write_html(fig, filename: str) -> None:
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(results: pd.DataFrame, predictions: pd.DataFrame, history: pd.DataFrame) -> None:
    test = results[results["split"].eq("test")].copy()
    rows = [test[["model", "feature_group", "rmse"]]]
    for filename in [
        "baseline_model_results.csv",
        "lstm_results.csv",
        "gru_results.csv",
        "transformer_results.csv",
        "neural_tuning_results.csv",
        "tree_ensemble_results.csv",
    ]:
        path = config.TABLES_DIR / filename
        if path.exists():
            frame = pd.read_csv(path)
            if "split" in frame.columns:
                frame = frame[frame["split"].eq("test")]
            if {"model", "feature_group", "rmse"}.issubset(frame.columns):
                rows.insert(0, frame[["model", "feature_group", "rmse"]])
    compare = pd.concat(rows, ignore_index=True)
    fig = px.bar(
        compare,
        x="feature_group",
        y="rmse",
        color="model",
        barmode="group",
        title="Hybrid LSTM RMSE Compared With Prior Models",
    )
    fig.update_layout(width=1300, height=700)
    write_html(fig, "hybrid_lstm_rmse_comparison.html")

    fig = px.bar(
        test.sort_values("rmse"),
        x="model",
        y="rmse",
        color="feature_group",
        barmode="group",
        title="Hybrid LSTM Test RMSE",
        hover_data=["mae", "r2", "directional_accuracy"],
    )
    fig.update_layout(width=1150, height=650, xaxis_tickangle=-20)
    write_html(fig, "hybrid_lstm_rmse.html")

    best = test.sort_values(["rmse", "mae"]).head(1)
    if not best.empty:
        method = best.iloc[0]["model"]
        group = best.iloc[0]["feature_group"]
        plot_data = predictions[
            predictions["split"].eq("test")
            & predictions["model"].eq(method)
            & predictions["feature_group"].eq(group)
        ].sample(n=min(2500, len(predictions)), random_state=42)
        fig = px.scatter(
            plot_data,
            x="actual",
            y="prediction",
            color="Ticker",
            title=f"Hybrid Actual vs Predicted: {method} / {group}",
            opacity=0.55,
        )
        min_val = float(min(plot_data["actual"].min(), plot_data["prediction"].min()))
        max_val = float(max(plot_data["actual"].max(), plot_data["prediction"].max()))
        fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val, line={"color": "black"})
        fig.update_layout(width=850, height=750)
        write_html(fig, "hybrid_lstm_actual_vs_predicted.html")

    neural_history = history[history["method"].isin(["base_lstm_for_hybrid", "3_cnn_lstm", "4_attention_lstm", "5_mixture_experts_lstm"])]
    if not neural_history.empty:
        long = neural_history.melt(
            id_vars=["method", "feature_group", "epoch"],
            value_vars=["train_loss", "validation_loss"],
            var_name="series",
            value_name="loss",
        )
        fig = px.line(
            long,
            x="epoch",
            y="loss",
            color="method",
            line_dash="series",
            facet_col="feature_group",
            title="Hybrid LSTM Training Curves",
        )
        fig.update_yaxes(matches=None)
        fig.update_layout(width=1300, height=650)
        write_html(fig, "hybrid_lstm_loss_curves.html")

    pivot = test.pivot_table(index="model", columns="feature_group", values="rmse", aggfunc="min")
    fig_static, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Hybrid LSTM Test RMSE")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=25)
    fig_static.tight_layout()
    path = config.FIGURES_DIR / "hybrid_lstm_rmse.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}")


def main() -> None:
    args = parse_args()
    set_seed()
    ensure_output_dirs()
    device = choose_device(args.device)
    print(f"Using device: {device}")

    raw = load_modeling_dataset()
    group_data = {group: prepare_group_data(raw, group) for group in MODEL_GROUPS}
    result_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    history_rows: list[pd.DataFrame] = []
    base_models: dict[str, BaseModelBundle] = {}

    print("1/5 LSTM + residual boost")
    for group in MODEL_GROUPS:
        bundle = train_base_lstm_bundle(group_data[group], device, args.epochs, args.patience)
        base_models[group] = bundle
        history_rows.append(bundle.history)
        preds, extra = fit_residual_boost(group_data[group], bundle.predictions)
        add_result_rows(result_rows, prediction_rows, "1_lstm_residual_boost", group, group_data[group], preds, extra)
        print(f"  {group}: residual_model={extra['residual_model']}")

    print("2/5 LSTM embedding + tree")
    for group in MODEL_GROUPS:
        preds, extra = fit_embedding_tree(group_data[group], base_models[group].embeddings)
        add_result_rows(result_rows, prediction_rows, "2_lstm_embedding_tree", group, group_data[group], preds, extra)
        print(f"  {group}: embedding_tree_model={extra['embedding_tree_model']}")

    print("3/5 CNN-LSTM")
    for group in MODEL_GROUPS:
        preds, history, extra = train_direct_neural(
            "3_cnn_lstm",
            CNNLSTM(input_size=len(group_data[group].features)),
            group_data[group],
            device,
            args.epochs,
            args.patience,
        )
        history_rows.append(history)
        add_result_rows(result_rows, prediction_rows, "3_cnn_lstm", group, group_data[group], preds, extra)

    print("4/5 Attention LSTM")
    for group in MODEL_GROUPS:
        preds, history, extra = train_direct_neural(
            "4_attention_lstm",
            AttentionLSTM(input_size=len(group_data[group].features)),
            group_data[group],
            device,
            args.epochs,
            args.patience,
        )
        history_rows.append(history)
        add_result_rows(result_rows, prediction_rows, "4_attention_lstm", group, group_data[group], preds, extra)

    print("5/5 Mixture-of-experts LSTM")
    for group in MODEL_GROUPS:
        preds, history, extra = train_direct_neural(
            "5_mixture_experts_lstm",
            MixtureExpertsLSTM(input_size=len(group_data[group].features)),
            group_data[group],
            device,
            args.epochs,
            args.patience,
        )
        history_rows.append(history)
        add_result_rows(result_rows, prediction_rows, "5_mixture_experts_lstm", group, group_data[group], preds, extra)

    results = pd.DataFrame(result_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    history = pd.concat(history_rows, ignore_index=True)

    results_path = config.TABLES_DIR / "hybrid_lstm_results.csv"
    predictions_path = config.PROCESSED_DIR / "hybrid_lstm_predictions.csv"
    history_path = config.TABLES_DIR / "hybrid_lstm_training_history.csv"
    results.to_csv(results_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    history.to_csv(history_path, index=False)
    save_plots(results, predictions, history)

    print("Hybrid LSTM experiments complete")
    print(f"Results: {results_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Training history: {history_path}")
    print()
    print("Test metrics:")
    print(
        results[results["split"].eq("test")]
        .sort_values("rmse")
        [["model", "feature_group", "rmse", "mae", "r2", "directional_accuracy"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
