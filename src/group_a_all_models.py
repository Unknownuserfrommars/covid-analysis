from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .advanced_utils import choose_device
from .evaluation import metric_row
from .lookback_window_experiments import (
    BASELINE_MODELS,
    INTERACTIVE_DIR,
    ML_MODELS,
    LookbackGRU,
    LookbackLSTM,
    LookbackTransformer,
    build_window_data,
    load_data,
    run_naive_and_ml,
    set_seed,
    split_masks,
    train_scaled_data,
)
from .models_baseline import FEATURE_GROUPS
from .models_lstm import (
    BATCH_SIZE as RNN_BATCH_SIZE,
    DROPOUT as RNN_DROPOUT,
    LEARNING_RATE as RNN_LEARNING_RATE,
    MAX_EPOCHS as RNN_MAX_EPOCHS,
    PATIENCE as RNN_PATIENCE,
)
from .models_transformer import (
    D_MODEL,
    DROPOUT as TRANSFORMER_DROPOUT,
    LEARNING_RATE as TRANSFORMER_LEARNING_RATE,
    MAX_EPOCHS as TRANSFORMER_MAX_EPOCHS,
    N_HEADS,
    NUM_LAYERS as TRANSFORMER_NUM_LAYERS,
    PATIENCE as TRANSFORMER_PATIENCE,
)


SEED = 42
LOOKBACK = 10
FEATURE_GROUP = "A_price_only"
OUTPUT_PREFIX = "group_a_all_models"
NEURAL_MODELS = ["lstm", "gru", "transformer", "lstm_transformer", "gru_transformer"]
MODEL_ORDER = BASELINE_MODELS + ML_MODELS + NEURAL_MODELS


class RecurrentTransformer(nn.Module):
    def __init__(self, recurrent_type: str, input_size: int, sequence_length: int) -> None:
        super().__init__()
        recurrent = nn.LSTM if recurrent_type == "lstm" else nn.GRU
        self.recurrent = recurrent(
            input_size=input_size,
            hidden_size=D_MODEL,
            num_layers=1,
            batch_first=True,
        )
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
        recurrent_sequence, _ = self.recurrent(x)
        encoded = self.encoder(recurrent_sequence + self.position)
        return self.head(encoded[:, -1, :]).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all models on existing Group A price-only features.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--seeds", default="42,43,44,45,46")
    return parser.parse_args()


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def neural_settings(model_name: str) -> dict[str, object]:
    if model_name in {"lstm", "gru"}:
        return {
            "batch_size": RNN_BATCH_SIZE,
            "learning_rate": RNN_LEARNING_RATE,
            "max_epochs": RNN_MAX_EPOCHS,
            "patience": RNN_PATIENCE,
            "loss_name": "mse",
            "loss_fn": nn.MSELoss(),
            "optimizer": "adam",
            "weight_decay": 0.0,
        }
    return {
        "batch_size": RNN_BATCH_SIZE,
        "learning_rate": TRANSFORMER_LEARNING_RATE,
        "max_epochs": TRANSFORMER_MAX_EPOCHS,
        "patience": TRANSFORMER_PATIENCE,
        "loss_name": "huber",
        "loss_fn": nn.HuberLoss(delta=0.03),
        "optimizer": "adamw",
        "weight_decay": 1e-4,
    }


def build_neural_model(model_name: str, input_size: int) -> nn.Module:
    if model_name == "lstm":
        return LookbackLSTM(input_size)
    if model_name == "gru":
        return LookbackGRU(input_size)
    if model_name == "transformer":
        return LookbackTransformer(input_size, LOOKBACK)
    if model_name == "lstm_transformer":
        return RecurrentTransformer("lstm", input_size, LOOKBACK)
    if model_name == "gru_transformer":
        return RecurrentTransformer("gru", input_size, LOOKBACK)
    raise ValueError(f"Unknown neural model: {model_name}")


def predict(
    model: nn.Module,
    x: np.ndarray,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), batch_size, shuffle=False, seed=seed)
    predictions = []
    with torch.no_grad():
        for xb, _ in loader:
            predictions.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(predictions).astype(float)


def train_neural(
    model_name: str,
    seed: int,
    window_data,
    input_size: int,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    set_seed(seed)
    settings = neural_settings(model_name)
    masks = split_masks(window_data.meta)
    x_train = window_data.x_sequence[masks["train"]]
    y_train = window_data.y[masks["train"]]
    x_val = window_data.x_sequence[masks["validation"]]
    y_val = window_data.y[masks["validation"]]

    model = build_neural_model(model_name, input_size).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer_class = torch.optim.AdamW if settings["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    loss_fn = settings["loss_fn"]
    batch_size = int(settings["batch_size"])
    train_loader = make_loader(x_train, y_train, batch_size, shuffle=True, seed=seed)
    validation_loader = make_loader(x_val, y_val, batch_size, shuffle=False, seed=seed)

    best_state = None
    best_validation_loss = float("inf")
    best_epoch = 0
    patience_used = 0
    loss_rows: list[dict[str, object]] = []
    started = time.perf_counter()

    for epoch in range(1, int(settings["max_epochs"]) + 1):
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
        validation_losses = []
        with torch.no_grad():
            for xb, yb in validation_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                validation_losses.append(float(loss_fn(model(xb), yb).item()))

        train_loss = float(np.mean(train_losses))
        validation_loss = float(np.mean(validation_losses))
        loss_rows.append(
            {
                "model": model_name,
                "seed": seed,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_validation_loss - 1e-7:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_used = 0
        else:
            patience_used += 1
            if patience_used >= int(settings["patience"]):
                break

    runtime_seconds = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)

    common = {
        "seed": seed,
        "model_family": "hybrid" if "_transformer" in model_name else "neural",
        "parameter_count": parameter_count,
        "runtime_seconds": runtime_seconds,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "loss": settings["loss_name"],
        "lookback": LOOKBACK,
    }
    result_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    for split, mask in masks.items():
        actual = window_data.y[mask]
        predicted = predict(model, window_data.x_sequence[mask], batch_size, device, seed)
        row = metric_row(model_name, FEATURE_GROUP, split, actual, predicted, common)
        row["n_sequences"] = int(mask.sum())
        result_rows.append(row)

        meta = window_data.meta.loc[mask, ["Date", "Ticker", "actual"]].copy()
        meta["prediction"] = predicted
        meta["model"] = model_name
        meta["seed"] = seed
        meta["feature_group"] = FEATURE_GROUP
        meta["lookback"] = LOOKBACK
        meta["split"] = split
        prediction_rows.append(meta)

    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(loss_rows)


def build_summary(results: pd.DataFrame) -> pd.DataFrame:
    test = results[results["split"].eq("test")].copy()
    naive_zero_rmse = float(test[test["model"].eq("naive_zero")]["rmse"].iloc[0])
    rows = []
    for model_name in MODEL_ORDER:
        one = test[test["model"].eq(model_name)]
        if one.empty:
            continue
        neural = model_name in NEURAL_MODELS
        rows.append(
            {
                "model": model_name,
                "model_family": (
                    "naive"
                    if model_name in BASELINE_MODELS
                    else "ml"
                    if model_name in ML_MODELS
                    else "hybrid"
                    if "_transformer" in model_name
                    else "neural"
                ),
                "seed_count": int(one["seed"].nunique()) if neural else 1,
                "rmse_mean": float(one["rmse"].mean()),
                "rmse_std": float(one["rmse"].std(ddof=1)) if len(one) > 1 else 0.0,
                "rmse_median": float(one["rmse"].median()),
                "rmse_min": float(one["rmse"].min()),
                "rmse_max": float(one["rmse"].max()),
                "mae_mean": float(one["mae"].mean()),
                "r2_mean": float(one["r2"].mean()),
                "directional_accuracy_mean": float(one["directional_accuracy"].mean()),
                "naive_zero_rmse": naive_zero_rmse,
                "rmse_delta_vs_naive_zero": float(one["rmse"].mean() - naive_zero_rmse),
                "seed_win_rate_vs_naive": float((one["rmse"] < naive_zero_rmse).mean()),
                "parameter_count": (
                    int(one["parameter_count"].dropna().iloc[0])
                    if "parameter_count" in one and not one["parameter_count"].dropna().empty
                    else np.nan
                ),
                "runtime_seconds_mean": (
                    float(one["runtime_seconds"].mean())
                    if "runtime_seconds" in one
                    else np.nan
                ),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["rmse_mean", "mae_mean"]).reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return summary


def save_plots(summary: pd.DataFrame, results: pd.DataFrame, losses: pd.DataFrame) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    naive_rmse = float(summary[summary["model"].eq("naive_zero")]["rmse_mean"].iloc[0])

    fig = px.bar(
        summary,
        x="model",
        y="rmse_mean",
        error_y="rmse_std",
        color="model_family",
        title="Group A, 10-Day Window: Test RMSE Across All Models",
        hover_data=[
            "rmse_median",
            "rmse_min",
            "rmse_max",
            "rmse_delta_vs_naive_zero",
            "seed_win_rate_vs_naive",
            "parameter_count",
        ],
    )
    fig.add_hline(y=naive_rmse, line_color="black", line_dash="dash")
    fig.update_xaxes(tickangle=35)
    fig.update_layout(width=1350, height=700)
    path = INTERACTIVE_DIR / f"{OUTPUT_PREFIX}_test_rmse.html"
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}", flush=True)

    fig = px.bar(
        summary,
        x="model",
        y="rmse_delta_vs_naive_zero",
        color="model_family",
        title="Group A Test RMSE Delta vs Naive Zero",
        hover_data=["rmse_mean", "rmse_std", "seed_win_rate_vs_naive"],
    )
    fig.add_hline(y=0.0, line_color="black")
    fig.update_xaxes(tickangle=35)
    fig.update_layout(width=1350, height=650)
    path = INTERACTIVE_DIR / f"{OUTPUT_PREFIX}_delta_vs_naive.html"
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}", flush=True)

    neural_test = results[results["split"].eq("test") & results["model"].isin(NEURAL_MODELS)].copy()
    fig = px.box(
        neural_test,
        x="model",
        y="rmse",
        color="model",
        points="all",
        title="Group A Neural and Hybrid RMSE Across Seeds",
        hover_data=["seed", "best_epoch", "parameter_count"],
    )
    fig.add_hline(y=naive_rmse, line_color="black", line_dash="dash")
    fig.update_layout(width=1100, height=650, showlegend=False)
    path = INTERACTIVE_DIR / f"{OUTPUT_PREFIX}_neural_seed_distribution.html"
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}", flush=True)

    long = losses.melt(
        id_vars=["model", "seed", "epoch"],
        value_vars=["train_loss", "validation_loss"],
        var_name="series",
        value_name="loss",
    )
    fig = px.line(
        long,
        x="epoch",
        y="loss",
        color="seed",
        line_dash="series",
        facet_col="model",
        facet_col_wrap=2,
        title="Group A Neural Training and Validation Loss",
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1350, height=900)
    path = INTERACTIVE_DIR / f"{OUTPUT_PREFIX}_loss_curves.html"
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}", flush=True)

    fig_static, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(summary))
    colors = summary["model_family"].map(
        {"naive": "#555555", "ml": "#2a6fbb", "neural": "#2ca02c", "hybrid": "#d97706"}
    )
    ax.bar(x, summary["rmse_mean"], yerr=summary["rmse_std"], capsize=3, color=colors)
    ax.axhline(naive_rmse, color="black", linestyle="--", linewidth=1.2, label="naive zero")
    ax.set_xticks(x, summary["model"], rotation=35, ha="right")
    lower = min(naive_rmse, float((summary["rmse_mean"] - summary["rmse_std"]).min()))
    upper = float((summary["rmse_mean"] + summary["rmse_std"]).max())
    ax.set_ylim(max(0.0, lower - 0.002), upper + 0.003)
    ax.set_title("Group A, 10-Day Window: Test RMSE Across All Models")
    ax.set_ylabel("RMSE")
    ax.legend()
    fig_static.tight_layout()
    path = config.FIGURES_DIR / f"{OUTPUT_PREFIX}_test_rmse.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}", flush=True)


def write_summary(summary: pd.DataFrame) -> None:
    best = summary.iloc[0]
    lines = [
        "# Group A All-Model Comparison",
        "",
        "This experiment uses the existing engineered `A_price_only` feature group with a 10-trading-day input window. It does not use raw OHLCV levels as a replacement feature definition.",
        "",
        "Neural and hybrid models are summarized across seeds 42-46. Deterministic models are fitted once. Recurrent-to-Transformer hybrids pass the full recurrent output sequence into the Transformer encoder.",
        "",
        "| Rank | Model | Family | Seeds | Mean RMSE | RMSE SD | Median RMSE | Delta vs naive zero | Win rate vs naive | Parameters |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        parameters = "" if pd.isna(row["parameter_count"]) else str(int(row["parameter_count"]))
        lines.append(
            f"| {int(row['rank'])} | {row['model']} | {row['model_family']} | {int(row['seed_count'])} | "
            f"{row['rmse_mean']:.6f} | {row['rmse_std']:.6f} | {row['rmse_median']:.6f} | "
            f"{row['rmse_delta_vs_naive_zero']:.6f} | {row['seed_win_rate_vs_naive']:.2f} | {parameters} |"
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"Best mean test RMSE: `{best['rmse_mean']:.6f}` from `{best['model']}`.",
            "",
        ]
    )
    if best["model"] == "naive_zero":
        lines.append("Naive zero remains the best model on mean test RMSE. The recurrent-to-Transformer hybrids do not create a robust forecasting improvement for Group A.")
    else:
        lines.append("At least one model improves on naive zero in mean test RMSE, but the size and seed stability of the gain must be reported before interpretation.")
    lines.extend(
        [
            "",
            "Generated outputs:",
            "",
            f"- `outputs/tables/{OUTPUT_PREFIX}_results.csv`",
            f"- `outputs/tables/{OUTPUT_PREFIX}_summary.csv`",
            f"- `outputs/tables/{OUTPUT_PREFIX}_training_history.csv`",
            f"- `data/processed/{OUTPUT_PREFIX}_predictions.csv`",
            f"- `outputs/figures/interactive/{OUTPUT_PREFIX}_test_rmse.html`",
            f"- `outputs/figures/interactive/{OUTPUT_PREFIX}_delta_vs_naive.html`",
            f"- `outputs/figures/interactive/{OUTPUT_PREFIX}_neural_seed_distribution.html`",
            f"- `outputs/figures/interactive/{OUTPUT_PREFIX}_loss_curves.html`",
            f"- `outputs/figures/{OUTPUT_PREFIX}_test_rmse.png`",
            "",
        ]
    )
    path = config.ROOT / "paper" / f"{OUTPUT_PREFIX}_results.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}", flush=True)


def main() -> None:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    device = choose_device(args.device)
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    features = FEATURE_GROUPS[FEATURE_GROUP]
    data = load_data()
    raw_windows = build_window_data(data, features, LOOKBACK)
    scaled_windows = build_window_data(train_scaled_data(data, features), features, LOOKBACK)

    print(f"Using device: {device}", flush=True)
    print(f"Feature group: {FEATURE_GROUP} ({len(features)} features)", flush=True)
    print(f"Lookback: {LOOKBACK}", flush=True)
    print(f"Neural seeds: {seeds}", flush=True)

    deterministic_results, deterministic_predictions = run_naive_and_ml(
        raw_windows,
        FEATURE_GROUP,
        LOOKBACK,
        set(BASELINE_MODELS + ML_MODELS),
    )
    deterministic_results["seed"] = np.nan
    deterministic_results["model_family"] = deterministic_results["model"].map(
        lambda value: "naive" if value in BASELINE_MODELS else "ml"
    )

    result_frames = [deterministic_results]
    prediction_frames = [deterministic_predictions]
    loss_frames = []
    total = len(NEURAL_MODELS) * len(seeds)
    run_number = 0
    for model_name in NEURAL_MODELS:
        for seed in seeds:
            run_number += 1
            print(f"[{run_number}/{total}] {model_name} / seed={seed}", flush=True)
            results, predictions, losses = train_neural(
                model_name,
                seed,
                scaled_windows,
                len(features),
                device,
            )
            result_frames.append(results)
            prediction_frames.append(predictions)
            loss_frames.append(losses)
            test_row = results[results["split"].eq("test")].iloc[0]
            print(
                f"    test rmse={test_row['rmse']:.6f}, best_epoch={int(test_row['best_epoch'])}, "
                f"parameters={int(test_row['parameter_count'])}",
                flush=True,
            )
            pd.concat(result_frames, ignore_index=True).to_csv(
                config.TABLES_DIR / f"{OUTPUT_PREFIX}_results_checkpoint.csv", index=False
            )
            pd.concat(loss_frames, ignore_index=True).to_csv(
                config.TABLES_DIR / f"{OUTPUT_PREFIX}_training_history_checkpoint.csv", index=False
            )

    results = pd.concat(result_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    losses = pd.concat(loss_frames, ignore_index=True)
    summary = build_summary(results)

    results.to_csv(config.TABLES_DIR / f"{OUTPUT_PREFIX}_results.csv", index=False)
    summary.to_csv(config.TABLES_DIR / f"{OUTPUT_PREFIX}_summary.csv", index=False)
    losses.to_csv(config.TABLES_DIR / f"{OUTPUT_PREFIX}_training_history.csv", index=False)
    predictions.to_csv(config.PROCESSED_DIR / f"{OUTPUT_PREFIX}_predictions.csv", index=False)
    save_plots(summary, results, losses)
    write_summary(summary)

    print("Group A all-model comparison complete", flush=True)
    print(
        summary[
            [
                "rank",
                "model",
                "model_family",
                "seed_count",
                "rmse_mean",
                "rmse_std",
                "rmse_delta_vs_naive_zero",
                "seed_win_rate_vs_naive",
            ]
        ]
        .round(6)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
