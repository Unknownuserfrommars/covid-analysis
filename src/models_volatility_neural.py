"""Neural robustness leg for the volatility target (design v2 diagram, section 3).

LSTM / GRU / Transformer sequence models trained on the SAME log forward
realized-vol target, feature groups, splits, and evaluation as the primary
volatility models. This answers "does a high-capacity sequence model change the
conclusion?" *inside* the same harness rather than as a separate study:

  * If neural also beats HAR on volatility  -> the COVID/vol signal is real
    across model classes (strengthens H2), not a linear/HAR functional-form
    artifact.

Multi-seed (42-46) with mean +/- sd reporting. Reuses src.advanced_utils for
scaling + sequence construction (its build_sequences already accepts a custom
target column).

Run:
    python -m src.models_volatility_neural --device cuda
    python -m src.models_volatility_neural --device cuda --split-scheme in_shock
    python -m src.models_volatility_neural --models lstm gru --seeds 42 43
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config
from .advanced_utils import (
    build_sequences,
    choose_device,
    fit_train_scaler,
    make_loader,
    set_seed,
)
from .evaluation import regression_metrics
from .feature_engineering import LOG_VOL_TARGET, VOL_TARGET, VOL_VAR_TARGET
from .models_volatility import (
    VOL_FEATURE_GROUPS,
    apply_split_scheme,
    load_modeling_dataset,
    prepare_vol_frame,
)


SEQUENCE_LENGTH = 30
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.3
D_MODEL = 64
N_HEADS = 4
MAX_EPOCHS = 80
PATIENCE = 10
LEARNING_RATE = 1e-3
DEFAULT_SEEDS = [42, 43, 44, 45, 46]


class VolLSTM(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, HIDDEN_SIZE, NUM_LAYERS, dropout=DROPOUT if NUM_LAYERS > 1 else 0.0, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


class VolGRU(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size, HIDDEN_SIZE, NUM_LAYERS, dropout=DROPOUT if NUM_LAYERS > 1 else 0.0, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


class VolTransformer(nn.Module):
    def __init__(self, input_size: int, sequence_length: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, D_MODEL)
        self.position = nn.Parameter(torch.zeros(1, sequence_length, D_MODEL))
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=D_MODEL * 4,
            dropout=DROPOUT, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=NUM_LAYERS)
        self.head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Dropout(DROPOUT), nn.Linear(D_MODEL, 1))

    def forward(self, x):
        hidden = self.input_projection(x) + self.position
        pooled = self.encoder(hidden)[:, -1, :]
        return self.head(pooled).squeeze(-1)


MODEL_BUILDERS = {
    "lstm": lambda n_features: VolLSTM(n_features),
    "gru": lambda n_features: VolGRU(n_features),
    "transformer": lambda n_features: VolTransformer(n_features, SEQUENCE_LENGTH),
}


def _predict(model, x, device):
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), shuffle=False)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds).astype(float)


def train_one(model_name, feature_group, features, data, device, seed):
    set_seed(seed)
    scaled = fit_train_scaler(data, features)
    # Clip standardized features to +/- 5 sigma. Some COVID features are ~constant
    # in the pre-2020 train window (tiny train std) but large later, so their
    # scaled test values land hundreds of sigma out and the unbounded input
    # projection extrapolates to absurd forecasts. Clipping bounds that without
    # changing in-distribution values. Mirrors the guard in models_volatility.
    for feature in features:
        scaled[feature] = scaled[feature].clip(-5.0, 5.0)
    sequences = build_sequences(scaled, features, SEQUENCE_LENGTH, target_col=LOG_VOL_TARGET)

    masks = {s: sequences.meta["split"].eq(s).to_numpy() for s in ["train", "validation", "test"]}
    x_tr, y_tr = sequences.x[masks["train"]], sequences.y[masks["train"]]
    x_val, y_val = sequences.x[masks["validation"]], sequences.y[masks["validation"]]

    model = MODEL_BUILDERS[model_name](len(features)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    train_loader = make_loader(x_tr, y_tr, shuffle=True)
    val_loader = make_loader(x_val, y_val, shuffle=False)

    best_state, best_val, best_epoch, patience_used = None, float("inf"), 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(np.mean([float(loss_fn(model(xb.to(device)), yb.to(device)).item()) for xb, yb in val_loader]))
        if val_loss < best_val - 1e-7:
            best_val, best_epoch = val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_used = 0
        else:
            patience_used += 1
            if patience_used >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    result_rows, prediction_rows = [], []
    for split, mask in masks.items():
        log_pred = _predict(model, sequences.x[mask], device)
        y_true_log = sequences.y[mask]
        meta = sequences.meta.loc[mask, ["Date", "Ticker", "actual"]].copy()
        pred_vol = np.exp(log_pred)
        pf = pd.DataFrame(
            {
                "Date": meta["Date"].to_numpy(),
                "Ticker": meta["Ticker"].to_numpy(),
                "actual": y_true_log,
                "prediction": log_pred,
                "pred_vol": pred_vol,
                "pred_var": pred_vol ** 2,
                "model": model_name,
                "feature_group": feature_group,
                "split": split,
                "seed": seed,
            }
        )
        prediction_rows.append(pf)
        result_rows.append(
            {
                "model": model_name,
                "feature_group": feature_group,
                "split": split,
                "seed": seed,
                **regression_metrics(y_true_log, log_pred),
                "best_epoch": best_epoch,
                "n_sequences": int(len(y_true_log)),
            }
        )
    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True)


def _attach_actual_vol(predictions: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Join realized vol/variance levels onto the sequence predictions so the
    forecast-eval variance metrics (QLIKE) can be computed downstream."""
    levels = frame[["Date", "Ticker", VOL_TARGET, VOL_VAR_TARGET]].rename(
        columns={VOL_TARGET: "actual_vol", VOL_VAR_TARGET: "actual_var"}
    )
    return predictions.merge(levels, on=["Date", "Ticker"], how="left")


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural robustness leg for the volatility target.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--models", nargs="+", default=["lstm", "gru", "transformer"], choices=list(MODEL_BUILDERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--split-scheme", default="default", choices=["default", "in_shock"])
    args = parser.parse_args()

    config.ensure_directories()
    device = choose_device(args.device)
    print(f"Using device: {device}")

    data = apply_split_scheme(load_modeling_dataset(), args.split_scheme)
    frame = prepare_vol_frame(data)
    suffix = "" if args.split_scheme == "default" else f"_{args.split_scheme}"
    print(f"Neural vol leg [{args.split_scheme}]: {len(frame)} rows; models={args.models}; seeds={args.seeds}")

    all_results, all_predictions = [], []
    for model_name in args.models:
        for feature_group, features in VOL_FEATURE_GROUPS.items():
            for seed in args.seeds:
                res, pred = train_one(model_name, feature_group, features, frame, device, seed)
                all_results.append(res)
                all_predictions.append(pred)
                t = res[res["split"].eq("test")].iloc[0]
                print(f"  {model_name:11s} {feature_group:22s} seed={seed} test_rmse={t['rmse']:.5f} r2={t['r2']:.4f}")

    results = pd.concat(all_results, ignore_index=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions = _attach_actual_vol(predictions, frame)
    results["split_scheme"] = args.split_scheme
    predictions["split_scheme"] = args.split_scheme

    # Aggregate across seeds (mean +/- sd) for the results table.
    agg = (
        results.groupby(["model", "feature_group", "split"], as_index=False)
        .agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
             r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
             mae_mean=("mae", "mean"), n_seeds=("seed", "nunique"))
    )

    results_path = config.TABLES_DIR / f"volatility_neural_results{suffix}.csv"
    agg_path = config.TABLES_DIR / f"volatility_neural_results_agg{suffix}.csv"
    predictions_path = config.PROCESSED_DIR / f"volatility_neural_predictions{suffix}.csv"
    results.to_csv(results_path, index=False)
    agg.to_csv(agg_path, index=False)
    predictions.to_csv(predictions_path, index=False)

    print("\nSeed-averaged test metrics (log-vol space):")
    print(agg[agg["split"].eq("test")][["model", "feature_group", "rmse_mean", "rmse_sd", "r2_mean"]].round(5).to_string(index=False))
    print(f"\nResults: {results_path}\nAggregate: {agg_path}\nPredictions: {predictions_path}")


if __name__ == "__main__":
    main()
