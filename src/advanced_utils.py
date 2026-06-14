from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .models_baseline import TARGET


SEED = 42
BATCH_SIZE = 256
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


@dataclass
class SequenceData:
    x: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(requested: str = "cpu") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def load_modeling_dataset() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    return pd.read_csv(path, parse_dates=["Date"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)


def fit_train_scaler(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    missing = [feature for feature in features if feature not in data.columns]
    if missing:
        raise KeyError(f"Missing features: {missing}")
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


def build_sequences(
    data: pd.DataFrame,
    features: list[str],
    sequence_length: int,
    target_col: str = TARGET,
) -> SequenceData:
    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    meta_rows: list[dict[str, object]] = []
    for ticker, ticker_data in data.groupby("Ticker", sort=True):
        one = ticker_data.sort_values("Date").reset_index(drop=True)
        feature_values = one[features].to_numpy(dtype=np.float32)
        targets = one[target_col].to_numpy(dtype=np.float32)
        for end_idx in range(sequence_length - 1, len(one)):
            sequence = feature_values[end_idx - sequence_length + 1 : end_idx + 1]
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
        raise RuntimeError("No sequences were created.")
    return SequenceData(
        x=np.stack(x_rows).astype(np.float32),
        y=np.asarray(y_rows, dtype=np.float32),
        meta=pd.DataFrame(meta_rows),
    )


def make_loader(x: np.ndarray, y: np.ndarray, shuffle: bool, batch_size: int = BATCH_SIZE) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mse": float(mse),
        "rmse": float(math.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "directional_accuracy": float((np.sign(y_true) == np.sign(y_pred)).mean()),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        metrics["roc_auc"] = np.nan
    return metrics


def split_arrays(sequences: SequenceData) -> dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
    out = {}
    for split in ["train", "validation", "test"]:
        mask = sequences.meta["split"].eq(split).to_numpy()
        out[split] = (sequences.x[mask], sequences.y[mask], sequences.meta.loc[mask].copy())
    return out


def ensure_output_dirs() -> None:
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
