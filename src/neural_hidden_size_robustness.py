from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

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
from .lookback_window_experiments import build_window_data, load_data, set_seed, split_masks, train_scaled_data
from .models_baseline import FEATURE_GROUPS
from .models_lstm import BATCH_SIZE, DROPOUT, LEARNING_RATE, MAX_EPOCHS, PATIENCE


SEED = 42
INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    base_model: str
    lookback: int
    feature_group: str


SCENARIOS = [
    Scenario("lstm_10d_C", "lstm", 10, "C_price_market_covid"),
    Scenario("lstm_60d_D", "lstm", 60, "D_all_features"),
    Scenario("gru_10d_A", "gru", 10, "A_price_only"),
    Scenario("gru_50d_D", "gru", 50, "D_all_features"),
]

ARCHITECTURES = {
    "64": "64+64",
    "128": "128+128",
    "128_64": "128+64",
}


class UniformRecurrent(nn.Module):
    def __init__(self, base_model: str, input_size: int, hidden_size: int) -> None:
        super().__init__()
        recurrent = nn.LSTM if base_model == "lstm" else nn.GRU
        self.recurrent = recurrent(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            dropout=DROPOUT,
            batch_first=True,
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.recurrent(x)
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


class TaperedRecurrent(nn.Module):
    def __init__(self, base_model: str, input_size: int) -> None:
        super().__init__()
        recurrent = nn.LSTM if base_model == "lstm" else nn.GRU
        self.first = recurrent(input_size=input_size, hidden_size=128, num_layers=1, batch_first=True)
        self.second = recurrent(input_size=128, hidden_size=64, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.first(x)
        out, _ = self.second(self.dropout(out))
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run targeted recurrent hidden-size robustness experiments.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--seeds", default=str(SEED), help="Comma-separated integer seeds. Default: 42.")
    parser.add_argument(
        "--scenarios",
        default=",".join(scenario.scenario_id for scenario in SCENARIOS),
        help="Comma-separated scenario ids.",
    )
    parser.add_argument(
        "--architectures",
        default=",".join(ARCHITECTURES),
        help="Comma-separated architectures: 64,128,128_64.",
    )
    parser.add_argument(
        "--run-pairs",
        default="",
        help="Optional comma-separated scenario:architecture pairs; overrides the Cartesian selection.",
    )
    parser.add_argument(
        "--output-prefix",
        default="neural_hidden_size",
        help="Filename prefix for generated tables, figures, predictions, and paper summary.",
    )
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def make_loader(x: np.ndarray, y: np.ndarray, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator)


def build_model(base_model: str, architecture: str, input_size: int) -> nn.Module:
    if architecture == "64":
        return UniformRecurrent(base_model, input_size, hidden_size=64)
    if architecture == "128":
        return UniformRecurrent(base_model, input_size, hidden_size=128)
    if architecture == "128_64":
        return TaperedRecurrent(base_model, input_size)
    raise ValueError(f"Unknown architecture: {architecture}")


def predict(model: nn.Module, x: np.ndarray, device: torch.device, seed: int) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), shuffle=False, seed=seed)
    predictions = []
    with torch.no_grad():
        for xb, _ in loader:
            predictions.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(predictions).astype(float)


def train_one(
    scenario: Scenario,
    architecture: str,
    seed: int,
    window_data,
    input_size: int,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    set_seed(seed)
    masks = split_masks(window_data.meta)
    x_train = window_data.x_sequence[masks["train"]]
    y_train = window_data.y[masks["train"]]
    x_val = window_data.x_sequence[masks["validation"]]
    y_val = window_data.y[masks["validation"]]

    model = build_model(scenario.base_model, architecture, input_size).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    train_loader = make_loader(x_train, y_train, shuffle=True, seed=seed)
    val_loader = make_loader(x_val, y_val, shuffle=False, seed=seed)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    patience_used = 0
    loss_rows: list[dict[str, object]] = []
    started = time.perf_counter()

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
        validation_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                validation_losses.append(float(loss_fn(model(xb), yb).item()))

        train_loss = float(np.mean(train_losses))
        validation_loss = float(np.mean(validation_losses))
        loss_rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "base_model": scenario.base_model,
                "architecture": architecture,
                "hidden_layout": ARCHITECTURES[architecture],
                "seed": seed,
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
            if patience_used >= PATIENCE:
                break

    runtime_seconds = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)

    result_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    model_name = f"{scenario.base_model}_{architecture}"
    common = {
        "scenario_id": scenario.scenario_id,
        "base_model": scenario.base_model,
        "architecture": architecture,
        "hidden_layout": ARCHITECTURES[architecture],
        "seed": seed,
        "parameter_count": parameter_count,
        "runtime_seconds": runtime_seconds,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "dropout": DROPOUT,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LEARNING_RATE,
    }

    for split, mask in masks.items():
        actual = window_data.y[mask]
        predicted = predict(model, window_data.x_sequence[mask], device, seed)
        row = metric_row(model_name, scenario.feature_group, split, actual, predicted, common)
        row["lookback"] = scenario.lookback
        row["n_sequences"] = int(mask.sum())
        result_rows.append(row)

        meta = window_data.meta.loc[mask, ["Date", "Ticker", "actual"]].copy()
        meta["prediction"] = predicted
        meta["model"] = model_name
        meta["scenario_id"] = scenario.scenario_id
        meta["base_model"] = scenario.base_model
        meta["architecture"] = architecture
        meta["hidden_layout"] = ARCHITECTURES[architecture]
        meta["seed"] = seed
        meta["feature_group"] = scenario.feature_group
        meta["lookback"] = scenario.lookback
        meta["split"] = split
        prediction_rows.append(meta)

    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(loss_rows)


def add_naive_comparison(results: pd.DataFrame, window_cache: dict[str, object]) -> pd.DataFrame:
    test = results[results["split"].eq("test")].copy()
    naive_rows = []
    for scenario_id, one in test.groupby("scenario_id", sort=False):
        window_data = window_cache[scenario_id]
        test_mask = split_masks(window_data.meta)["test"]
        naive_rmse = float(np.sqrt(np.mean(window_data.y[test_mask] ** 2)))
        naive_rows.append({"scenario_id": scenario_id, "naive_zero_rmse": naive_rmse})
    comparison = test.merge(pd.DataFrame(naive_rows), on="scenario_id", how="left")
    comparison["rmse_delta_vs_naive_zero"] = comparison["rmse"] - comparison["naive_zero_rmse"]
    baseline = comparison[comparison["architecture"].eq("64")][
        ["scenario_id", "seed", "rmse"]
    ].rename(columns={"rmse": "baseline_64_rmse"})
    comparison = comparison.merge(baseline, on=["scenario_id", "seed"], how="left")
    comparison["rmse_delta_vs_64"] = comparison["rmse"] - comparison["baseline_64_rmse"]
    return comparison.sort_values(["scenario_id", "seed", "rmse"]).reset_index(drop=True)


def aggregate_seeds(comparison: pd.DataFrame) -> pd.DataFrame:
    return (
        comparison.groupby(
            [
                "scenario_id",
                "base_model",
                "lookback",
                "feature_group",
                "architecture",
                "hidden_layout",
                "parameter_count",
            ],
            as_index=False,
        )
        .agg(
            seed_count=("seed", "nunique"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            rmse_median=("rmse", "median"),
            rmse_min=("rmse", "min"),
            rmse_max=("rmse", "max"),
            naive_zero_rmse=("naive_zero_rmse", "first"),
            rmse_delta_vs_naive_mean=("rmse_delta_vs_naive_zero", "mean"),
            rmse_delta_vs_64_mean=("rmse_delta_vs_64", "mean"),
            seed_win_rate_vs_naive=("rmse_delta_vs_naive_zero", lambda values: float((values < 0).mean())),
            seed_win_rate_vs_64=("rmse_delta_vs_64", lambda values: float((values < 0).mean())),
            runtime_seconds_mean=("runtime_seconds", "mean"),
            best_epoch_median=("best_epoch", "median"),
        )
        .sort_values(["scenario_id", "rmse_mean"])
        .reset_index(drop=True)
    )


def save_plots(comparison: pd.DataFrame, losses: pd.DataFrame, output_prefix: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    plot_data = comparison.copy()
    naive = comparison.drop_duplicates("scenario_id")[
        ["scenario_id", "base_model", "lookback", "feature_group", "naive_zero_rmse"]
    ].rename(columns={"naive_zero_rmse": "rmse"})
    naive["architecture"] = "naive_zero"
    plot_data = pd.concat([plot_data, naive], ignore_index=True, sort=False)

    fig = px.bar(
        plot_data,
        x="architecture",
        y="rmse",
        color="architecture",
        facet_col="scenario_id",
        facet_col_wrap=2,
        barmode="group",
        title="Targeted Hidden-Size Robustness: Test RMSE",
        hover_data=["base_model", "lookback", "feature_group", "parameter_count", "best_epoch"],
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1200, height=800, showlegend=False)
    path = INTERACTIVE_DIR / f"{output_prefix}_test_rmse.html"
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}", flush=True)

    if comparison["seed"].nunique() > 1:
        seed_summary = aggregate_seeds(comparison)
        fig = px.bar(
            seed_summary,
            x="hidden_layout",
            y="rmse_mean",
            error_y="rmse_std",
            color="hidden_layout",
            facet_col="scenario_id",
            facet_col_wrap=2,
            title="Multi-Seed Test RMSE Mean and Standard Deviation",
            hover_data=[
                "rmse_median",
                "rmse_min",
                "rmse_max",
                "seed_win_rate_vs_naive",
                "seed_win_rate_vs_64",
            ],
        )
        fig.update_yaxes(matches=None)
        fig.update_layout(width=1200, height=800, showlegend=False)
        path = INTERACTIVE_DIR / f"{output_prefix}_seed_summary.html"
        fig.write_html(path, include_plotlyjs="cdn")
        print(f"Wrote {path}", flush=True)

    fig = px.bar(
        comparison,
        x="architecture",
        y="rmse_delta_vs_naive_zero",
        color="architecture",
        facet_col="scenario_id",
        facet_col_wrap=2,
        title="RMSE Delta vs Same-Lookback Naive Zero",
        hover_data=["rmse", "naive_zero_rmse", "rmse_delta_vs_64"],
    )
    fig.add_hline(y=0.0, line_color="black")
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1200, height=800, showlegend=False)
    path = INTERACTIVE_DIR / f"{output_prefix}_delta_vs_naive.html"
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}", flush=True)

    fig = px.scatter(
        comparison,
        x="parameter_count",
        y="rmse",
        color="architecture",
        symbol="base_model",
        facet_col="scenario_id",
        facet_col_wrap=2,
        title="Parameter Count vs Test RMSE",
        hover_data=["runtime_seconds", "best_epoch", "rmse_delta_vs_naive_zero"],
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1200, height=800)
    path = INTERACTIVE_DIR / f"{output_prefix}_parameters_vs_rmse.html"
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}", flush=True)

    long = losses.melt(
        id_vars=["scenario_id", "architecture", "hidden_layout", "seed", "epoch"],
        value_vars=["train_loss", "validation_loss"],
        var_name="series",
        value_name="loss",
    )
    fig = px.line(
        long,
        x="epoch",
        y="loss",
        color="architecture",
        line_dash="series",
        facet_col="scenario_id",
        facet_col_wrap=2,
        title="Targeted Hidden-Size Train and Validation Loss",
    )
    fig.update_yaxes(matches=None)
    fig.update_layout(width=1300, height=850)
    path = INTERACTIVE_DIR / f"{output_prefix}_loss_curves.html"
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}", flush=True)

    fig_static, ax = plt.subplots(figsize=(10, 5))
    if comparison["seed"].nunique() > 1:
        seed_summary = aggregate_seeds(comparison)
        pivot = seed_summary.pivot(index="scenario_id", columns="hidden_layout", values="rmse_mean")
        errors = seed_summary.pivot(index="scenario_id", columns="hidden_layout", values="rmse_std")
        pivot.plot(kind="bar", yerr=errors, capsize=3, ax=ax)
        naive_rmse = float(comparison["naive_zero_rmse"].iloc[0])
        ax.axhline(naive_rmse, color="black", linestyle="--", linewidth=1.2, label="naive zero")
        lower = min(naive_rmse, float((seed_summary["rmse_mean"] - seed_summary["rmse_std"]).min()))
        upper = float((seed_summary["rmse_mean"] + seed_summary["rmse_std"]).max())
        ax.set_ylim(max(0.0, lower - 0.002), upper + 0.003)
    else:
        pivot = comparison.pivot_table(index="scenario_id", columns="hidden_layout", values="rmse", aggfunc="mean")
        pivot.plot(kind="bar", ax=ax)
    ax.set_title("Targeted Hidden-Size Test RMSE")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("RMSE")
    ax.tick_params(axis="x", rotation=0)
    ax.legend()
    fig_static.tight_layout()
    path = config.FIGURES_DIR / f"{output_prefix}_test_rmse.png"
    fig_static.savefig(path, dpi=200)
    plt.close(fig_static)
    print(f"Wrote {path}", flush=True)


def write_summary(comparison: pd.DataFrame, output_prefix: str) -> None:
    multi_seed = comparison["seed"].nunique() > 1
    seed_summary = aggregate_seeds(comparison)
    lines = [
        "# Targeted Neural Hidden-Size Robustness",
        "",
        "Command:",
        "",
        "```powershell",
        "python -m src.neural_hidden_size_robustness --device cuda",
        "```",
        "",
        "The baseline architecture uses two recurrent layers with 64 hidden units each. The 128 architecture uses two recurrent layers with 128 units each. The 128+64 architecture uses an explicit 128-unit recurrent layer followed by a 64-unit recurrent layer.",
        "",
        "All other training controls remain unchanged: dropout 0.3, learning rate 0.001, maximum 80 epochs, patience 10, gradient clipping 1.0, and time-based train/validation/test splits.",
        "",
        "## Test Results",
        "",
    ]
    if multi_seed:
        lines.extend(
            [
                "| Scenario | Architecture | Seeds | Mean RMSE | RMSE SD | Median RMSE | Mean delta vs naive | Win rate vs naive | Win rate vs 64 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, row in seed_summary.iterrows():
            lines.append(
                f"| {row['scenario_id']} | {row['hidden_layout']} | {int(row['seed_count'])} | "
                f"{row['rmse_mean']:.6f} | {row['rmse_std']:.6f} | {row['rmse_median']:.6f} | "
                f"{row['rmse_delta_vs_naive_mean']:.6f} | {row['seed_win_rate_vs_naive']:.2f} | "
                f"{row['seed_win_rate_vs_64']:.2f} |"
            )
    else:
        lines.extend(
            [
                "| Scenario | Architecture | RMSE | Delta vs naive zero | Delta vs 64 | Parameters | Best epoch | Runtime seconds |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, row in comparison.sort_values(["scenario_id", "rmse"]).iterrows():
            lines.append(
                f"| {row['scenario_id']} | {row['hidden_layout']} | {row['rmse']:.6f} | "
                f"{row['rmse_delta_vs_naive_zero']:.6f} | {row['rmse_delta_vs_64']:.6f} | "
                f"{int(row['parameter_count'])} | {int(row['best_epoch'])} | {row['runtime_seconds']:.1f} |"
            )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
        ]
    )
    if multi_seed:
        best = seed_summary.sort_values("rmse_mean").iloc[0]
        lines.append(
            f"Best mean test RMSE: `{best['rmse_mean']:.6f}` from `{best['scenario_id']}` with `{best['hidden_layout']}` across {int(best['seed_count'])} seeds."
        )
        if (seed_summary["seed_win_rate_vs_naive"] > 0).any():
            lines.append("At least one architecture beats naive zero in one or more seeds, but stability must be judged from its mean, standard deviation, and win rate.")
        else:
            lines.append("No tested recurrent architecture beats same-lookback naive zero in any seed. Larger hidden sizes can improve relative to 64 units while still failing the actual benchmark.")
    else:
        best = comparison.sort_values(["rmse", "mae"]).iloc[0]
        lines.append(f"Best targeted run: `{best['scenario_id']}` with `{best['hidden_layout']}`, test RMSE `{best['rmse']:.6f}`.")
        larger = comparison[comparison["architecture"].ne("64")]
        if (larger["rmse_delta_vs_64"] < -0.0001).any():
            lines.append("At least one larger architecture improves on its controlled 64-unit rerun by more than 0.0001 RMSE. A multi-seed follow-up is warranted before interpreting that gain.")
        else:
            lines.append("No larger architecture improves on its controlled 64-unit rerun by more than 0.0001 RMSE. A broad multi-seed expansion is not warranted from this first targeted pass.")
    lines.extend(
        [
            "",
            "Generated outputs:",
            "",
            f"- `outputs/tables/{output_prefix}_results.csv`",
            f"- `outputs/tables/{output_prefix}_test_comparison.csv`",
            f"- `outputs/tables/{output_prefix}_seed_summary.csv`",
            f"- `outputs/tables/{output_prefix}_training_history.csv`",
            f"- `data/processed/{output_prefix}_predictions.csv`",
            f"- `outputs/figures/interactive/{output_prefix}_test_rmse.html`",
            f"- `outputs/figures/interactive/{output_prefix}_delta_vs_naive.html`",
            f"- `outputs/figures/interactive/{output_prefix}_parameters_vs_rmse.html`",
            f"- `outputs/figures/interactive/{output_prefix}_loss_curves.html`",
            f"- `outputs/figures/interactive/{output_prefix}_seed_summary.html`",
            f"- `outputs/figures/{output_prefix}_test_rmse.png`",
            "",
        ]
    )
    path = config.ROOT / "paper" / f"{output_prefix}_results.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}", flush=True)


def main() -> None:
    args = parse_args()
    requested_scenarios = set(parse_csv(args.scenarios))
    requested_architectures = parse_csv(args.architectures)
    seeds = [int(value) for value in parse_csv(args.seeds)]
    unknown_scenarios = requested_scenarios - {scenario.scenario_id for scenario in SCENARIOS}
    unknown_architectures = set(requested_architectures) - set(ARCHITECTURES)
    if unknown_scenarios:
        raise ValueError(f"Unknown scenarios: {sorted(unknown_scenarios)}")
    if unknown_architectures:
        raise ValueError(f"Unknown architectures: {sorted(unknown_architectures)}")

    if args.run_pairs:
        run_specs = []
        for value in parse_csv(args.run_pairs):
            try:
                scenario_id, architecture = value.split(":", maxsplit=1)
            except ValueError as exc:
                raise ValueError(f"Invalid run pair: {value}") from exc
            if scenario_id not in {scenario.scenario_id for scenario in SCENARIOS}:
                raise ValueError(f"Unknown scenario in run pair: {scenario_id}")
            if architecture not in ARCHITECTURES:
                raise ValueError(f"Unknown architecture in run pair: {architecture}")
            run_specs.append((scenario_id, architecture))
    else:
        run_specs = [
            (scenario.scenario_id, architecture)
            for scenario in SCENARIOS
            if scenario.scenario_id in requested_scenarios
            for architecture in requested_architectures
        ]

    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    data = load_data()
    selected_ids = {scenario_id for scenario_id, _ in run_specs}
    selected_scenarios = [scenario for scenario in SCENARIOS if scenario.scenario_id in selected_ids]
    scenario_lookup = {scenario.scenario_id: scenario for scenario in selected_scenarios}
    print(f"Using device: {device}", flush=True)
    print(f"Scenarios: {[scenario.scenario_id for scenario in selected_scenarios]}", flush=True)
    print(f"Run pairs: {run_specs}", flush=True)
    print(f"Seeds: {seeds}", flush=True)

    window_cache: dict[str, object] = {}
    for scenario in selected_scenarios:
        features = FEATURE_GROUPS[scenario.feature_group]
        scaled = train_scaled_data(data, features)
        window_cache[scenario.scenario_id] = build_window_data(scaled, features, scenario.lookback)

    result_frames = []
    prediction_frames = []
    loss_frames = []
    total = len(run_specs) * len(seeds)
    run_number = 0
    for scenario_id, architecture in run_specs:
        scenario = scenario_lookup[scenario_id]
        window_data = window_cache[scenario.scenario_id]
        input_size = len(FEATURE_GROUPS[scenario.feature_group])
        for seed in seeds:
            run_number += 1
            print(
                f"[{run_number}/{total}] {scenario.scenario_id} / {ARCHITECTURES[architecture]} / seed={seed}",
                flush=True,
            )
            results, predictions, losses = train_one(
                scenario,
                architecture,
                seed,
                window_data,
                input_size,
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
                config.TABLES_DIR / f"{args.output_prefix}_results_checkpoint.csv", index=False
            )
            pd.concat(loss_frames, ignore_index=True).to_csv(
                config.TABLES_DIR / f"{args.output_prefix}_training_history_checkpoint.csv", index=False
            )

    results = pd.concat(result_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    losses = pd.concat(loss_frames, ignore_index=True)
    comparison = add_naive_comparison(results, window_cache)

    results.to_csv(config.TABLES_DIR / f"{args.output_prefix}_results.csv", index=False)
    comparison.to_csv(config.TABLES_DIR / f"{args.output_prefix}_test_comparison.csv", index=False)
    aggregate_seeds(comparison).to_csv(config.TABLES_DIR / f"{args.output_prefix}_seed_summary.csv", index=False)
    losses.to_csv(config.TABLES_DIR / f"{args.output_prefix}_training_history.csv", index=False)
    predictions.to_csv(config.PROCESSED_DIR / f"{args.output_prefix}_predictions.csv", index=False)
    save_plots(comparison, losses, args.output_prefix)
    write_summary(comparison, args.output_prefix)

    print("Targeted hidden-size experiment complete", flush=True)
    print(
        comparison[
            [
                "scenario_id",
                "hidden_layout",
                "rmse",
                "naive_zero_rmse",
                "rmse_delta_vs_naive_zero",
                "rmse_delta_vs_64",
                "parameter_count",
                "best_epoch",
            ]
        ]
        .sort_values(["scenario_id", "rmse"])
        .round(6)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
