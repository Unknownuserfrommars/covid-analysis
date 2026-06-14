from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .evaluation import regression_metrics
from .models_baseline import FEATURE_GROUPS, TARGET


INTERACTIVE_DIR = config.FIGURES_DIR / "interactive"
VALIDATION_TRADING_DAYS = 63
MIN_TRAIN_ROWS = 500
MIN_VALIDATION_ROWS = 100
MIN_EVAL_ROWS = 50


@dataclass(frozen=True)
class DateRegime:
    regime: str
    label: str
    start: str
    end: str
    note: str


DATE_REGIMES = [
    DateRegime(
        "pre_covid_2019",
        "Pre-COVID 2019",
        "2019-01-01",
        "2019-12-31",
        "Pre-shock comparison period.",
    ),
    DateRegime(
        "covid_crash_2020",
        "COVID crash",
        "2020-02-15",
        "2020-04-30",
        "Market crash and immediate pandemic repricing window.",
    ),
    DateRegime(
        "acute_covid_2020",
        "Acute COVID 2020",
        "2020-01-01",
        "2020-12-31",
        "Full first pandemic year.",
    ),
    DateRegime(
        "vaccine_rollout_2020_2021",
        "Vaccine/reopening",
        "2020-11-01",
        "2021-12-31",
        "Vaccine results, emergency authorizations, rollout, and reopening.",
    ),
    DateRegime(
        "omicron_wave_2021_2022",
        "Omicron wave",
        "2021-11-01",
        "2022-03-31",
        "Omicron classification and early post-Omicron window.",
    ),
    DateRegime(
        "post_acute_2022_2023",
        "Post-acute 2022-2023",
        "2022-01-01",
        "2023-12-31",
        "Original final test period and post-acute COVID market regime.",
    ),
]

EVENT_FEATURE_COLUMNS = [
    "pandemic_event_window",
    "vaccine_result_event_window",
    "vaccine_authorization_event_window",
    "vaccine_approval_event_window",
    "company_specific_event_window",
    "positive_event_window",
    "negative_or_uncertain_event_window",
]

RF_CANDIDATES = [
    {"n_estimators": 300, "max_depth": 4, "min_samples_leaf": 10, "max_features": "sqrt"},
    {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 20, "max_features": "sqrt"},
]

ET_CANDIDATES = [
    {"n_estimators": 400, "max_depth": 4, "min_samples_leaf": 20, "max_features": "sqrt"},
    {"n_estimators": 500, "max_depth": 6, "min_samples_leaf": 30, "max_features": "sqrt"},
]


def load_modeling_data() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.build_dataset` first.")
    return pd.read_csv(path, parse_dates=["Date"]).sort_values(["Date", "Ticker"]).reset_index(drop=True)


def load_existing_predictions() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "baseline_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.run_baselines` first.")
    return pd.read_csv(path, parse_dates=["Date"]).sort_values(["Date", "Ticker"]).reset_index(drop=True)


def add_event_any(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    event_cols = [col for col in EVENT_FEATURE_COLUMNS if col in out.columns]
    if event_cols:
        out["any_event_window"] = out[event_cols].fillna(0).sum(axis=1).gt(0).astype(int)
    else:
        out["any_event_window"] = 0
    return out


def metric_record(
    *,
    mode: str,
    regime: str,
    regime_label: str,
    model: str,
    feature_group: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "mode": mode,
        "regime": regime,
        "regime_label": regime_label,
        "model": model,
        "feature_group": feature_group,
        "n_obs": int(len(y_true)),
        "mean_actual": float(np.mean(y_true)) if len(y_true) else np.nan,
        "std_actual": float(np.std(y_true, ddof=1)) if len(y_true) > 1 else np.nan,
    }
    row.update(regression_metrics(y_true, y_pred))
    if extra:
        row.update(extra)
    return row


def evaluate_existing_predictions(predictions: pd.DataFrame, modeling_data: pd.DataFrame) -> pd.DataFrame:
    event_lookup = add_event_any(modeling_data)[["Date", "Ticker", "any_event_window"]]
    pred = predictions.merge(event_lookup, on=["Date", "Ticker"], how="left")
    pred["any_event_window"] = pred["any_event_window"].fillna(0).astype(int)

    masks: list[tuple[str, str, pd.Series, str]] = []
    for regime in DATE_REGIMES:
        mask = pred["Date"].between(pd.Timestamp(regime.start), pd.Timestamp(regime.end))
        masks.append((regime.regime, regime.label, mask, regime.note))
    masks.extend(
        [
            (
                "event_window_rows",
                "All curated event-window rows",
                pred["any_event_window"].eq(1),
                "Diagnostic only; includes rows from train/validation/test periods.",
            ),
            (
                "non_event_rows",
                "All non-event-window rows",
                pred["any_event_window"].eq(0),
                "Diagnostic only; includes rows from train/validation/test periods.",
            ),
            (
                "post_acute_event_rows",
                "Post-acute event-window rows",
                pred["Date"].ge(pd.Timestamp("2022-01-01")) & pred["any_event_window"].eq(1),
                "Post-acute subset of curated event-window rows.",
            ),
        ]
    )

    rows = []
    for regime_name, label, mask, note in masks:
        subset = pred[mask].copy()
        if subset.empty:
            continue
        for (model, feature_group), group in subset.groupby(["model", "feature_group"], dropna=False):
            if len(group) < MIN_EVAL_ROWS:
                continue
            split_mix = ",".join(sorted(group["split"].dropna().unique()))
            rows.append(
                metric_record(
                    mode="existing_pipeline_predictions",
                    regime=regime_name,
                    regime_label=label,
                    model=model,
                    feature_group=feature_group,
                    y_true=group["actual"].to_numpy(dtype=float),
                    y_pred=group["prediction"].to_numpy(dtype=float),
                    extra={
                        "source_split_mix": split_mix,
                        "regime_note": note,
                        "strict_oos": bool(split_mix == "test"),
                    },
                )
            )
    return pd.DataFrame(rows)


def split_history_for_regime(data: pd.DataFrame, regime: DateRegime) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(regime.start)
    end = pd.Timestamp(regime.end)
    history = data[data["Date"].lt(start)].copy().sort_values(["Date", "Ticker"])
    evaluation = data[data["Date"].between(start, end)].copy().sort_values(["Date", "Ticker"])
    unique_dates = sorted(history["Date"].dropna().unique())
    if len(unique_dates) <= VALIDATION_TRADING_DAYS + 20:
        return pd.DataFrame(), pd.DataFrame(), evaluation
    validation_start = pd.Timestamp(unique_dates[-VALIDATION_TRADING_DAYS])
    train = history[history["Date"].lt(validation_start)].copy()
    validation = history[history["Date"].ge(validation_start)].copy()
    return train, validation, evaluation


def fit_lasso(x_fit: pd.DataFrame, y_fit: pd.Series) -> Pipeline:
    n_splits = min(5, max(2, len(x_fit) // 400))
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lasso",
                LassoCV(
                    alphas=np.logspace(-5, -1, 60),
                    cv=TimeSeriesSplit(n_splits=n_splits),
                    max_iter=20000,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_fit, y_fit)
    return model


def build_tree(model_name: str, params: dict[str, object]):
    if model_name == "random_forest":
        return RandomForestRegressor(**params, random_state=42, n_jobs=-1)
    if model_name == "extra_trees":
        return ExtraTreesRegressor(**params, random_state=42, n_jobs=-1)
    raise ValueError(f"Unknown tree model: {model_name}")


def tune_tree_model(
    model_name: str,
    candidates: list[dict[str, object]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
) -> tuple[object, dict[str, object]]:
    best_params: dict[str, object] | None = None
    best_rmse = float("inf")
    for params in candidates:
        model = build_tree(model_name, params)
        model.fit(x_train, y_train)
        pred = model.predict(x_validation)
        rmse = float(np.sqrt(np.mean((y_validation.to_numpy() - pred) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = dict(params)
    if best_params is None:
        raise RuntimeError(f"Tuning failed for {model_name}.")
    final_model = build_tree(model_name, best_params)
    final_model.fit(x_fit, y_fit)
    best_params["validation_rmse_for_selection"] = best_rmse
    return final_model, best_params


def rolling_origin_evaluation(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_rows = []
    prediction_rows = []

    for regime in DATE_REGIMES:
        train, validation, evaluation = split_history_for_regime(data, regime)
        if len(train) < MIN_TRAIN_ROWS or len(validation) < MIN_VALIDATION_ROWS or len(evaluation) < MIN_EVAL_ROWS:
            print(f"Skipping {regime.regime}: insufficient train/validation/evaluation rows")
            continue

        print(
            f"Rolling-origin regime={regime.regime}, "
            f"train={train['Date'].min().date()}..{train['Date'].max().date()}, "
            f"validation={validation['Date'].min().date()}..{validation['Date'].max().date()}, "
            f"evaluation={evaluation['Date'].min().date()}..{evaluation['Date'].max().date()}"
        )
        fit = pd.concat([train, validation], ignore_index=True).sort_values(["Date", "Ticker"])
        extra_common = {
            "evaluation_start": regime.start,
            "evaluation_end": regime.end,
            "train_start": str(train["Date"].min().date()),
            "train_end": str(train["Date"].max().date()),
            "validation_start": str(validation["Date"].min().date()),
            "validation_end": str(validation["Date"].max().date()),
            "train_n_obs": int(len(train)),
            "validation_n_obs": int(len(validation)),
            "fit_n_obs": int(len(fit)),
            "strict_oos": True,
            "regime_note": regime.note,
        }

        for feature_group, features in FEATURE_GROUPS.items():
            required = [TARGET, *features]
            group_train = train.dropna(subset=required).copy()
            group_validation = validation.dropna(subset=required).copy()
            group_fit = fit.dropna(subset=required).copy()
            group_eval = evaluation.dropna(subset=required).copy()
            if (
                len(group_train) < MIN_TRAIN_ROWS
                or len(group_validation) < MIN_VALIDATION_ROWS
                or len(group_eval) < MIN_EVAL_ROWS
            ):
                continue

            x_train, y_train = group_train[features], group_train[TARGET]
            x_validation, y_validation = group_validation[features], group_validation[TARGET]
            x_fit, y_fit = group_fit[features], group_fit[TARGET]
            x_eval, y_eval = group_eval[features], group_eval[TARGET]

            naive_values = {
                "naive_zero": 0.0,
                "naive_prior_mean": float(y_fit.mean()),
            }
            for model_name, value in naive_values.items():
                pred = np.full(len(y_eval), value)
                result_rows.append(
                    metric_record(
                        mode="rolling_origin",
                        regime=regime.regime,
                        regime_label=regime.label,
                        model=model_name,
                        feature_group=feature_group,
                        y_true=y_eval.to_numpy(dtype=float),
                        y_pred=pred,
                        extra=extra_common,
                    )
                )
                prediction_rows.append(prediction_frame(group_eval, regime, model_name, feature_group, pred))

            lasso = fit_lasso(x_fit, y_fit)
            pred = lasso.predict(x_eval)
            lasso_extra = {
                **extra_common,
                "alpha": float(lasso.named_steps["lasso"].alpha_),
            }
            result_rows.append(
                metric_record(
                    mode="rolling_origin",
                    regime=regime.regime,
                    regime_label=regime.label,
                    model="lasso",
                    feature_group=feature_group,
                    y_true=y_eval.to_numpy(dtype=float),
                    y_pred=pred,
                    extra=lasso_extra,
                )
            )
            prediction_rows.append(prediction_frame(group_eval, regime, "lasso", feature_group, pred))

            for model_name, candidates in [
                ("random_forest", RF_CANDIDATES),
                ("extra_trees", ET_CANDIDATES),
            ]:
                model, params = tune_tree_model(
                    model_name,
                    candidates,
                    x_train,
                    y_train,
                    x_validation,
                    y_validation,
                    x_fit,
                    y_fit,
                )
                pred = model.predict(x_eval)
                result_rows.append(
                    metric_record(
                        mode="rolling_origin",
                        regime=regime.regime,
                        regime_label=regime.label,
                        model=model_name,
                        feature_group=feature_group,
                        y_true=y_eval.to_numpy(dtype=float),
                        y_pred=pred,
                        extra={**extra_common, **params},
                    )
                )
                prediction_rows.append(prediction_frame(group_eval, regime, model_name, feature_group, pred))

    return pd.DataFrame(result_rows), pd.concat(prediction_rows, ignore_index=True)


def prediction_frame(
    evaluation: pd.DataFrame,
    regime: DateRegime,
    model: str,
    feature_group: str,
    prediction: np.ndarray,
) -> pd.DataFrame:
    out = evaluation[["Date", "Ticker", TARGET]].copy()
    out = out.rename(columns={TARGET: "actual"})
    out["prediction"] = prediction
    out["mode"] = "rolling_origin"
    out["regime"] = regime.regime
    out["regime_label"] = regime.label
    out["model"] = model
    out["feature_group"] = feature_group
    return out


def feature_deltas(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["mode", "regime", "regime_label", "model"]
    for values, group in results.groupby(keys, dropna=False):
        if not isinstance(values, tuple):
            values = (values,)
        base = group[group["feature_group"].eq("A_price_only")]
        if base.empty:
            continue
        base_row = base.sort_values("rmse").iloc[0]
        for _, row in group[~group["feature_group"].eq("A_price_only")].iterrows():
            record = {key: value for key, value in zip(keys, values)}
            record.update(
                {
                    "comparison_feature_group": row["feature_group"],
                    "base_rmse": float(base_row["rmse"]),
                    "comparison_rmse": float(row["rmse"]),
                    "delta_rmse_vs_price_only": float(row["rmse"] - base_row["rmse"]),
                    "base_mae": float(base_row["mae"]),
                    "comparison_mae": float(row["mae"]),
                    "delta_mae_vs_price_only": float(row["mae"] - base_row["mae"]),
                    "n_obs": int(row["n_obs"]),
                    "strict_oos": bool(row.get("strict_oos", False)),
                }
            )
            rows.append(record)
    return pd.DataFrame(rows)


def write_html(fig, filename: str) -> None:
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERACTIVE_DIR / filename
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Wrote {path}")


def save_plots(existing: pd.DataFrame, rolling: pd.DataFrame, deltas: pd.DataFrame) -> None:
    existing_focus = existing[
        existing["regime"].isin(
            [
                "acute_covid_2020",
                "vaccine_rollout_2020_2021",
                "omicron_wave_2021_2022",
                "post_acute_2022_2023",
                "event_window_rows",
            ]
        )
        & existing["model"].isin(["naive_zero", "lasso", "random_forest"])
    ].copy()
    if not existing_focus.empty:
        fig = px.bar(
            existing_focus,
            x="regime_label",
            y="rmse",
            color="feature_group",
            facet_col="model",
            barmode="group",
            title="Existing Baseline Predictions by COVID Regime",
            hover_data=["mae", "r2", "directional_accuracy", "n_obs", "source_split_mix", "strict_oos"],
        )
        fig.update_layout(width=1400, height=650, xaxis_title="Regime")
        write_html(fig, "subperiod_existing_rmse.html")

    rolling_focus = rolling[rolling["model"].isin(["naive_zero", "lasso", "random_forest", "extra_trees"])].copy()
    if not rolling_focus.empty:
        fig = px.bar(
            rolling_focus,
            x="regime_label",
            y="rmse",
            color="feature_group",
            facet_col="model",
            facet_col_wrap=2,
            barmode="group",
            title="Rolling-Origin Test RMSE by COVID Regime",
            hover_data=["mae", "r2", "directional_accuracy", "n_obs", "train_end", "validation_end"],
        )
        fig.update_layout(width=1400, height=850, xaxis_title="Evaluation regime")
        write_html(fig, "subperiod_rolling_origin_rmse.html")

        best = rolling_focus.sort_values("rmse").groupby("regime", as_index=False).head(1)
        fig_static, ax = plt.subplots(figsize=(10, 5))
        ax.bar(best["regime_label"], best["rmse"], color="#5179A8")
        ax.set_title("Best Rolling-Origin RMSE by COVID Regime")
        ax.set_xlabel("Evaluation regime")
        ax.set_ylabel("RMSE")
        ax.tick_params(axis="x", rotation=25)
        fig_static.tight_layout()
        path = config.FIGURES_DIR / "subperiod_rolling_origin_best_rmse.png"
        fig_static.savefig(path, dpi=200)
        plt.close(fig_static)
        print(f"Wrote {path}")

    delta_focus = deltas[
        deltas["mode"].eq("rolling_origin")
        & deltas["comparison_feature_group"].isin(["C_price_market_covid", "D_all_features"])
    ].copy()
    if not delta_focus.empty:
        fig = px.bar(
            delta_focus,
            x="regime_label",
            y="delta_rmse_vs_price_only",
            color="comparison_feature_group",
            facet_col="model",
            facet_col_wrap=2,
            barmode="group",
            title="Rolling-Origin RMSE Delta vs Price-Only Features",
            hover_data=["base_rmse", "comparison_rmse", "delta_mae_vs_price_only", "n_obs"],
        )
        fig.add_hline(y=0, line_color="black", line_width=1)
        fig.update_layout(width=1400, height=850, xaxis_title="Evaluation regime")
        write_html(fig, "subperiod_feature_deltas.html")


def save_regime_metadata() -> None:
    rows = [
        {
            "regime": regime.regime,
            "regime_label": regime.label,
            "start": regime.start,
            "end": regime.end,
            "note": regime.note,
        }
        for regime in DATE_REGIMES
    ]
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / "subperiod_regime_definitions.csv", index=False)


def main() -> None:
    config.ensure_directories()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    data = add_event_any(load_modeling_data())
    predictions = load_existing_predictions()

    existing_results = evaluate_existing_predictions(predictions, data)
    rolling_results, rolling_predictions = rolling_origin_evaluation(data)
    combined = pd.concat([existing_results, rolling_results], ignore_index=True)
    deltas = feature_deltas(combined)

    existing_path = config.TABLES_DIR / "subperiod_existing_prediction_results.csv"
    rolling_path = config.TABLES_DIR / "subperiod_rolling_origin_results.csv"
    combined_path = config.TABLES_DIR / "subperiod_all_results.csv"
    deltas_path = config.TABLES_DIR / "subperiod_feature_deltas.csv"
    predictions_path = config.PROCESSED_DIR / "subperiod_rolling_origin_predictions.csv"

    existing_results.to_csv(existing_path, index=False)
    rolling_results.to_csv(rolling_path, index=False)
    combined.to_csv(combined_path, index=False)
    deltas.to_csv(deltas_path, index=False)
    rolling_predictions.to_csv(predictions_path, index=False)
    save_regime_metadata()
    save_plots(existing_results, rolling_results, deltas)

    print("Subperiod evaluation complete")
    print(f"Existing prediction diagnostics: {existing_path}")
    print(f"Rolling-origin results: {rolling_path}")
    print(f"Feature deltas: {deltas_path}")
    print(f"Rolling-origin predictions: {predictions_path}")
    print()
    print("Best rolling-origin RMSE by regime:")
    best = (
        rolling_results.sort_values("rmse")
        .groupby("regime", as_index=False)
        .head(5)
        [["regime_label", "model", "feature_group", "rmse", "mae", "r2", "directional_accuracy", "n_obs"]]
    )
    print(best.round(6).to_string(index=False))
    print()
    print("Rolling-origin COVID/all-feature deltas vs price-only (negative is better):")
    focus = deltas[
        deltas["mode"].eq("rolling_origin")
        & deltas["comparison_feature_group"].isin(["C_price_market_covid", "D_all_features"])
    ][
        [
            "regime_label",
            "model",
            "comparison_feature_group",
            "delta_rmse_vs_price_only",
            "base_rmse",
            "comparison_rmse",
            "n_obs",
        ]
    ].sort_values(["regime_label", "model", "comparison_feature_group"])
    print(focus.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
