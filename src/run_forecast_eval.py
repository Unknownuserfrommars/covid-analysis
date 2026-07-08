"""Nested out-of-sample forecast evaluation (design v2, sections 4-5).

A *bolt-on* to saved predictions -- it does not retrain anything. It loads the
return-leg predictions (``baseline_predictions.csv``) and the volatility-leg
predictions (``volatility_predictions*.csv``) and, for every nested model pair,
computes:

  * Campbell-Thompson out-of-sample R^2 vs the relevant benchmark,
  * the Clark-West nested test (HAC, clustered by date), and
  * leg-specific diagnostics: Pesaran-Timmermann sign test (returns);
    QLIKE + Mincer-Zarnowitz (volatility),

broken out by subperiod (calendar year + regime) and by exposure group
(vaccine-exposed vs comparison/placebo). The headline hypotheses:

  H1 (returns):     COVID info does NOT beat a naive benchmark out-of-sample.
  H2 (volatility):  COVID info DOES beat HAR/EWMA, esp. in 2020-2021 & exposed.
  H3 (specificity): the vol gain is larger for vaccine-exposed than comparison.

Run:  python -m src.run_forecast_eval
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .evaluation import clark_west, mincer_zarnowitz, oos_r2, pesaran_timmermann, qlike


HAC_LAGS = 4  # overlapping 5-day horizon -> h-1 = 4


# ---------------------------------------------------------------------------
# Loading + exposure/subperiod tagging
# ---------------------------------------------------------------------------
def _exposure_map() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "modeling_dataset.csv"
    m = pd.read_csv(path, usecols=["Ticker", "vaccine_exposure"]).drop_duplicates("Ticker")
    m["exposure_group"] = np.where(m["vaccine_exposure"].astype(float) > 0, "vaccine_exposed", "comparison")
    return m[["Ticker", "exposure_group"]]


def _subperiod(dates: pd.Series) -> pd.Series:
    year = pd.to_datetime(dates).dt.year
    return year.astype(str)


def _tag(df: pd.DataFrame, exposure: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(exposure, on="Ticker", how="left")
    out["subperiod"] = _subperiod(out["Date"])
    return out


def _scheme_label(preds: pd.DataFrame, scheme_suffix: str) -> str:
    """Scheme label for the eval table: prefer the split_scheme column written
    by the model script (e.g. "default_covidlag1"), fall back to the filename
    suffix for older prediction files that lack the column."""
    if "split_scheme" in preds.columns and preds["split_scheme"].notna().any():
        return str(preds["split_scheme"].dropna().iloc[0])
    return "default" if scheme_suffix == "" else scheme_suffix.lstrip("_")


# ---------------------------------------------------------------------------
# Core: evaluate one nested comparison over subperiod x exposure cells
# ---------------------------------------------------------------------------
def _cells(df: pd.DataFrame):
    """Yield (subperiod, exposure_group, subframe) for all/each breakdown."""
    yield ("all", "all", df)
    for sp, g_sp in df.groupby("subperiod"):
        yield (sp, "all", g_sp)
    for exp, g_exp in df.groupby("exposure_group"):
        yield ("all", exp, g_exp)
        for sp, g in g_exp.groupby("subperiod"):
            yield (sp, exp, g)


def evaluate_nested(
    restricted: pd.DataFrame,
    augmented: pd.DataFrame,
    *,
    leg: str,
    label: str,
    actual_col: str,
    pred_col: str,
    var_actual_col: str | None = None,
    var_pred_col: str | None = None,
) -> pd.DataFrame:
    """Align a restricted vs augmented prediction pair on (Date, Ticker) and
    compute OOS-R2 + Clark-West (+ leg diagnostics) per subperiod x exposure."""
    keys = ["Date", "Ticker", "subperiod", "exposure_group"]
    merged = restricted[keys + [actual_col, pred_col]].merge(
        augmented[["Date", "Ticker", pred_col]],
        on=["Date", "Ticker"],
        suffixes=("_r", "_a"),
    )
    if var_actual_col and var_pred_col:
        merged = merged.merge(
            augmented[["Date", "Ticker", var_actual_col, var_pred_col]].rename(
                columns={var_pred_col: "var_pred_a"}
            ),
            on=["Date", "Ticker"],
        )
        merged = merged.merge(
            restricted[["Date", "Ticker", var_pred_col]].rename(columns={var_pred_col: "var_pred_r"}),
            on=["Date", "Ticker"],
        )

    rows = []
    for sp, exp, cell in _cells(merged):
        y = cell[actual_col].to_numpy()
        pr = cell[f"{pred_col}_r"].to_numpy()
        pa = cell[f"{pred_col}_a"].to_numpy()
        if len(cell) < 20:
            continue
        row = {
            "leg": leg,
            "comparison": label,
            "subperiod": sp,
            "exposure_group": exp,
            "n": int(len(cell)),
            "oos_r2_aug_vs_restricted": oos_r2(y, pa, pr),
        }
        row.update(clark_west(y, pr, pa, hac_lags=HAC_LAGS, dates=cell["Date"].to_numpy()))
        if leg == "return":
            pt = pesaran_timmermann(y, pa)
            row.update({"hit_rate_aug": pt["hit_rate"], "pt_stat": pt["pt_stat"], "pt_pvalue": pt["pt_pvalue_one_sided"]})
        if leg == "volatility" and var_actual_col:
            rv = cell[var_actual_col].to_numpy()
            row["qlike_aug"] = qlike(rv, cell["var_pred_a"].to_numpy())
            row["qlike_restricted"] = qlike(rv, cell["var_pred_r"].to_numpy())
            mz = mincer_zarnowitz(cell[actual_col].to_numpy(), pa)
            row.update({"mz_b_aug": mz["mz_b"], "mz_r2_aug": mz["mz_r2"], "mz_pvalue_unbiased_aug": mz["mz_pvalue_unbiased"]})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Return leg
# ---------------------------------------------------------------------------
def evaluate_return_leg(exposure: pd.DataFrame) -> pd.DataFrame:
    path = config.PROCESSED_DIR / "baseline_predictions.csv"
    preds = _tag(pd.read_csv(path, parse_dates=["Date"]), exposure)
    test = preds[preds["split"].eq("test")].copy()

    naive = test[test["model"].eq("naive_zero") & test["feature_group"].eq("A_price_only")][
        ["Date", "Ticker", "subperiod", "exposure_group", "actual", "prediction"]
    ]
    out = []
    for model in ["lasso", "random_forest"]:
        m = test[test["model"].eq(model)]
        # model@group vs naive-zero benchmark
        for group in sorted(m["feature_group"].unique()):
            aug = m[m["feature_group"].eq(group)][["Date", "Ticker", "subperiod", "exposure_group", "actual", "prediction"]]
            out.append(
                evaluate_nested(
                    naive, aug, leg="return", label=f"{model}:{group}_vs_naive",
                    actual_col="actual", pred_col="prediction",
                )
            )
        # nested COVID vs price-only: model@C and model@D vs model@A
        base = m[m["feature_group"].eq("A_price_only")][["Date", "Ticker", "subperiod", "exposure_group", "actual", "prediction"]]
        for group in ["C_price_market_covid", "D_all_features"]:
            aug = m[m["feature_group"].eq(group)][["Date", "Ticker", "subperiod", "exposure_group", "actual", "prediction"]]
            out.append(
                evaluate_nested(
                    base, aug, leg="return", label=f"{model}:{group}_vs_A",
                    actual_col="actual", pred_col="prediction",
                )
            )
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Volatility leg
# ---------------------------------------------------------------------------
def evaluate_volatility_leg(exposure: pd.DataFrame, scheme_suffix: str) -> pd.DataFrame:
    path = config.PROCESSED_DIR / f"volatility_predictions{scheme_suffix}.csv"
    if not path.exists():
        return pd.DataFrame()
    preds = pd.read_csv(path, parse_dates=["Date"])
    scheme_label = _scheme_label(preds, scheme_suffix)
    preds = _tag(preds, exposure)
    test = preds[preds["split"].eq("test")].copy()

    # evaluate OOS-R2 / Clark-West on the vol *level* (actual_vol vs pred_vol),
    # QLIKE on variance (actual_var vs pred_var).
    common = ["Date", "Ticker", "subperiod", "exposure_group"]
    cols = common + ["actual_vol", "pred_vol", "actual_var", "pred_var"]

    def frame_for(model, group):
        sub = test[test["model"].eq(model) & test["feature_group"].eq(group)][cols].copy()
        return sub.rename(columns={"actual_vol": "actual", "pred_vol": "prediction"})

    har = frame_for("har", "A_benchmark")
    out = []
    ml_models = ["lasso", "ridge", "random_forest", "gbm"]

    for model in ml_models:
        for group in ["A_price_only", "B_price_market", "C_price_market_covid", "D_all_features"]:
            aug = frame_for(model, group)
            if aug.empty:
                continue
            # vs HAR price-history-only benchmark
            out.append(
                evaluate_nested(
                    har, aug, leg="volatility", label=f"{model}:{group}_vs_HAR",
                    actual_col="actual", pred_col="prediction",
                    var_actual_col="actual_var", var_pred_col="pred_var",
                )
            )
        # nested COVID vs price-only within the ML family
        base = frame_for(model, "A_price_only")
        for group in ["C_price_market_covid", "D_all_features"]:
            aug = frame_for(model, group)
            if base.empty or aug.empty:
                continue
            out.append(
                evaluate_nested(
                    base, aug, leg="volatility", label=f"{model}:{group}_vs_A",
                    actual_col="actual", pred_col="prediction",
                    var_actual_col="actual_var", var_pred_col="pred_var",
                )
            )

    result = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if not result.empty:
        result.insert(0, "split_scheme", scheme_label)
    return result


def evaluate_neural_volatility_leg(exposure: pd.DataFrame, scheme_suffix: str) -> pd.DataFrame:
    """Same nested H2 evaluation for the neural robustness leg. Predictions are
    seed-averaged (per Date/Ticker/model/group) before evaluation."""
    path = config.PROCESSED_DIR / f"volatility_neural_predictions{scheme_suffix}.csv"
    if not path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(path, parse_dates=["Date"])
    scheme_label = _scheme_label(raw, scheme_suffix)
    raw = raw[raw["split"].eq("test")].copy()
    avg = (
        raw.groupby(["Date", "Ticker", "model", "feature_group"], as_index=False)
        .agg(actual=("actual", "first"), prediction=("prediction", "mean"),
             pred_vol=("pred_vol", "mean"), actual_vol=("actual_vol", "first"),
             actual_var=("actual_var", "first"))
    )
    avg["pred_var"] = avg["pred_vol"] ** 2
    avg = _tag(avg, exposure)
    cols = ["Date", "Ticker", "subperiod", "exposure_group", "actual_vol", "pred_vol", "actual_var", "pred_var"]

    def frame_for(model, group):
        sub = avg[avg["model"].eq(model) & avg["feature_group"].eq(group)][cols].copy()
        return sub.rename(columns={"actual_vol": "actual", "pred_vol": "prediction"})

    out = []
    for model in sorted(avg["model"].unique()):
        base = frame_for(model, "A_price_only")
        for group in ["C_price_market_covid", "D_all_features"]:
            aug = frame_for(model, group)
            if base.empty or aug.empty:
                continue
            out.append(
                evaluate_nested(
                    base, aug, leg="volatility", label=f"neural_{model}:{group}_vs_A",
                    actual_col="actual", pred_col="prediction",
                    var_actual_col="actual_var", var_pred_col="pred_var",
                )
            )
    result = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if not result.empty:
        result.insert(0, "split_scheme", scheme_label)
    return result


def main() -> None:
    config.ensure_directories()
    exposure = _exposure_map()

    ret = evaluate_return_leg(exposure)
    ret_path = config.TABLES_DIR / "forecast_eval_return.csv"
    ret.to_csv(ret_path, index=False)

    # Discover every saved prediction variant (default, in_shock, covid-lag
    # sensitivity runs, ...) rather than hardcoding scheme suffixes.
    suffixes = sorted(
        p.stem.removeprefix("volatility_predictions")
        for p in config.PROCESSED_DIR.glob("volatility_predictions*.csv")
    )
    vol_frames = []
    for suffix in suffixes:
        vol_frames.append(evaluate_volatility_leg(exposure, suffix))
        # Neural robustness leg: same nested H2 evaluation, concatenated in so it
        # shares the volatility output table and downstream reporting.
        vol_frames.append(evaluate_neural_volatility_leg(exposure, suffix))
    vol = pd.concat([f for f in vol_frames if not f.empty], ignore_index=True)
    vol_path = config.TABLES_DIR / "forecast_eval_volatility.csv"
    vol.to_csv(vol_path, index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("=== RETURN LEG (H1): COVID model vs naive-zero, pooled test ===")
    r = ret[(ret["comparison"].str.contains("_vs_naive")) & (ret["subperiod"].eq("all")) & (ret["exposure_group"].eq("all"))]
    print(r[["comparison", "n", "oos_r2_aug_vs_restricted", "cw_tstat", "cw_pvalue_one_sided", "hit_rate_aug", "pt_pvalue"]].round(4).to_string(index=False))

    print("\n=== VOLATILITY LEG (H2): COVID(C/D) vs price-only(A), by scheme/exposure ===")
    v = vol[(vol["comparison"].str.contains("_vs_A")) & (vol["subperiod"].eq("all"))]
    print(v[["split_scheme", "comparison", "exposure_group", "n", "oos_r2_aug_vs_restricted", "cw_tstat", "cw_pvalue_one_sided"]].round(4).to_string(index=False))

    print("\n=== VOLATILITY LEG: ML(D) vs HAR benchmark, in-shock by year ===")
    vh = vol[(vol["split_scheme"].eq("in_shock")) & (vol["comparison"].str.contains("D_all_features_vs_HAR")) & (vol["exposure_group"].eq("all"))]
    print(vh[["comparison", "subperiod", "n", "oos_r2_aug_vs_restricted", "cw_tstat", "cw_pvalue_one_sided", "qlike_aug", "qlike_restricted"]].round(4).to_string(index=False))

    neural = vol[vol["comparison"].str.startswith("neural_")]
    if not neural.empty:
        print("\n=== NEURAL ROBUSTNESS LEG (H2): COVID(C/D) vs price-only(A), pooled test ===")
        nv = neural[(neural["subperiod"].eq("all")) & (neural["exposure_group"].eq("all"))]
        print(nv[["split_scheme", "comparison", "n", "oos_r2_aug_vs_restricted", "cw_tstat", "cw_pvalue_one_sided"]].round(4).to_string(index=False))

    print(f"\nReturn-leg eval: {ret_path}")
    print(f"Volatility-leg eval: {vol_path}")


if __name__ == "__main__":
    main()
