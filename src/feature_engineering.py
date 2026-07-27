from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


PRICE_FEATURES = [
    "return_1d",
    "return_3d",
    "return_5d",
    "return_10d",
    "return_20d",
    "volatility_5d",
    "volatility_10d",
    "volatility_20d",
    "ma_ratio_5d",
    "ma_ratio_10d",
    "ma_ratio_20d",
    "volume_change_1d",
    "volume_change_5d",
]

MARKET_FEATURES = [
    "SPY_return_1d",
    "SPY_return_5d",
    "QQQ_return_1d",
    "QQQ_return_5d",
    "XLV_return_1d",
    "XLV_return_5d",
]

EVENT_FEATURES = [
    "pandemic_event_window",
    "vaccine_result_event_window",
    "vaccine_authorization_event_window",
    "vaccine_approval_event_window",
    "company_specific_event_window",
    "positive_event_window",
    "negative_or_uncertain_event_window",
]

# --- Volatility leg (design v2) ---------------------------------------------
# Range-based realized-volatility target and predictors derived from the daily
# OHLCV already stored. All names below are strictly forward-looking targets or
# strictly backward-looking (info available at date t) predictors. See
# paper/design_v2_volatility_and_evaluation.md sections 2-3.

VOL_HORIZON = 5  # forward realized-vol horizon (matches target_next_5d_return)

# HAR-RV predictors (Corsi 2009): realized vol at daily / weekly / monthly scale.
# These are the price/return-history-only "Group A" baseline for the vol leg.
VOL_HAR_FEATURES = ["har_rv_1d", "har_rv_5d", "har_rv_22d"]

# Existing rolling return-volatility features double as extra price-only vol
# predictors, so Group A for the vol leg = HAR terms + these.
VOL_PRICE_FEATURES = VOL_HAR_FEATURES + [
    "volatility_5d",
    "volatility_10d",
    "volatility_20d",
]

# Realized volatility of the market/sector ETFs (Group B add-on for vol leg).
VOL_MARKET_FEATURES = ["SPY_rv_5d", "QQQ_rv_5d", "XLV_rv_5d"]

# Forward realized-volatility target and its log transform (modeled in log
# space because realized vol is right-skewed / approximately lognormal).
VOL_VAR_TARGET = "target_fwd_var_5d"
VOL_TARGET = "target_fwd_vol_5d"
LOG_VOL_TARGET = "log_target_fwd_vol_5d"

# Daily realized-variance proxies (per-row) used to build the target + HAR terms.
REALIZED_VOL_COLUMNS = ["rv_gk", "rv_park", "rv_daily"]


def _parkinson_variance(high: pd.Series, low: pd.Series) -> pd.Series:
    """Parkinson (1980) daily variance proxy from the High/Low range."""
    log_hl = np.log(high / low)
    return (1.0 / (4.0 * np.log(2.0))) * log_hl.pow(2)


def _garman_klass_variance(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """Garman-Klass (1980) daily variance proxy from OHLC (more efficient)."""
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)
    return 0.5 * log_hl.pow(2) - (2.0 * np.log(2.0) - 1.0) * log_co.pow(2)


def add_realized_volatility_features(companies: pd.DataFrame) -> pd.DataFrame:
    """Add per-ticker realized-volatility proxies, HAR predictors, and the
    forward realized-volatility target to a per-company price panel.

    Assumes `companies` is already sorted by (Ticker, Date) and holds raw OHLC.
    All operations are grouped by Ticker so nothing leaks across tickers.
    """
    out = companies.copy()
    group = out.groupby("Ticker", group_keys=False)

    # Daily variance proxies. Garman-Klass can go slightly negative on tiny
    # ranges; fall back to Parkinson (always >= 0) in that case, then floor.
    gk = _garman_klass_variance(out["Open"], out["High"], out["Low"], out["Close"])
    park = _parkinson_variance(out["High"], out["Low"])
    gk = gk.where(gk > 0, park)
    floor = 1e-10
    out["rv_gk"] = gk.clip(lower=floor)
    out["rv_park"] = park.clip(lower=floor)
    out["rv_daily"] = np.sqrt(out["rv_gk"])  # daily realized volatility (level)

    rv_daily = out.groupby("Ticker")["rv_daily"]
    # HAR predictors: info available at date t (current day + trailing means).
    out["har_rv_1d"] = out["rv_daily"]
    out["har_rv_5d"] = rv_daily.transform(lambda s: s.rolling(5).mean())
    out["har_rv_22d"] = rv_daily.transform(lambda s: s.rolling(22).mean())

    # Forward realized variance over the next VOL_HORIZON trading days:
    # sum of rv_{t+1} .. rv_{t+H}. Strictly forward-looking (no rv_t).
    rv_gk = out.groupby("Ticker")["rv_gk"]
    fwd_var = rv_gk.transform(
        lambda s: s.shift(-1).rolling(VOL_HORIZON).sum().shift(-(VOL_HORIZON - 1))
    )
    out[VOL_VAR_TARGET] = fwd_var
    out[VOL_TARGET] = np.sqrt(fwd_var)
    out[LOG_VOL_TARGET] = np.log(out[VOL_TARGET])
    return out


def _normalize_price_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(col).strip() for col in out.columns]
    if "Adj Close" in out.columns and "Adjusted Close" not in out.columns:
        out = out.rename(columns={"Adj Close": "Adjusted Close"})
    out["Date"] = pd.to_datetime(out["Date"])
    for col in ["Open", "High", "Low", "Close", "Adjusted Close", "Volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def build_price_features(raw_prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = _normalize_price_columns(raw_prices)
    market = _build_market_features(prices)

    companies = prices[prices["Ticker"].isin(config.COMPANY_TICKERS)].copy()
    companies = companies.sort_values(["Ticker", "Date"])
    group = companies.groupby("Ticker", group_keys=False)

    for window in [1, 3, 5, 10, 20]:
        companies[f"return_{window}d"] = group["Adjusted Close"].pct_change(window)

    daily_return = group["Adjusted Close"].pct_change()
    companies["volatility_5d"] = daily_return.groupby(companies["Ticker"]).rolling(5).std().reset_index(level=0, drop=True)
    companies["volatility_10d"] = daily_return.groupby(companies["Ticker"]).rolling(10).std().reset_index(level=0, drop=True)
    companies["volatility_20d"] = daily_return.groupby(companies["Ticker"]).rolling(20).std().reset_index(level=0, drop=True)

    for window in [5, 10, 20]:
        ma = group["Adjusted Close"].rolling(window).mean().reset_index(level=0, drop=True)
        companies[f"ma_ratio_{window}d"] = companies["Adjusted Close"] / ma

    companies["volume_change_1d"] = group["Volume"].pct_change()
    companies["volume_change_5d"] = group["Volume"].transform(
        lambda volume: volume / volume.shift(1).rolling(5).mean() - 1
    )
    companies["target_next_5d_return"] = group["Adjusted Close"].shift(-5) / companies["Adjusted Close"] - 1

    # Volatility leg: range-based realized-vol proxies, HAR predictors, and the
    # forward realized-vol target (all grouped by Ticker; see design v2).
    companies = add_realized_volatility_features(companies)

    companies = companies.merge(market, on="Date", how="left")
    return companies, market


def _build_market_features(prices: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for ticker in config.CORE_MARKET_TICKERS:
        one = prices[prices["Ticker"].eq(ticker)].copy().sort_values("Date")
        if one.empty:
            continue
        one[f"{ticker}_return_1d"] = one["Adjusted Close"].pct_change(1)
        one[f"{ticker}_return_5d"] = one["Adjusted Close"].pct_change(5)
        # Realized volatility of the ETF (Garman-Klass daily proxy, 5-day mean),
        # the market-level analogue of the pharma HAR terms. Info available at t.
        gk = _garman_klass_variance(one["Open"], one["High"], one["Low"], one["Close"])
        park = _parkinson_variance(one["High"], one["Low"])
        gk = gk.where(gk > 0, park).clip(lower=1e-10)
        one[f"{ticker}_rv_daily"] = np.sqrt(gk)
        one[f"{ticker}_rv_5d"] = one[f"{ticker}_rv_daily"].rolling(5).mean()
        frames.append(
            one[["Date", f"{ticker}_return_1d", f"{ticker}_return_5d", f"{ticker}_rv_5d"]]
        )

    if not frames:
        raise ValueError("No market ticker data found.")

    market = frames[0]
    for frame in frames[1:]:
        market = market.merge(frame, on="Date", how="outer")
    return market.sort_values("Date").reset_index(drop=True)


def add_event_features(
    panel: pd.DataFrame, events: pd.DataFrame, window: int = 2, causal: bool = True
) -> pd.DataFrame:
    """Flag trading days inside an event window.

    With ``causal=True`` (the default, and the only setting valid for predictive
    features) a day is flagged only on the event day and the ``window`` trading
    days *after* it. A symmetric window would set the dummy to 1 before the event
    had happened, letting a model at date t know that an announcement arrives at
    t+1 or t+2 — look-ahead bias, and a violation of the project rule that inputs
    at date t use only information available on or before t.

    ``causal=False`` restores the symmetric [-window, +window] window. It is kept
    only to reproduce the pre-fix results for comparison; do not use it to build
    model inputs.
    """
    out = panel.copy()
    for col in EVENT_FEATURES:
        out[col] = 0

    trading_days = out[["Date"]].drop_duplicates().sort_values("Date").reset_index(drop=True)
    trading_days["trading_index"] = range(len(trading_days))

    indexed = out.merge(trading_days, on="Date", how="left")

    for _, event in events.iterrows():
        event_date = pd.Timestamp(event["event_date"])
        event_day = trading_days[trading_days["Date"].ge(event_date)].head(1)
        if event_day.empty:
            continue
        event_idx = int(event_day["trading_index"].iloc[0])
        start_idx = event_idx if causal else event_idx - window
        in_window = indexed["trading_index"].between(start_idx, event_idx + window)

        affected = str(event["affected_company"])
        if affected.lower() == "all":
            affected_mask = True
        else:
            affected_set = {item.strip() for item in affected.split(",")}
            affected_mask = indexed["Ticker"].isin(affected_set)

        mask = in_window & affected_mask
        event_type = str(event["event_type"])
        direction = str(event["event_direction"])

        type_col = f"{event_type}_event_window"
        if type_col in out.columns:
            indexed.loc[mask, type_col] = 1
        if affected.lower() != "all":
            indexed.loc[mask, "company_specific_event_window"] = 1
        if direction == "positive":
            indexed.loc[mask, "positive_event_window"] = 1
        if direction == "negative_or_uncertain":
            indexed.loc[mask, "negative_or_uncertain_event_window"] = 1

    return indexed.drop(columns=["trading_index"])
