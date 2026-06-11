from __future__ import annotations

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
        frames.append(one[["Date", f"{ticker}_return_1d", f"{ticker}_return_5d"]])

    if not frames:
        raise ValueError("No market ticker data found.")

    market = frames[0]
    for frame in frames[1:]:
        market = market.merge(frame, on="Date", how="outer")
    return market.sort_values("Date").reset_index(drop=True)


def add_event_features(panel: pd.DataFrame, events: pd.DataFrame, window: int = 2) -> pd.DataFrame:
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
        in_window = indexed["trading_index"].between(event_idx - window, event_idx + window)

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
