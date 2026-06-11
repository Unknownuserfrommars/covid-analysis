"""Download daily OHLCV prices from Yahoo's chart API.

This avoids yfinance's higher-level request flow while still using Yahoo data.
It downloads one ticker at a time, writes per-ticker cache files, and then writes
one combined CSV with the columns expected by this project.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests


DEFAULT_TICKERS = [
    "MRNA",
    "BNTX",
    "PFE",
    "JNJ",
    "AZN",
    "NVAX",
    "GILD",
    "MRK",
    "ABBV",
    "BMY",
    "LLY",
    "SPY",
    "QQQ",
    "XLV",
    "IBB",
    "XBI",
]

REQUIRED_COLUMNS = [
    "Date",
    "Ticker",
    "Open",
    "High",
    "Low",
    "Close",
    "Adjusted Close",
    "Volume",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2023-12-31")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="Ticker symbols to download.",
    )
    parser.add_argument(
        "--output",
        default=r"Datasets\yfinance\vaccine_stocks_2018_2023.csv",
        help="Combined output CSV path.",
    )
    parser.add_argument(
        "--cache-dir",
        default=r"Datasets\yfinance\chart_cache",
        help="Directory for per-ticker CSV cache files.",
    )
    parser.add_argument("--sleep", type=float, default=1.5, help="Delay between tickers.")
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload tickers even if their cache files already exist.",
    )
    return parser.parse_args()


def to_unix_seconds(date_text: str) -> int:
    dt = datetime.strptime(date_text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def yahoo_chart_url(ticker: str, start: str, end: str, host: str) -> str:
    start_ts = to_unix_seconds(start)
    # Yahoo's period2 is exclusive, so add one day to include the requested end.
    end_dt = datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)
    end_ts = int(end_dt.replace(tzinfo=timezone.utc).timestamp())
    return (
        f"https://{host}/v8/finance/chart/{ticker}"
        f"?period1={start_ts}&period2={end_ts}"
        "&interval=1d&events=history%7Cdiv%7Csplit&includeAdjustedClose=true"
    )


def request_json(url: str, retries: int) -> dict:
    headers = {
        "Accept": "application/json,text/plain,*/*",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125 Safari/537.36"
        ),
    }
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code == 429:
                raise RuntimeError(f"HTTP 429 rate limit: {response.text[:120]}")
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:120]}")
            return response.json()
        except Exception as exc:
            last_error = exc
            wait = min(60, 2**attempt)
            print(f"retry {attempt}/{retries} after error: {exc}")
            time.sleep(wait)
    raise RuntimeError(f"request failed after {retries} retries: {last_error}")


def download_ticker(ticker: str, start: str, end: str, retries: int) -> pd.DataFrame:
    errors = []
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            data = request_json(yahoo_chart_url(ticker, start, end, host), retries)
            chart = data.get("chart", {})
            if chart.get("error"):
                raise RuntimeError(chart["error"])
            result = (chart.get("result") or [None])[0]
            if not result or not result.get("timestamp"):
                raise RuntimeError("empty chart result")

            quote = result["indicators"]["quote"][0]
            adjclose = result["indicators"].get("adjclose", [{}])[0].get("adjclose")
            rows = []
            for idx, ts in enumerate(result["timestamp"]):
                row = {
                    "Date": datetime.fromtimestamp(ts, timezone.utc).date().isoformat(),
                    "Ticker": ticker,
                    "Open": quote.get("open", [None])[idx],
                    "High": quote.get("high", [None])[idx],
                    "Low": quote.get("low", [None])[idx],
                    "Close": quote.get("close", [None])[idx],
                    "Adjusted Close": adjclose[idx] if adjclose else quote.get("close", [None])[idx],
                    "Volume": quote.get("volume", [None])[idx],
                }
                rows.append(row)

            df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
            df = df.dropna(subset=["Open", "High", "Low", "Close", "Adjusted Close"])
            df = df[(df["Date"] >= start) & (df["Date"] <= end)].copy()
            df["Volume"] = df["Volume"].fillna(0).astype("int64")
            return df
        except Exception as exc:
            errors.append(f"{host}: {exc}")
    raise RuntimeError("; ".join(errors))


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    cache_dir = Path(args.cache_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    failed = []
    for index, ticker in enumerate(args.tickers, start=1):
        cache_path = cache_dir / f"{ticker}_{args.start}_{args.end}.csv"
        print(f"[{index}/{len(args.tickers)}] {ticker}...", end=" ", flush=True)
        try:
            if cache_path.exists() and not args.force:
                df = pd.read_csv(cache_path)
                print(f"{len(df)} cached rows")
            else:
                df = download_ticker(ticker, args.start, args.end, args.retries)
                df.to_csv(cache_path, index=False)
                print(f"{len(df)} downloaded rows")
                time.sleep(args.sleep)
            if df.empty:
                raise RuntimeError("empty dataframe")
            frames.append(df[REQUIRED_COLUMNS])
        except Exception as exc:
            failed.append((ticker, str(exc)))
            print(f"FAILED: {exc}")

    if not frames:
        raise SystemExit("No data downloaded.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    combined.to_csv(output, index=False)

    print()
    print(f"Wrote {len(combined):,} rows for {combined['Ticker'].nunique()} tickers -> {output}")
    print(f"Date range: {combined['Date'].min()} to {combined['Date'].max()}")
    print("Rows per ticker:")
    print(combined.groupby("Ticker").size().to_string())
    if failed:
        print()
        print("Failed tickers:")
        for ticker, error in failed:
            print(f"- {ticker}: {error}")


if __name__ == "__main__":
    main()
