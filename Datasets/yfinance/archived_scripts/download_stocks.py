"""
Download stock data for COVID vaccine & biotech stocks + ETFs.
Downloads tickers one at a time with delays to avoid rate limiting.
Range: 2018-01-01 to 2023-12-31
"""

import yfinance as yf
import pandas as pd
import time
from datetime import datetime

TICKERS = [
    "MRNA", "BNTX", "PFE", "JNJ", "AZN", "NVAX",
    "GILD", "MRK", "ABBV", "BMY", "LLY",
    "SPY", "QQQ", "XLV", "IBB", "XBI",
]

START = "2018-01-01"
END = "2023-12-31"
OUTPUT = r"G:\GenAI\Datasets\yfinance\vaccine_stocks_2018_2023.csv"

all_data = []

for i, ticker in enumerate(TICKERS):
    print(f"[{i+1}/{len(TICKERS)}] Downloading {ticker}...", end=" ", flush=True)
    try:
        df = yf.download(ticker, start=START, end=END, auto_adjust=False, progress=False)
        if df.empty:
            print("NO DATA")
            continue
        df["Ticker"] = ticker
        df = df.reset_index()
        df = df.rename(columns={"Adj Close": "Adjusted Close"})
        cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Adjusted Close", "Volume"]
        df = df[cols]
        all_data.append(df)
        print(f"{len(df)} rows OK")
    except Exception as e:
        print(f"ERROR: {e}")
    time.sleep(2.0 if i > 0 else 0)  # delay between downloads

if not all_data:
    print("No data downloaded!")
    exit(1)

result = pd.concat(all_data, ignore_index=True)
result = result.sort_values(["Ticker", "Date"]).reset_index(drop=True)
result.to_csv(OUTPUT, index=False)

print(f"\nDone! {len(result):,} rows, {result['Ticker'].nunique()} tickers")
print(f"Range: {result['Date'].min().date()} to {result['Date'].max().date()}")
print(f"Rows per ticker:\n{result.groupby('Ticker').size().to_string()}")
