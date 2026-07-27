"""Direct Yahoo Finance CSV download — no yfinance dependency."""
import requests, pandas as pd, time
from datetime import datetime

TICKERS = ['SPY','QQQ','MRNA','PFE','JNJ','AZN','NVAX','GILD','MRK','ABBV','BMY','LLY','BNTX','XLV','IBB','XBI']
OUTPUT = r"G:\GenAI\Datasets\yfinance\vaccine_stocks_2018_2023.csv"

# Convert dates to Unix timestamps
t1 = int(datetime(2018, 1, 1).timestamp())
t2 = int(datetime(2023, 12, 31).timestamp())

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

dfs = []
for i, t in enumerate(TICKERS):
    print(f"[{i+1}/16] {t}...", end=" ", flush=True)
    url = f"https://query1.finance.yahoo.com/v7/finance/download/{t}?period1={t1}&period2={t2}&interval=1d&events=history&includeAdjustedClose=true"
    try:
        r = requests.get(url, headers=headers, timeout=30)
        if r.status_code != 200:
            print(f"HTTP {r.status_code}: {r.text[:80]}")
            time.sleep(5)
            continue
        # Parse CSV
        lines = r.text.strip().split('\n')
        if len(lines) < 2:
            print("EMPTY")
            continue
        rows = []
        for line in lines[1:]:  # skip header
            parts = line.split(',')
            if len(parts) >= 7:
                dt = parts[0]
                if "2018-01-01" <= dt <= "2023-12-31":
                    rows.append({
                        "Date": dt, "Ticker": t,
                        "Open": float(parts[1]), "High": float(parts[2]),
                        "Low": float(parts[3]), "Close": float(parts[4]),
                        "Adjusted Close": float(parts[5]),
                        "Volume": int(parts[6])
                    })
        dfs.append(pd.DataFrame(rows))
        print(f"{len(rows)} rows OK")
    except Exception as e:
        print(f"ERR: {e}")
    time.sleep(4)

if dfs:
    r = pd.concat(dfs).sort_values(["Ticker","Date"]).reset_index(drop=True)
    r.to_csv(OUTPUT, index=False)
    print(f"\nDone: {len(r):,} rows, {r['Ticker'].nunique()} tickers -> {OUTPUT}")
    print(f"Range: {r['Date'].min()} to {r['Date'].max()}")
