"""Alpha Vantage — free tier TIME_SERIES_DAILY (no adjusted, but all other fields OK)."""
import requests, pandas as pd, time

API_KEY = "6QMUKBGTU0LZJSIC"
TICKERS = ['SPY','QQQ','MRNA','PFE','JNJ','AZN','NVAX','GILD','MRK','ABBV','BMY','LLY','BNTX','XLV','IBB','XBI']
OUTPUT = r"G:\GenAI\Datasets\yfinance\vaccine_stocks_2018_2023_av.csv"

dfs = []
for i, t in enumerate(TICKERS):
    print(f"[{i+1}/16] {t}...", end=" ", flush=True)
    try:
        r = requests.get("https://www.alphavantage.co/query", params={
            "function": "TIME_SERIES_DAILY",
            "symbol": t,
            "outputsize": "full",
            "apikey": API_KEY
        }, timeout=30)
        data = r.json()
        ts = data.get("Time Series (Daily)", {})
        if not ts:
            msg = data.get("Note", data.get("Information", str(data)[:80]))
            print(f"ERR: {msg}")
            time.sleep(13)
            continue
        rows = []
        for d, v in ts.items():
            if "2018-01-01" <= d <= "2023-12-31":
                rows.append({"Date": d, "Ticker": t,
                    "Open": float(v["1. open"]), "High": float(v["2. high"]),
                    "Low": float(v["3. low"]), "Close": float(v["4. close"]),
                    "Adjusted Close": float(v["4. close"]),  # unadj; use yfinance later for adj if needed
                    "Volume": int(v["5. volume"])})
        dfs.append(pd.DataFrame(rows))
        print(f"{len(rows)} rows OK")
    except Exception as e:
        print(f"EXC: {e}")
    time.sleep(13)

if dfs:
    r = pd.concat(dfs).sort_values(["Ticker","Date"]).reset_index(drop=True)
    r.to_csv(OUTPUT, index=False)
    print(f"\nDone: {len(r):,} rows, {r['Ticker'].nunique()} tickers -> {OUTPUT}")
    print(f"Range: {r['Date'].min()} to {r['Date'].max()}")
