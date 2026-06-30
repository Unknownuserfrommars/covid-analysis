"""No session hack — let yfinance handle everything. Longer delays."""
import yfinance as yf, pandas as pd, time

TICKERS = ['SPY','QQQ','MRNA','PFE','JNJ','AZN','NVAX','GILD','MRK','ABBV','BMY','LLY','BNTX','XLV','IBB','XBI']
OUTPUT = r"vaccine_stocks_2018_2023.csv"

dfs = []
for i, t in enumerate(TICKERS):
    print(f"[{i+1}/16] {t}...", end=" ", flush=True)
    try:
        df = yf.download(t, start="2018-01-01", end="2023-12-31", auto_adjust=False, progress=False)
        if df.empty:
            print("EMPTY")
            continue
        df["Ticker"] = t
        df = df.reset_index().rename(columns={"Adj Close": "Adjusted Close"})
        df["Date"] = df["Date"].dt.date
        dfs.append(df[["Date","Ticker","Open","High","Low","Close","Adjusted Close","Volume"]])
        print(f"{len(df)} rows OK")
    except Exception as e:
        print(f"ERR: {str(e)[:60]}")
    time.sleep(10 if i > 0 else 0)

if dfs:
    r = pd.concat(dfs).sort_values(["Ticker","Date"]).reset_index(drop=True)
    r.to_csv(OUTPUT, index=False)
    print(f"\nDone: {len(r):,} rows, {r['Ticker'].nunique()} tickers -> {OUTPUT}")
else:
    print("\nAll failed — Yahoo IP ban likely still active. Try again in 30 min.")
