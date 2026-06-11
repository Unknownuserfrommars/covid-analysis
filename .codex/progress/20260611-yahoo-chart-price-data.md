# Yahoo Chart Price Data

Date: 2026-06-11

## What Changed

Added `tools/download_prices_yahoo_chart.py`, a downloader that uses Yahoo Finance's chart JSON API instead of the higher-level `yfinance` package or Yahoo CSV download endpoint.

## Why

The existing `Datasets/yfinance` scripts were vulnerable to yfinance/Yahoo CSV rate-limit and crumb/cookie failures. The chart API responded successfully during this session.

## Generated Dataset

Path:

- `Datasets/yfinance/vaccine_stocks_2018_2023.csv`

This path is intentionally ignored by git.

Validation:

- Rows: 23,463.
- Tickers: 16.
- Columns: `Date`, `Ticker`, `Open`, `High`, `Low`, `Close`, `Adjusted Close`, `Volume`.
- Null OHLCV values: 0.
- Duplicate `Date`/`Ticker` rows: 0.
- Overall date range: `2018-01-02` to `2023-12-29`.

Shorter histories are expected for:

- `MRNA`: starts `2018-12-07`.
- `BNTX`: starts `2019-10-10`.

## Follow-Up

Use this generated file as the source for stock and market price feature engineering unless a paid/official data source is later chosen.
