# First Modeling Dataset

Date: 2026-06-11

## What Changed

Added the first reproducible dataset build pipeline:

- `src/config.py`
- `src/metadata.py`
- `src/covid_data.py`
- `src/feature_engineering.py`
- `src/build_dataset.py`

Also added:

- `README.md`
- `requirements.txt`
- `paper/notes.md`

## Generated Outputs

Generated files are ignored by git:

- `data/external/company_exposure.csv`
- `data/external/covid_events.csv`
- `data/processed/covid_us_features.csv`
- `data/processed/market_features.csv`
- `data/processed/price_market_features.csv`
- `data/processed/modeling_dataset.csv`
- `outputs/tables/dataset_summary.csv`

## Dataset Summary

- Rows: 15,643.
- Company tickers: 11.
- Date range: `2018-01-31` to `2023-12-21`.
- Train rows: 7,415.
- Validation rows: 2,772.
- Test rows: 5,456.
- Duplicate `Date`/`Ticker` rows: 0.
- Missing required feature values: 0.

The panel is intentionally unbalanced:

- `MRNA` starts after its public trading history begins.
- `BNTX` starts after its public trading history begins.
- Early rows without enough rolling history are dropped from the modeling dataset.

## Feature Notes

- Price features are computed within ticker.
- Market features use `SPY`, `QQQ`, and `XLV`.
- COVID case/death severity comes from WHO daily U.S. data.
- Vaccination features use OWID daily U.S. data plus WHO vaccine uptake fallback.
- Event windows use +/- 2 trading days around manually curated events.

## Next Step

Implement baseline models and feature-group experiments.
