# Ticket 0001: Bootstrap Core Research Pipeline

Status: open
Priority: high

## Goal

Create the initial reproducible project structure and implement the required data acquisition and baseline modeling pipeline.

## Scope

- Create `src/`, `notebooks/`, `data/`, `outputs/`, and `paper/` structure when implementation begins.
- Add `requirements.txt`.
- Implement stock and market data download for the main Western pharma sample and market controls.
- Implement COVID data download and United States filtering.
- Create manual company exposure and event tables.
- Build price-only features, market features, COVID features, event features, and `target_next_5d_return`.
- Implement time-based train/validation/test split.
- Train naive, Lasso, and Random Forest baseline models across feature groups A-D.
- Save results tables and paper-friendly figures.

## Acceptance Criteria

- Pipeline can be run from a concise README command sequence.
- No data leakage from future observations into features.
- Outputs are generated under `outputs/`.
- Large data and generated artifacts remain ignored by git.

## Progress

- 2026-06-11: Added `tools/download_prices_yahoo_chart.py` as a yfinance fallback using Yahoo's chart JSON API. Generated `Datasets/yfinance/vaccine_stocks_2018_2023.csv` with 23,463 rows for 16 tickers. The generated dataset remains ignored by git.
- 2026-06-11: Added the first reproducible dataset build pipeline under `src/`. Generated company exposure labels, curated COVID/vaccine events, U.S. COVID features, stock/market price features, event-window features, and the first unbalanced-panel modeling dataset.

## Remaining Work

- Implement naive, Lasso, and Random Forest baselines across feature groups A-D.
- Save model comparison tables under `outputs/tables`.
- Generate required figures under `outputs/figures`.
- Add a concise methodology note after baseline results exist.
