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
- 2026-06-11: Added baseline model experiments for naive zero, naive train mean, Lasso, and Random Forest across feature groups A-D. Saved results, Lasso coefficients, Random Forest importances, and baseline figures under ignored `outputs/`.
- 2026-06-11: Added interactive Plotly visualizations for feature correlations, target correlations, cumulative returns, COVID severity/vaccination, baseline RMSE, Random Forest importances, and event timeline.
- 2026-06-12: Added event-study pipeline using pre-event market-model estimation, AR/CAR calculations, grouped t-tests, and Plotly event-study figures.
- 2026-06-12: Added PyTorch LSTM sequence models for feature groups A-D, with 30-day ticker-level windows, early stopping, result tables, and HTML/PNG figures.
- 2026-06-14: Added PyTorch GRU sequence models using the same 30-day ticker-level setup as LSTM. The best GRU run still did not beat the zero-return naive baseline.
- 2026-06-14: Added advanced prediction robustness experiments: Transformer, neural hyperparameter sweep, direction classification, event-window CAR prediction, and cross-sectional ranking.
- 2026-06-14: Added tree ensemble experiments including Decision Tree, ExtraTrees, Gradient Boosting, and HistGradientBoosting. ExtraTrees performed best among this family but still did not beat zero-return naive RMSE.
- 2026-06-14: Added five sequential hybrid LSTM experiments: residual boosting, embedding+tree, CNN-LSTM, attention LSTM, and mixture-of-experts LSTM. CNN-LSTM came closest among hybrids but still did not beat zero-return naive RMSE.
- 2026-06-14: Added event-study robustness and target-horizon robustness checks. Event-study short-window signs are stable; zero-return naive remains lowest-RMSE across 1/5/10/20-day horizons.
- 2026-06-14: Added a reproducible DOCX paper builder and generated `paper/covid_pharma_stock_study_20260614.docx` as an ignored deliverable. Accessibility/structural checks passed; visual render QA was blocked because LibreOffice is unavailable in this environment.
- 2026-06-14: Added subperiod and rolling-origin regime evaluation to test whether the 2022-2023 post-acute test period hides COVID-period predictability. Results are nuanced: some tiny rolling-origin gains appear, but COVID/all-feature groups do not robustly dominate during acute COVID windows.
- 2026-06-14: Added all-model subperiod scoring across saved prediction files, including hybrids, tuned neural runs, direction classifiers, ranking models, event-window predictors, and naive zero. Calendar 2022 still favors naive zero; Calendar 2023/full 2022-2023 show only a microscopic tuned-GRU RMSE edge.
- 2026-06-17: Added a single-stock raw OHLCV debug experiment for PFE. Using only `Open`, `High`, `Low`, `Close`, `Adjusted Close`, and `Volume`, naive zero still had the lowest test RMSE, which confirms that raw price levels alone are not enough to explain the prediction failure.
- 2026-06-19: Added LSTM and GRU to the single-stock raw OHLCV debug. On PFE 30-day raw sequences, GRU had test RMSE 0.036440 and LSTM had 0.037936, both worse than zero-return RMSE 0.035648.
- 2026-06-22: Added a lookback-window sensitivity pipeline for 10/20/40/50/60-day inputs across naive, tabular ML, and sequence neural models. The best test RMSE was 0.060341 from a 10-day Transformer with price+market+COVID features, only slightly below naive zero at 0.060360.
- 2026-06-24: Completed targeted hidden-size robustness for 64+64, 128+128, and 128+64 recurrent architectures plus a five-seed follow-up. Larger GRUs often beat 64-unit GRUs, but no recurrent configuration beat naive zero in any follow-up seed.
- 2026-06-24: Ran all core models on the existing 10-day Group A price-only feature set, including LSTM-to-Transformer and GRU-to-Transformer hybrids across five seeds. GRU-to-Transformer was the strongest neural/hybrid model at mean RMSE 0.061376, but naive zero remained best at 0.060360.

## Remaining Work

- Review whether to add richer target diagnostics or alternative Random Forest tuning before final interpretation.
- Review the generated DOCX manually in Word or LibreOffice and polish wording/formatting for final submission.
- Decide whether to close this broad bootstrap ticket after manual paper review.
