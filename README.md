# COVID Pharma Stock Return Research

This repository studies whether COVID-related external shock variables improve pharmaceutical stock return prediction beyond historical price-based models.

This is an academic research project. It is not financial advice and not a trading bot.

## Current Pipeline

Raw local inputs are expected under `Datasets/`, which is ignored by git.

Build the first modeling dataset:

```powershell
python -m src.build_dataset
```

Expected generated outputs:

- `data/external/company_exposure.csv`
- `data/external/covid_events.csv`
- `data/processed/covid_us_features.csv`
- `data/processed/price_market_features.csv`
- `data/processed/modeling_dataset.csv`
- `outputs/tables/dataset_summary.csv`

Generated data and outputs are ignored by git.

Generate interactive Plotly figures:

```powershell
python -m src.plot_interactive
```

Interactive HTML figures are written to:

- `outputs/figures/interactive/`

Run the event study:

```powershell
python -m src.event_study
```

This writes abnormal-return tables under `data/processed/`, statistical summaries under `outputs/tables/`, and event-study figures under `outputs/figures/`.

To also attempt static PNG export:

```powershell
python -m src.event_study --png
```

Run LSTM sequence models:

```powershell
python -m src.models_lstm
```

This trains 30-trading-day sequence models for feature groups A-D and writes `outputs/tables/lstm_results.csv`, LSTM predictions/training history, and LSTM figures under `outputs/figures/`.

Run GRU sequence models:

```powershell
python -m src.models_gru
```

This uses the same 30-trading-day sequence setup as LSTM and writes `outputs/tables/gru_results.csv`, GRU predictions/training history, and GRU figures under `outputs/figures/`.

Run hybrid LSTM experiments:

```powershell
python -m src.models_hybrid_lstm
```

This runs five hybrid approaches in order: LSTM residual boosting, LSTM embeddings plus tree model, CNN-LSTM, attention LSTM, and mixture-of-experts LSTM. Outputs are written to `outputs/tables/hybrid_lstm_results.csv`, `data/processed/hybrid_lstm_predictions.csv`, and hybrid figures under `outputs/figures/`.

Run advanced prediction robustness experiments:

```powershell
python -m src.models_tree_ensembles
python -m src.models_transformer
python -m src.neural_tuning
python -m src.models_direction
python -m src.event_window_prediction
python -m src.cross_sectional_ranking
```

For longer GPU experiments:

```powershell
python -m src.models_transformer --device cuda
python -m src.neural_tuning --device cuda --full
```

These scripts test tree ensembles including Gradient Boosting, a small Transformer, tuned recurrent networks, direction classification, event-window CAR prediction, and cross-sectional ranking.

Run lookback-window sensitivity experiments:

```powershell
python -m src.lookback_window_experiments --lookbacks 10,20,40,50,60 --device cuda
```

This compares 10/20/40/50/60-trading-day windows across feature groups A-D and all core model families: naive baselines, Lasso, Random Forest, Decision Tree, ExtraTrees, Gradient Boosting, HistGradientBoosting, LSTM, GRU, and Transformer. It writes the comprehensive RMSE table to `outputs/tables/lookback_window_test_rmse_comprehensive.csv`, per-lookback RMSE tables to `outputs/tables/lookback_*d_test_rmse_by_model_feature_group.csv`, and Plotly figures under `outputs/figures/interactive/`.

Run targeted recurrent hidden-size robustness:

```powershell
python -m src.neural_hidden_size_robustness --device cuda
```

This compares controlled `64+64`, `128+128`, and tapered `128+64` LSTM/GRU architectures on four winner-focused scenarios. The script supports multi-seed follow-ups through `--seeds` and exact scenario/architecture selection through `--run-pairs`. Results are written to `outputs/tables/neural_hidden_size_*`, with Plotly figures under `outputs/figures/interactive/`.

Run every core model on the existing Group A engineered price features:

```powershell
python -m src.group_a_all_models --device cuda
```

This uses a 10-trading-day window and compares naive baselines, all tabular ML models, standalone LSTM/GRU/Transformer models, and LSTM-to-Transformer/GRU-to-Transformer hybrids. Neural and hybrid results are aggregated across seeds 42-46. Outputs use the `group_a_all_models` prefix under `outputs/tables/`, `data/processed/`, and `outputs/figures/`.

Run the one-stock raw-price debug experiment:

```powershell
python -m src.debug_single_stock_raw_price --ticker PFE
```

This isolates a single ticker and uses only raw OHLCV model inputs: `Open`, `High`, `Low`, `Close`, `Adjusted Close`, and `Volume`. `Date` and `Ticker` are kept as identifiers, not predictors. The default horizon is the project-standard 5-trading-day future return.

Run LSTM and GRU on that same one-stock raw-OHLCV setup:

```powershell
python -m src.debug_single_stock_raw_sequence --ticker PFE
```

This uses 30-trading-day sequences of the same six raw OHLCV inputs and writes raw-sequence neural results, predictions, training history, and Plotly figures under ignored `data/processed/` and `outputs/`.

Run paper robustness checks:

```powershell
python -m src.event_study_robustness
python -m src.target_horizon_robustness
python -m src.subperiod_evaluation
python -m src.subperiod_all_models
```

These check whether event-study results are stable across market benchmarks/estimation windows, whether predictive results change for 1/5/10/20-day return horizons, whether selected models differ across COVID market regimes, and whether every saved model prediction file changes by 2020-2023 subperiod.

Run the volatility-forecasting leg and nested forecast evaluation:

```powershell
python -m src.models_volatility --split-scheme default
python -m src.models_volatility --split-scheme in_shock
python -m src.models_volatility_neural --device cuda --split-scheme default
python -m src.models_volatility_neural --device cuda --split-scheme in_shock
python -m src.run_forecast_eval
```

The volatility leg predicts log forward 5-trading-day realized volatility built from Garman-Klass/Parkinson range proxies. `src.models_volatility` runs EWMA, GARCH(1,1), and HAR benchmarks plus Lasso/Ridge/Random Forest/GBM across feature groups A-D; the `in_shock` scheme tests on the 2020-2021 acute COVID window. `src.models_volatility_neural` adds LSTM/GRU/Transformer robustness runs across seeds 42-46. `src.run_forecast_eval` is a bolt-on over saved prediction files: it computes Campbell-Thompson out-of-sample R2 and Clark-West nested tests (Newey-West HAC, clustered by date) for both the return and volatility legs, broken out by subperiod and exposure group, and writes `outputs/tables/forecast_eval_return.csv` and `outputs/tables/forecast_eval_volatility.csv`. Findings are summarized in `paper/volatility_leg_results.md`.

Run the COVID reporting-lag sensitivity check and volatility-leg figures:

```powershell
python -m src.models_volatility --split-scheme in_shock --covid-lag 1
python -m src.models_volatility --split-scheme in_shock --covid-lag 2
python -m src.models_volatility --covid-lag 1
python -m src.models_volatility --covid-lag 2
python -m src.run_forecast_eval
python -m src.plot_volatility_leg
```

`--covid-lag N` shifts all COVID features back by N trading days within each ticker, testing whether the Group C/D volatility gains survive WHO/OWID reporting delays and revisions. `src.run_forecast_eval` automatically discovers and evaluates every saved prediction variant. `src.plot_volatility_leg` writes the Mincer-Zarnowitz summary table to `outputs/tables/forecast_eval_mz_summary.csv` and paper figures (forecast vs realized volatility, MZ scatter, OOS-R2 by subperiod and exposure) under `outputs/figures/interactive/`.

Build the DOCX paper draft:

```powershell
python .\tools\build_paper_docx.py
```

This writes `paper/covid_pharma_stock_study_20260614.docx`. To write a separate copy, use:

```powershell
python .\tools\build_paper_docx.py --out paper\covid_pharma_stock_study_20260614_subperiod.docx
```

The DOCX is treated as a generated paper deliverable and is ignored by git; the builder script is versioned.

## Price Data

If price data is missing or needs rebuilding:

```powershell
python .\tools\download_prices_yahoo_chart.py
```

This uses Yahoo Finance's chart JSON API and writes to:

- `Datasets/yfinance/vaccine_stocks_2018_2023.csv`

## Panel Design

The modeling dataset intentionally uses an unbalanced panel. `MRNA` and `BNTX` start later than the other tickers because their public trading histories begin later.

## Study Split

- Train: `2018-01-01` to `2020-12-31`
- Validation: `2021-01-01` to `2021-12-31`
- Test: `2022-01-01` to `2023-12-31`
