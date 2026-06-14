# All-Model Subperiod Scoring

Date: 2026-06-14

## What Changed

Added:

- `src/subperiod_all_models.py`
- `paper/all_model_subperiod_results.md`

Updated:

- `src/neural_tuning.py` to save row-level tuned neural predictions.
- `README.md`
- `paper/notes.md`
- `paper/robustness_results.md`
- `paper/subperiod_evaluation_results.md`
- `.codex/tickets/open/0001-bootstrap-core-pipeline.md`

## Commands

```powershell
python -m src.neural_tuning
python -m src.subperiod_all_models
```

## Outputs

Generated ignored outputs:

- `data/processed/neural_tuning_predictions.csv`
- `outputs/tables/subperiod_all_models_regression_results.csv`
- `outputs/tables/subperiod_all_models_classification_results.csv`
- `outputs/tables/subperiod_all_models_ranking_results.csv`
- `outputs/tables/subperiod_all_models_event_window_results.csv`
- `outputs/tables/subperiod_all_models_coverage.csv`
- `outputs/tables/subperiod_all_models_definitions.csv`
- `outputs/figures/interactive/subperiod_all_models_regression_best_rmse.html`
- `outputs/figures/interactive/subperiod_all_models_regression_facet_rmse.html`
- `outputs/figures/interactive/subperiod_all_models_regression_facet_rmse_strict_oos.html`
- `outputs/figures/interactive/subperiod_all_models_direction_accuracy.html`
- `outputs/figures/interactive/subperiod_all_models_ranking_ic.html`
- `outputs/figures/subperiod_all_models_best_rmse.png`

## Coverage

Scored:

- Baselines including naive zero.
- Tree ensembles.
- LSTM.
- GRU.
- Transformer.
- Tuned LSTM/GRU.
- Hybrid LSTM variants.
- Cross-sectional ranking scores.
- Direction classifiers.
- Ranking metrics.
- Event-window CAR predictors.

## Findings

- 2022 strict test rows: naive zero remains best, RMSE around `0.069753`.
- 2023 strict test rows: tuned GRU slightly beats naive zero, RMSE around `0.048816` vs `0.048901`.
- Full 2022-2023 strict test rows: tuned GRU slightly beats naive zero, RMSE around `0.060342` vs `0.060360`.
- Direction classification remains weak on true test rows; best post-acute accuracy is around `0.515`.
- Ranking remains weak on true test rows; full post-acute IC is near zero or negative.

## Caveat

This is exhaustive scoring of saved predictions, not exhaustive rolling-origin retraining of every neural and hybrid model. 2020/2021 saved-prediction scores overlap the original train/validation periods and should be labeled diagnostic.

## Plot Update

Added faceted bar charts after the user asked for every model within each period:

- Full diagnostic + strict test periods: `outputs/figures/interactive/subperiod_all_models_regression_facet_rmse.html`
- Strict original test periods only: `outputs/figures/interactive/subperiod_all_models_regression_facet_rmse_strict_oos.html`
