# Subperiod Evaluation

Date: 2026-06-14

## What Changed

Added:

- `src/subperiod_evaluation.py`
- `paper/subperiod_evaluation_results.md`

Updated:

- `README.md`
- `paper/notes.md`
- `paper/robustness_results.md`
- `tools/build_paper_docx.py`
- `.codex/tickets/open/0001-bootstrap-core-pipeline.md`

## Commands

```powershell
python -m src.subperiod_evaluation
```

## Outputs

Generated ignored outputs:

- `outputs/tables/subperiod_existing_prediction_results.csv`
- `outputs/tables/subperiod_rolling_origin_results.csv`
- `outputs/tables/subperiod_all_results.csv`
- `outputs/tables/subperiod_feature_deltas.csv`
- `outputs/tables/subperiod_regime_definitions.csv`
- `data/processed/subperiod_rolling_origin_predictions.csv`
- `outputs/figures/interactive/subperiod_existing_rmse.html`
- `outputs/figures/interactive/subperiod_rolling_origin_rmse.html`
- `outputs/figures/interactive/subperiod_feature_deltas.html`
- `outputs/figures/subperiod_rolling_origin_best_rmse.png`

## Findings

- COVID crash is very high-error; price-only Random Forest is best in rolling-origin RMSE.
- Acute COVID 2020 is also high-error; price+market ExtraTrees is best.
- Vaccine/reopening shows a tiny all-feature Lasso improvement.
- Omicron still favors zero-return naive.
- Post-acute 2022-2023 changes slightly under rolling-origin training through 2021: Random Forest with all features reaches RMSE around `0.06011`, slightly below zero-return naive around `0.06036`.

## Interpretation

The user's concern was valid: test-window choice matters. However, the added subperiod check produces nuance rather than a decisive prediction success. COVID/event features sometimes help by tiny margins, but the gains are not stable across regimes or model families. Event study remains the stronger evidence of COVID shock impact.

## DOCX Update

The original `paper/covid_pharma_stock_study_20260614.docx` was locked for writing, likely because it was open in Word/Preview. Added `--out` support to `tools/build_paper_docx.py` and generated:

- `paper/covid_pharma_stock_study_20260614_subperiod.docx`

QA for the updated DOCX:

- Accessibility audit: zero findings.
- Structural check: valid DOCX ZIP package, 8 tables, 6 inline figures.
- Visual render QA remains blocked because LibreOffice/`soffice` is unavailable.
