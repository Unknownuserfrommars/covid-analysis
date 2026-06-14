# Robustness Checks

Date: 2026-06-14

## What Changed

Added:

- `src/event_study_robustness.py`
- `src/target_horizon_robustness.py`

## Commands

```powershell
python -m src.event_study_robustness
python -m src.target_horizon_robustness
```

## Outputs

Generated ignored outputs:

- `data/processed/event_study_robustness_car.csv`
- `outputs/tables/event_study_robustness_summary.csv`
- `outputs/figures/interactive/event_study_robustness_event_type.html`
- `outputs/figures/interactive/event_study_robustness_pandemic.html`
- `outputs/tables/target_horizon_results.csv`
- `outputs/figures/interactive/target_horizon_rmse.html`
- `outputs/figures/interactive/target_horizon_best_models.html`
- `outputs/figures/target_horizon_rmse.png`

## Findings

Event-study robustness:

- Pandemic CAR remains negative in short windows across SPY/XLV benchmarks and multiple estimation windows.
- Vaccine authorization CAR is consistently negative in `[-2,+2]`, though sample size is small.

Target-horizon robustness:

- Horizons tested: 1, 5, 10, 20 trading days.
- Zero-return naive remains the lowest-RMSE model at all tested horizons.

## Interpretation

The weak predictability result is not just a 5-day-target artifact. Event-study evidence remains the stronger empirical basis for market impact.
