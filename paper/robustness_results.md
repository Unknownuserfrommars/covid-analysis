# Robustness Results Notes

## Purpose

These checks address two likely critiques:

1. The event-study findings might depend on one market benchmark or estimation window.
2. The weak prediction result might depend on choosing a 5-day return target.

## Commands

```powershell
python -m src.event_study_robustness
python -m src.target_horizon_robustness
```

## Event-Study Robustness

The robustness script varies:

- Market benchmark: SPY and XLV.
- Estimation window: `[-120,-10]`, `[-90,-10]`, `[-60,-5]`.
- Event window: `[-1,+1]`, `[-2,+2]`, `[-5,+5]`.

Generated outputs:

- `data/processed/event_study_robustness_car.csv`
- `outputs/tables/event_study_robustness_summary.csv`
- `outputs/figures/interactive/event_study_robustness_event_type.html`
- `outputs/figures/interactive/event_study_robustness_pandemic.html`

Preliminary finding:

- Pandemic-event CAR is consistently negative in short windows.
- The `[-1,+1]` pandemic result is significant under several specifications.
- Vaccine authorization CAR is consistently negative in `[-2,+2]`, with small sample size.
- Wider `[-5,+5]` windows are less stable, which is plausible because wider windows mix more unrelated market movement into the event estimate.

## Target-Horizon Robustness

The target-horizon script recomputes future returns for:

- 1 trading day.
- 5 trading days.
- 10 trading days.
- 20 trading days.

Models:

- Naive zero.
- Naive train mean.
- Lasso.
- ExtraTrees.

Generated outputs:

- `outputs/tables/target_horizon_results.csv`
- `outputs/figures/interactive/target_horizon_rmse.html`
- `outputs/figures/interactive/target_horizon_best_models.html`
- `outputs/figures/target_horizon_rmse.png`

Preliminary finding:

- The zero-return naive baseline has the lowest test RMSE at every tested horizon.
- RMSE naturally rises with horizon because longer-horizon returns have larger variance.
- The weak predictability conclusion is not specific to the 5-day target.

## Paper Interpretation

These robustness checks strengthen the final argument:

- The event-study evidence is reasonably robust in short event windows.
- The predictive-model weakness is robust across return horizons.
- COVID/vaccine events can have measurable immediate impact without producing stable out-of-sample return predictability.
