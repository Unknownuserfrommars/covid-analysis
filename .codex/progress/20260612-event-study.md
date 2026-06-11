# Event Study

Date: 2026-06-12

## What Changed

Added `src/event_study.py`.

Run command:

```powershell
python -m src.event_study
```

Optional PNG export:

```powershell
python -m src.event_study --png
```

## Method

- For each ticker-event pair, identify the first trading day on or after the event date.
- Estimate a market model over pre-event trading days `[-120,-10]`.
- Use SPY as the market proxy.
- Compute abnormal returns over `[-5,+5]`.
- Compute CAR over `[-1,+1]`, `[-2,+2]`, and `[-5,+5]`.
- Run one-sample t-tests of CAR against zero by event type, direction, and company exposure group.

## Outputs

Generated ignored outputs:

- `data/processed/event_study_daily_ar.csv`
- `data/processed/event_study_car.csv`
- `outputs/tables/event_study_summary.csv`
- `outputs/tables/event_study_market_model_params.csv`
- `outputs/figures/interactive/event_study_car_curves.html`
- `outputs/figures/interactive/event_study_car_by_type.html`
- `outputs/figures/interactive/event_study_timeline_car.html`
- `outputs/figures/interactive/event_study_car_heatmap.html`
- `outputs/figures/interactive/event_study_summary_by_type.html`

## Preliminary Result

- Daily AR rows: 330.
- CAR rows: 90.
- Market-model ticker-event pairs: 30.
- Pandemic events show significantly negative CAR in `[-1,+1]` in the current run.
- Some vaccine authorization/approval grouped tests are also negative, but group sizes are small.

## Interpretation

This supports the paper's two-part story: the ML baseline does not show stable short-horizon predictability, while event-study evidence still indicates immediate abnormal-return reactions around COVID/vaccine events.
