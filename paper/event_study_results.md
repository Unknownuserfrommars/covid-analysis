# Event Study Results Notes

## Purpose

The event study complements the baseline ML results. The ML models ask whether future short-horizon returns are predictable. The event study asks whether known COVID/vaccine events generated abnormal returns around the event date.

## Method

For each ticker-event pair:

1. Identify the first trading day on or after the event date.
2. Estimate a market model over pre-event trading days `[-120,-10]`:

```text
R_stock = alpha + beta * R_SPY
```

3. Compute abnormal returns in the event window:

```text
AR = actual_stock_return - (alpha + beta * SPY_return)
```

4. Sum AR into CAR over:

- `[-1,+1]`
- `[-2,+2]`
- `[-5,+5]`

5. Test whether mean CAR differs from zero by event type and company group.

The estimation window is strictly before the event window, so event and post-event observations do not enter the market-model fit.

## Outputs

Generated tables:

- `data/processed/event_study_daily_ar.csv`
- `data/processed/event_study_car.csv`
- `outputs/tables/event_study_summary.csv`
- `outputs/tables/event_study_market_model_params.csv`

Generated interactive figures:

- `outputs/figures/interactive/event_study_car_curves.html`
- `outputs/figures/interactive/event_study_car_by_type.html`
- `outputs/figures/interactive/event_study_timeline_car.html`
- `outputs/figures/interactive/event_study_car_heatmap.html`
- `outputs/figures/interactive/event_study_summary_by_type.html`

## Preliminary Findings

The current run produced:

- 30 ticker-event market-model estimates.
- 330 daily abnormal-return observations.
- 90 CAR observations across three event windows.

Notable preliminary results:

- Pandemic events show significantly negative CAR over `[-1,+1]`.
- Pandemic effects are especially negative for vaccine-exposed firms in the current grouping.
- Vaccine authorization and approval groups also show negative CAR in some windows, but sample sizes are small.

## Paper Interpretation

The event-study result should be framed as evidence of immediate market reaction, not future predictability. Together with the ML baseline results, the story is:

- COVID/vaccine shocks had measurable event-window effects.
- Those effects do not necessarily translate into stable out-of-sample prediction of 5-day returns.
- This is consistent with noisy financial returns and rapid incorporation of public information into prices.

## Neural Sequence Extension Note

The LSTM and GRU extensions reinforce the same distinction. They use 30-day ticker-level sequences to predict `target_next_5d_return`, but they do not clearly beat the naive zero-return benchmark. The current best LSTM run is Feature Group C, with test RMSE around `0.06047`; the current best GRU run is also Feature Group C, with test RMSE around `0.06123`. Directional accuracy remains close to random.

For the final paper, these neural models should be described as robustness checks: even sequential neural models do not convert COVID/event information into stable short-horizon predictability. That strengthens the event-study framing, where the evidence is about immediate abnormal returns around known shock dates rather than forecasting future returns.

## Event-Conditioned Prediction Note

An additional event-window prediction experiment uses the event-study CAR table and leave-one-event-out validation. The aim is to test whether event metadata and company exposure can predict event-window CAR directly.

Current result:

- A simple event-mean baseline has lower RMSE than Ridge or Random Forest models using event metadata.
- This result is unsurprising because there are only 90 CAR observations across seven events and three windows.
- The event-study evidence should therefore remain descriptive/inferential rather than be reframed as a reliable event-CAR prediction model.

This reinforces the final interpretation: event study is the right tool for measuring realized impact, while prediction remains weak even when the target is narrowed to event windows.
