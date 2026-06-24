# Ticket 0003: Group A All-Model Comparison

Status: closed
Priority: medium

Completed: 2026-06-24

## Goal

Run a controlled all-model comparison using the existing `A_price_only` engineered feature group.

## Scope

- Use a 10-trading-day input window.
- Run naive zero, naive train mean, Lasso, Random Forest, Decision Tree, ExtraTrees, Gradient Boosting, and HistGradientBoosting.
- Run standalone LSTM, GRU, and Transformer models.
- Add LSTM-to-Transformer and GRU-to-Transformer hybrids that pass the full recurrent output sequence into the Transformer.
- Run deterministic models once and neural models across seeds 42-46.
- Compare every model against same-window naive zero using test RMSE and supporting metrics.
- Generate CSV tables, row-level predictions, training histories, Plotly HTML, static PNG, and a paper summary.

## Guardrails

- Keep the existing Group A definition unchanged.
- Fit scalers on training data only.
- Preserve current standalone model hyperparameters.
- Do not pass only the final recurrent hidden state into the Transformer.
- Do not claim predictive usefulness from isolated seed-level wins.

## Completion Notes

- Implemented `src/group_a_all_models.py` without changing existing model implementations or Group A definitions.
- Ran eight deterministic naive/ML models and five neural/hybrid models across seeds 42-46.
- Added LSTM-to-Transformer and GRU-to-Transformer models that pass the full recurrent output sequence into the Transformer.
- Generated comprehensive CSV results, predictions, training histories, interactive Plotly figures, a static ranking plot, and a paper summary.
- GRU-to-Transformer was the strongest neural/hybrid model with mean RMSE 0.061376 and standard deviation 0.000039.
- Naive zero remained best at RMSE 0.060360; no neural or hybrid seed beat it.
