# Group A All-Model Comparison

Date: 2026-06-24

## Goal

Compare every core model on the existing engineered `A_price_only` feature group using a 10-trading-day input window.

## Models

- Naive zero and naive train mean.
- Lasso, Random Forest, Decision Tree, ExtraTrees, Gradient Boosting, and HistGradientBoosting.
- LSTM, GRU, and Transformer.
- LSTM-to-Transformer and GRU-to-Transformer hybrids.

Neural and hybrid models were run for seeds 42-46. The hybrids pass the complete recurrent output sequence into a two-layer Transformer encoder.

## Result

| Rank | Model | Mean test RMSE | RMSE SD |
|---:|---|---:|---:|
| 1 | naive zero | 0.060360 | 0.000000 |
| 2 | Lasso / train mean | 0.061087 | 0.000000 |
| 3 | GRU-to-Transformer | 0.061376 | 0.000039 |
| 4 | LSTM-to-Transformer | 0.061474 | 0.000305 |
| 5 | Transformer | 0.061555 | 0.000311 |

The hybrids outperform standalone recurrent models but do not beat naive zero in any seed.

## Outputs

- `outputs/tables/group_a_all_models_results.csv`
- `outputs/tables/group_a_all_models_summary.csv`
- `outputs/tables/group_a_all_models_training_history.csv`
- `data/processed/group_a_all_models_predictions.csv`
- `outputs/figures/interactive/group_a_all_models_test_rmse.html`
- `outputs/figures/interactive/group_a_all_models_delta_vs_naive.html`
- `outputs/figures/interactive/group_a_all_models_neural_seed_distribution.html`
- `outputs/figures/interactive/group_a_all_models_loss_curves.html`
- `outputs/figures/group_a_all_models_test_rmse.png`
- `paper/group_a_all_models_results.md`

## Lesson

Combining recurrence and attention improves neural ranking and seed stability for Group A, especially for GRU-to-Transformer, but architectural complexity still does not overcome the zero-return benchmark.
