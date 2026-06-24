# Group A All-Model Comparison

This experiment uses the existing engineered `A_price_only` feature group with a 10-trading-day input window. It does not use raw OHLCV levels as a replacement feature definition.

Neural and hybrid models are summarized across seeds 42-46. Deterministic models are fitted once. Recurrent-to-Transformer hybrids pass the full recurrent output sequence into the Transformer encoder.

| Rank | Model | Family | Seeds | Mean RMSE | RMSE SD | Median RMSE | Delta vs naive zero | Win rate vs naive | Parameters |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | naive_zero | naive | 1 | 0.060360 | 0.000000 | 0.060360 | 0.000000 | 0.00 |  |
| 2 | lasso | ml | 1 | 0.061087 | 0.000000 | 0.061087 | 0.000727 | 0.00 |  |
| 3 | naive_train_mean | naive | 1 | 0.061087 | 0.000000 | 0.061087 | 0.000727 | 0.00 |  |
| 4 | gru_transformer | hybrid | 5 | 0.061376 | 0.000039 | 0.061372 | 0.001016 | 0.00 | 115969 |
| 5 | lstm_transformer | hybrid | 5 | 0.061474 | 0.000305 | 0.061457 | 0.001113 | 0.00 | 121025 |
| 6 | transformer | neural | 5 | 0.061555 | 0.000311 | 0.061455 | 0.001195 | 0.00 | 101697 |
| 7 | extra_trees | ml | 1 | 0.061974 | 0.000000 | 0.061974 | 0.001614 | 0.00 |  |
| 8 | gru | neural | 5 | 0.062399 | 0.000561 | 0.062475 | 0.002038 | 0.00 | 40193 |
| 9 | lstm | neural | 5 | 0.062520 | 0.000496 | 0.062422 | 0.002159 | 0.00 | 53569 |
| 10 | random_forest | ml | 1 | 0.062777 | 0.000000 | 0.062777 | 0.002417 | 0.00 |  |
| 11 | gradient_boosting | ml | 1 | 0.063532 | 0.000000 | 0.063532 | 0.003172 | 0.00 |  |
| 12 | hist_gradient_boosting | ml | 1 | 0.065319 | 0.000000 | 0.065319 | 0.004959 | 0.00 |  |
| 13 | decision_tree | ml | 1 | 0.065666 | 0.000000 | 0.065666 | 0.005306 | 0.00 |  |

## Conclusion

Best mean test RMSE: `0.060360` from `naive_zero`.

Naive zero remains the best model on mean test RMSE. The recurrent-to-Transformer hybrids do not create a robust forecasting improvement for Group A.

Generated outputs:

- `outputs/tables/group_a_all_models_results.csv`
- `outputs/tables/group_a_all_models_summary.csv`
- `outputs/tables/group_a_all_models_training_history.csv`
- `data/processed/group_a_all_models_predictions.csv`
- `outputs/figures/interactive/group_a_all_models_test_rmse.html`
- `outputs/figures/interactive/group_a_all_models_delta_vs_naive.html`
- `outputs/figures/interactive/group_a_all_models_neural_seed_distribution.html`
- `outputs/figures/interactive/group_a_all_models_loss_curves.html`
- `outputs/figures/group_a_all_models_test_rmse.png`
