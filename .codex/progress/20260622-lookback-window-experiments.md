# Lookback-Window Sensitivity Experiments

Date: 2026-06-22

## Goal

Evaluate whether changing the sequence/lookback input range improves 5-day return prediction.

## Command

```powershell
python -m src.lookback_window_experiments --lookbacks 10,20,40,50,60 --device cuda
```

## Coverage

- Lookbacks: 10, 20, 40, 50, and 60 trading days.
- Feature groups: A price-only, B price+market, C price+market+COVID, D all features.
- Models: naive zero, naive train mean, Lasso, Random Forest, Decision Tree, ExtraTrees, Gradient Boosting, HistGradientBoosting, LSTM, GRU, and Transformer.

## Outputs

- `outputs/tables/lookback_window_test_rmse_comprehensive.csv`
- `outputs/tables/lookback_window_best_test_rmse_by_model_range.csv`
- `outputs/tables/lookback_*d_test_rmse_by_model_feature_group.csv`
- `outputs/tables/lookback_window_results.csv`
- `data/processed/lookback_window_predictions.csv`
- `outputs/figures/interactive/lookback_window_test_rmse.html`
- `outputs/figures/interactive/lookback_window_best_candidates.html`
- `outputs/figures/interactive/lookback_window_model_heatmap.html`
- `outputs/figures/interactive/lookback_window_family_best_rmse.html`
- `outputs/figures/interactive/lookback_window_best_deep_loss.html`
- `paper/lookback_window_results.md`

## Result

The best observed test RMSE is 0.060341 from the 10-day Transformer using feature group C. The zero-return baseline is 0.060360 for the same test rows, so the improvement is real but tiny.

## Lesson

Changing the input window can matter at the fourth or fifth decimal place, but it does not make return prediction robust. Larger input windows and richer feature groups can also destabilize sequence models, so future hidden-size experiments should be separate robustness checks rather than baseline replacements.
