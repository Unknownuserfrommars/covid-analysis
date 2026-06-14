# Advanced Prediction Results Notes

## Purpose

These experiments test whether the weak baseline prediction result is merely due to model simplicity. They add:

- Hybrid LSTM variants.
- Transformer sequence regression.
- Tree ensembles including Decision Tree, ExtraTrees, Gradient Boosting, and HistGradientBoosting.
- Tuned LSTM/GRU variants.
- Direction classification.
- Event-window CAR prediction.
- Cross-sectional ranking.

## Commands

```powershell
python -m src.models_hybrid_lstm
python -m src.models_tree_ensembles
python -m src.models_transformer
python -m src.neural_tuning
python -m src.models_direction
python -m src.event_window_prediction
python -m src.cross_sectional_ranking
```

Optional longer GPU runs:

```powershell
python -m src.models_transformer --device cuda
python -m src.neural_tuning --device cuda --full
```

## Main Findings

The zero-return naive baseline remains essentially unbeaten on test RMSE.

Best observed RMSE values in the current run:

- Zero-return naive baseline: about `0.060360`.
- Best hybrid LSTM run: CNN-LSTM with Feature Group D, about `0.060405`.
- Best tuned neural run: about `0.060366`.
- Best LSTM run: about `0.060466`.
- Best Transformer run: about `0.060694`.
- Best GRU run: about `0.061234`.
- Best tree ensemble run: ExtraTrees with price plus market features, about `0.061220`.
- Best Gradient Boosting run: Feature Group C, about `0.062497`.

Direction classification is slightly more encouraging:

- Best test accuracy: about `0.515`.
- Best model: Random Forest classifier with price plus market features.
- ROC-AUC values remain only slightly above `0.5`.

Other target reframings:

- Event-window CAR prediction does not beat an event-mean baseline.
- Cross-sectional ranking has near-zero or negative test Spearman IC.

## Interpretation

Compute and model complexity are not the binding constraint in the current setup. This now holds across linear models, tree ensembles, recurrent neural models, hybrid LSTM variants, and a small Transformer. The stronger explanation is that 5-day stock returns are noisy and public COVID/vaccine information is incorporated quickly.

## Hybrid LSTM Details

Five hybrid LSTM variants were run sequentially:

1. LSTM plus residual boosting.
2. LSTM hidden embeddings plus tree model.
3. CNN-LSTM.
4. Attention LSTM.
5. Mixture-of-experts LSTM.

Best result:

- CNN-LSTM with Feature Group D, test RMSE about `0.060405`.

This is one of the closest results to the naive baseline, but it still does not beat it. The result is useful because it shows that even explicitly combining LSTM with local pattern extraction, residual tree correction, attention, and expert gating does not change the overall predictability conclusion.

For the final paper, these experiments should be framed as robustness checks that support the same story:

- Prediction is weak.
- Event-window impact is still measurable.
- Event study should carry the main empirical evidence about COVID shock effects.
