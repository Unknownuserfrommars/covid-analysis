# Hybrid LSTM Experiments

Date: 2026-06-14

## What Changed

Added `src/models_hybrid_lstm.py`.

Run command:

```powershell
python -m src.models_hybrid_lstm
```

## Methods

The script runs five methods sequentially:

1. LSTM plus residual boosting.
2. LSTM embeddings plus tree model.
3. CNN-LSTM.
4. Attention LSTM.
5. Mixture-of-experts LSTM.

Feature groups:

- `C_price_market_covid`.
- `D_all_features`.

## Outputs

Generated ignored outputs:

- `outputs/tables/hybrid_lstm_results.csv`
- `outputs/tables/hybrid_lstm_training_history.csv`
- `data/processed/hybrid_lstm_predictions.csv`
- `outputs/figures/interactive/hybrid_lstm_rmse_comparison.html`
- `outputs/figures/interactive/hybrid_lstm_rmse.html`
- `outputs/figures/interactive/hybrid_lstm_actual_vs_predicted.html`
- `outputs/figures/interactive/hybrid_lstm_loss_curves.html`
- `outputs/figures/hybrid_lstm_rmse.png`

## Result

Best hybrid result:

- CNN-LSTM with Feature Group D.
- Test RMSE: about `0.060405`.

This is close to but still slightly worse than the zero-return naive baseline at about `0.060360`.

## Interpretation

Hybridizing LSTM helped approach the naive baseline but did not beat it. The weak-predictability conclusion now survives residual boosting, embedding trees, convolutional sequence models, attention, and mixture-of-experts gating.
