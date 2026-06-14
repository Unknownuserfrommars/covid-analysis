# Hybrid LSTM Results Notes

## Purpose

These experiments test whether combining LSTM with other modeling ideas can recover predictive signal missed by simpler sequence models.

## Methods

The hybrid script runs five methods sequentially:

1. LSTM plus residual boosting.
2. LSTM embeddings plus tree model.
3. CNN-LSTM.
4. Attention LSTM.
5. Mixture-of-experts LSTM.

The experiments use Feature Groups C and D because these are the most relevant external-shock feature sets:

- C: price, market, and COVID features.
- D: price, market, COVID, event-window, and company exposure features.

## Command

```powershell
python -m src.models_hybrid_lstm
```

## Outputs

- `outputs/tables/hybrid_lstm_results.csv`
- `outputs/tables/hybrid_lstm_training_history.csv`
- `data/processed/hybrid_lstm_predictions.csv`
- `outputs/figures/interactive/hybrid_lstm_rmse_comparison.html`
- `outputs/figures/interactive/hybrid_lstm_rmse.html`
- `outputs/figures/interactive/hybrid_lstm_actual_vs_predicted.html`
- `outputs/figures/interactive/hybrid_lstm_loss_curves.html`
- `outputs/figures/hybrid_lstm_rmse.png`

## Results

Best hybrid result:

- CNN-LSTM with Feature Group D.
- Test RMSE: about `0.060405`.
- Directional accuracy: about `0.493`.

Other close results:

- CNN-LSTM with Feature Group C: RMSE about `0.060617`.
- LSTM embeddings plus tree model with Feature Group C: RMSE about `0.060637`.
- LSTM residual boosting with Feature Group C: RMSE about `0.060847`.

The zero-return naive baseline remains slightly better, with RMSE about `0.060360`.

## Interpretation

The hybrid models got very close, but they still did not create a robust predictive win. This is important for the final paper because it rules out a simple objection: the weak ML results are not merely because the model class was too simple.

The paper can now say that the prediction conclusion is robust across:

- Linear models.
- Tree ensembles.
- LSTM and GRU.
- Transformer.
- Hybrid LSTM variants.

That strengthens the case for using event study as the main method for measuring COVID/vaccine market impact.
