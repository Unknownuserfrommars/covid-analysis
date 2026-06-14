# GRU Models

Date: 2026-06-14

## What Changed

Added `src/models_gru.py`.

Run command:

```powershell
python -m src.models_gru
```

## Method

- PyTorch GRU.
- Input shape: 30 trading days by feature count.
- Sequences are created within ticker only.
- Target is `target_next_5d_return` on the final day of the sequence.
- Feature scaling is fit on training rows only.
- Train/validation/test split follows the existing dataset split.
- Architecture: 2-layer GRU, hidden size 64, dropout 0.3, final linear head.
- Early stopping uses validation MSE loss.
- Seed is 42.
- CPU is the default device for stable local execution.

## Outputs

Generated ignored outputs:

- `outputs/tables/gru_results.csv`
- `outputs/tables/gru_training_history.csv`
- `data/processed/gru_predictions.csv`
- `outputs/figures/interactive/gru_loss_curves.html`
- `outputs/figures/interactive/gru_actual_vs_predicted.html`
- `outputs/figures/interactive/gru_model_rmse_comparison.html`
- `outputs/figures/gru_loss_curves.png`
- `outputs/figures/gru_actual_vs_predicted.png`
- `outputs/figures/gru_model_rmse_comparison.png`

## Preliminary Result

Best GRU test RMSE in this run:

- Feature Group C: about `0.06123`.

This is worse than the zero-return naive baseline at about `0.06036` and worse than the best LSTM run at about `0.06047`.

## Interpretation

The GRU robustness check reinforces the paper's core modeling result: short-horizon return prediction remains weak even with recurrent neural networks. This strengthens the distinction between event-window impact and forecastability.
