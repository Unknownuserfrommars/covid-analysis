# LSTM Models

Date: 2026-06-12

## What Changed

Added `src/models_lstm.py`.

Run command:

```powershell
python -m src.models_lstm
```

## Method

- PyTorch LSTM.
- Input shape: 30 trading days by feature count.
- Sequences are created within ticker only.
- Target is `target_next_5d_return` on the final day of the sequence.
- Feature scaling is fit on training rows only.
- Train/validation/test split follows the existing dataset split.
- Architecture: 2-layer LSTM, hidden size 64, dropout 0.3, final linear head.
- Early stopping uses validation MSE loss.
- Seed is 42.
- CPU is the default device for stable local execution.

## Outputs

Generated ignored outputs:

- `outputs/tables/lstm_results.csv`
- `outputs/tables/lstm_training_history.csv`
- `data/processed/lstm_predictions.csv`
- `outputs/figures/interactive/lstm_loss_curves.html`
- `outputs/figures/interactive/lstm_actual_vs_predicted.html`
- `outputs/figures/interactive/lstm_baseline_rmse_comparison.html`
- `outputs/figures/lstm_loss_curves.png`
- `outputs/figures/lstm_actual_vs_predicted.png`
- `outputs/figures/lstm_baseline_rmse_comparison.png`

## Preliminary Result

Best LSTM test RMSE in this run:

- Feature Group C: about `0.06047`.

This is close to but still slightly worse than the zero-return naive baseline at about `0.06036`. Directional accuracy remains close to random.

## Interpretation

The LSTM extension does not overturn the baseline-model conclusion. It is useful as a robustness check: even a sequential neural model does not make 5-day returns reliably predictable. This strengthens the paper's distinction between immediate event-window impact and short-horizon return predictability.
