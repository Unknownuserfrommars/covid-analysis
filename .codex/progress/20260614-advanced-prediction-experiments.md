# Advanced Prediction Experiments

Date: 2026-06-14

## What Changed

Added five advanced prediction robustness scripts:

- `src/models_transformer.py`
- `src/neural_tuning.py`
- `src/models_direction.py`
- `src/event_window_prediction.py`
- `src/cross_sectional_ranking.py`

Added shared utilities:

- `src/advanced_utils.py`

## Commands

```powershell
python -m src.models_transformer
python -m src.neural_tuning
python -m src.models_direction
python -m src.event_window_prediction
python -m src.cross_sectional_ranking
```

Optional longer GPU commands:

```powershell
python -m src.models_transformer --device cuda
python -m src.neural_tuning --device cuda --full
```

## Results

Best observed test RMSE values:

- Zero-return naive baseline: about `0.060360`.
- Best tuned neural run: about `0.060366`.
- Best LSTM: about `0.060466`.
- Best Transformer: about `0.060694`.
- Best GRU: about `0.061234`.

Other reframings:

- Direction classification best test accuracy: about `0.515`.
- Event-window CAR prediction did not beat event-mean baseline.
- Cross-sectional ranking had near-zero or negative test Spearman IC.

## Interpretation

The advanced experiments do not create a robust predictive breakthrough. The results reinforce the current paper story: COVID/vaccine shocks had measurable event-window impacts, but short-horizon return prediction remains weak even with more expressive models and alternate targets.
