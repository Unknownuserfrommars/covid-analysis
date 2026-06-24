# Hidden-Size Neural Robustness

Date: 2026-06-24

## Goal

Test whether recurrent hidden layouts `64+64`, `128+128`, and `128+64` change the lookback-window conclusion.

## Initial Pass

The initial CUDA pass covered 12 configurations:

- LSTM: 10d-C and 60d-D.
- GRU: 10d-A and 50d-D.
- Architectures: `64+64`, `128+128`, and `128+64`.

## Multi-Seed Follow-Up

Promising pairs were repeated for seeds 42-46:

- GRU 10d-A: `64+64` versus `128+128`.
- GRU 50d-D: `64+64` versus `128+128`.
- LSTM 10d-C: `64+64` versus `128+64`.

## Result

- GRU 10d-A favored `128+128` in 4 of 5 seeds, with mean RMSE 0.061807 versus 0.062399.
- GRU 50d-D also favored `128+128` in 4 of 5 seeds, but both variants produced unstable outlier runs.
- LSTM 10d-C favored `128+64` in 3 of 5 seeds, but its mean RMSE was worse than `64+64` because of large-error seeds.
- No recurrent configuration beat same-lookback naive zero in any follow-up seed.

## Outputs

- `outputs/tables/neural_hidden_size_test_comparison.csv`
- `outputs/tables/neural_hidden_size_multiseed_test_comparison.csv`
- `outputs/tables/neural_hidden_size_multiseed_seed_summary.csv`
- `data/processed/neural_hidden_size_predictions.csv`
- `data/processed/neural_hidden_size_multiseed_predictions.csv`
- `outputs/figures/interactive/neural_hidden_size_*.html`
- `outputs/figures/interactive/neural_hidden_size_multiseed_*.html`
- `paper/neural_hidden_size_results.md`
- `paper/neural_hidden_size_multiseed_results.md`

## Lesson

Additional recurrent capacity can improve performance relative to a smaller recurrent network, but it does not solve the benchmark problem. Seed instability is material and should be reported directly.
