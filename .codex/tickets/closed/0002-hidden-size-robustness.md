# Ticket 0002: Hidden-Size Neural Robustness

Status: closed
Priority: medium

Completed: 2026-06-24

## Goal

Test whether larger recurrent neural capacity changes the lookback-window conclusions.

## Scope

- Keep the target, splits, feature groups, and evaluation metrics unchanged.
- Run separate LSTM/GRU robustness experiments with `hidden_size=128`.
- Optionally test a `128+64` design as an explicit new architecture, not a silent change to the baseline.
- Compare every result against the same-lookback naive-zero benchmark and the existing `hidden_size=64` results.

## Non-Goals

- Do not replace the baseline LSTM/GRU configuration.
- Do not tune the target horizon or train/test split inside this ticket.
- Do not claim trading usefulness unless results are materially and robustly better out of sample.

## Notes

The current LSTM/GRU setup uses `hidden_size=64` and `num_layers=2`; this means 64 hidden units per recurrent layer, not 64 hidden layers. A `128+64` setup likely means either stacked recurrent layers with different hidden widths or an MLP head such as `128 -> 64 -> 1`, and should be implemented as a clearly named separate model.

## Completion Notes

- Implemented `src/neural_hidden_size_robustness.py` without modifying the existing baseline model files.
- Ran the 12 controlled seed-42 configurations on CUDA.
- Repeated the promising GRU 64-vs-128 and LSTM 64-vs-128+64 pairs across seeds 42-46.
- Generated result tables, row-level predictions, training histories, interactive Plotly figures, static PNGs, and paper summaries.
- The 128-unit GRUs often improved relative to 64-unit GRUs, but no recurrent configuration beat same-lookback naive zero in any follow-up seed.
