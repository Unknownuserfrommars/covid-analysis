# Plotly Visualizations

Date: 2026-06-11

## What Changed

Added `src/plot_interactive.py`, a rerunnable Plotly visualization script.

Run command:

```powershell
python -m src.plot_interactive
```

## Generated Outputs

Interactive HTML files are ignored by git and saved under `outputs/figures/interactive/`:

- `feature_correlation_heatmap.html`
- `target_correlation_bar.html`
- `cumulative_returns_by_company.html`
- `cumulative_returns_by_group.html`
- `covid_severity_vaccination.html`
- `baseline_test_rmse.html`
- `random_forest_group_d_importance.html`
- `event_timeline.html`

## Notes

- Plotly is now listed in `requirements.txt`.
- `README.md` and `paper/notes.md` document the visualization command and outputs.
- These interactive plots are useful for exploration. The final paper may still need static exported figures or screenshots.

