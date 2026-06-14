# Tree Ensemble Models

Date: 2026-06-14

## What Changed

Added `src/models_tree_ensembles.py`.

Run command:

```powershell
python -m src.models_tree_ensembles
```

## Models

- Decision Tree Regressor.
- ExtraTreesRegressor.
- GradientBoostingRegressor.
- HistGradientBoostingRegressor.

Each model runs across feature groups A-D. Hyperparameters are selected using the validation period only.

## Outputs

Generated ignored outputs:

- `outputs/tables/tree_ensemble_results.csv`
- `outputs/tables/tree_ensemble_feature_importances.csv`
- `data/processed/tree_ensemble_predictions.csv`
- `outputs/figures/interactive/tree_ensemble_rmse.html`
- `outputs/figures/interactive/tree_ensemble_importances_group_d.html`
- `outputs/figures/tree_ensemble_rmse.png`

## Preliminary Result

Best tree-family result:

- ExtraTrees, Feature Group B, test RMSE about `0.06122`.

Best Gradient Boosting result:

- Feature Group C, test RMSE about `0.06250`.

Neither beats the zero-return naive baseline at about `0.06036`.

## Interpretation

Gradient Boosting and other tree ensembles do not overturn the main result. The weak predictability conclusion now holds across linear, tree, recurrent neural, and Transformer-style models.
