# Paper Notes

## Methodology Notes

- Use an unbalanced daily panel because `MRNA` and `BNTX` do not have full 2018 trading histories.
- Compute stock features within each ticker only.
- Use adjusted close for returns and future target construction.
- Merge COVID variables onto trading days using calendar date values available on or before each trading day.
- Use time-based train/validation/test splits.
- Run feature-group experiments in four stages: price only; price plus market; price plus market plus COVID; and price plus market plus COVID plus event/exposure variables.
- Treat Lasso and Random Forest as baseline models and interpretation tools. Do not use their selected features for LSTM unless selection is done using train/validation data only.
- Use Lasso with train-period time-series cross-validation and train-only scaling.
- Tune Random Forest hyperparameters using the validation period only.

## Current Data Sources

- Stock and ETF prices: Yahoo Finance chart API via local downloader.
- U.S. cases and deaths: WHO global daily COVID data.
- U.S. vaccination: OWID daily vaccination data, with WHO monthly vaccine uptake as a fallback extension after OWID's daily U.S. series ends.
- Events: manually curated COVID/vaccine milestones.
- Company exposure: manually curated labels.

## Interactive Visualizations

Interactive Plotly figures can be regenerated with:

```powershell
python -m src.plot_interactive
```

Generated HTML files are saved under `outputs/figures/interactive/`.

Key interactive figures:

- Feature correlation heatmap.
- Top absolute correlations with `target_next_5d_return`.
- Cumulative returns by company.
- Average cumulative returns by company group.
- COVID severity and vaccination feature time series.
- Baseline model test RMSE.
- Random Forest Group D feature importances.
- Curated COVID/vaccine event timeline.

## Preliminary Baseline Results

Baseline experiment outputs:

- `outputs/tables/baseline_model_results.csv`
- `outputs/tables/lasso_coefficients.csv`
- `outputs/tables/random_forest_feature_importances.csv`
- `outputs/figures/model_performance_rmse.png`
- `outputs/figures/lasso_top_coefficients_group_d.png`
- `outputs/figures/random_forest_top_importances_group_d.png`
- `outputs/figures/actual_vs_predicted_best_baseline.png`

Preliminary interpretation:

- The zero-return naive baseline has the lowest test RMSE so far, around `0.06036`.
- Lasso shrinks all coefficients to zero under the current train-period time-series CV setup, making it equivalent to the train-mean baseline. This suggests weak stable linear predictive signal in the current feature set.
- Random Forest does not yet beat the naive baseline on test RMSE, but its Group D importances rank several COVID/exposure variables alongside volatility and market-return features.
- This is a valid research outcome: adding COVID/event variables may help interpretation without necessarily improving out-of-sample short-horizon return prediction.
- The paper should frame these results cautiously in terms of market noise, public information being rapidly priced in, and the difficulty of predicting 5-day stock returns.

## Event Study Plan

The baseline ML result motivates a standard event-study design. The key distinction is:

- ML asks whether future 5-day returns can be predicted out of sample.
- Event study asks whether abnormal returns occurred around known COVID/vaccine event dates.

Event-study implementation:

- Estimate a market model for each ticker-event pair using only pre-event trading days `[-120,-10]`.
- Use SPY as the market proxy.
- Compute abnormal return as actual stock return minus expected return from the market model.
- Compute CAR over `[-1,+1]`, `[-2,+2]`, and `[-5,+5]` trading-day windows.
- Test whether mean CAR differs from zero by event type and company exposure group.

Generated event-study outputs:

- `data/processed/event_study_daily_ar.csv`
- `data/processed/event_study_car.csv`
- `outputs/tables/event_study_summary.csv`
- `outputs/tables/event_study_market_model_params.csv`
- `outputs/figures/interactive/event_study_car_curves.html`
- `outputs/figures/interactive/event_study_car_by_type.html`
- `outputs/figures/interactive/event_study_timeline_car.html`
- `outputs/figures/interactive/event_study_car_heatmap.html`
- `outputs/figures/interactive/event_study_summary_by_type.html`

This gives the paper two complementary findings: weak short-horizon predictability, but measurable abnormal-return response around major COVID/vaccine events.

Preliminary event-study result:

- The event study produced 30 ticker-event market-model estimates, 330 daily abnormal-return rows, and 90 ticker-event-window CAR rows.
- Pandemic events show significantly negative CAR in the `[-1,+1]` window in the current run.
- Vaccine authorization and approval windows also show negative mean CAR in some grouped tests, but small group sizes mean these results should be interpreted cautiously.
- These findings support the distinction between prediction and impact: short-horizon returns remain difficult to forecast, but known COVID/vaccine events can still coincide with abnormal returns.

## LSTM Results

LSTM sequence models can be regenerated with:

```powershell
python -m src.models_lstm
```

Implementation notes:

- Input shape is 30 trading days by feature count.
- Sequences are created within ticker only and never cross tickers.
- The target is `target_next_5d_return` at the final date of the 30-day sequence.
- Feature scaling is fit on training rows only.
- Early stopping uses validation loss.
- The default run uses CPU for stable local execution.

Generated outputs:

- `outputs/tables/lstm_results.csv`
- `outputs/tables/lstm_training_history.csv`
- `data/processed/lstm_predictions.csv`
- `outputs/figures/interactive/lstm_loss_curves.html`
- `outputs/figures/interactive/lstm_actual_vs_predicted.html`
- `outputs/figures/interactive/lstm_baseline_rmse_comparison.html`
- `outputs/figures/lstm_loss_curves.png`
- `outputs/figures/lstm_actual_vs_predicted.png`
- `outputs/figures/lstm_baseline_rmse_comparison.png`

Preliminary interpretation:

- LSTM does not materially overturn the baseline-model conclusion.
- The best LSTM result in the current CPU run is Feature Group C, with test RMSE around `0.06047`, very close to but still slightly worse than the zero-return naive baseline around `0.06036`.
- Directional accuracy remains close to random, around `0.49-0.51`.
- Feature Group D performs worse in the current run, suggesting that adding event/exposure variables to the sequence model may increase instability or overfitting.
- The paper should present LSTM as a robustness/extension model, not the main evidence.

## GRU Results

GRU sequence models can be regenerated with:

```powershell
python -m src.models_gru
```

Implementation notes:

- The GRU uses the same 30-trading-day ticker-level sequences as the LSTM.
- Architecture is a 2-layer GRU, hidden size 64, dropout 0.3, and a final linear head.
- Scaling, splits, early stopping, and metrics match the LSTM setup.

Generated outputs:

- `outputs/tables/gru_results.csv`
- `outputs/tables/gru_training_history.csv`
- `data/processed/gru_predictions.csv`
- `outputs/figures/interactive/gru_loss_curves.html`
- `outputs/figures/interactive/gru_actual_vs_predicted.html`
- `outputs/figures/interactive/gru_model_rmse_comparison.html`
- `outputs/figures/gru_loss_curves.png`
- `outputs/figures/gru_actual_vs_predicted.png`
- `outputs/figures/gru_model_rmse_comparison.png`

Preliminary interpretation:

- The best GRU result is Feature Group C, with test RMSE around `0.06123`.
- This is worse than the best LSTM result and worse than the zero-return naive baseline.
- GRU therefore reinforces the same conclusion: sequential neural networks can be trained, but they do not create stable short-horizon predictability in this dataset.
- This supports using neural models as robustness checks while keeping the paper's main impact evidence in the event study.

## Hybrid LSTM Results

Hybrid LSTM experiments can be regenerated with:

```powershell
python -m src.models_hybrid_lstm
```

The script runs five methods sequentially:

1. LSTM plus residual boosting.
2. LSTM embeddings plus tree model.
3. CNN-LSTM.
4. Attention LSTM.
5. Mixture-of-experts LSTM.

Generated outputs:

- `outputs/tables/hybrid_lstm_results.csv`
- `outputs/tables/hybrid_lstm_training_history.csv`
- `data/processed/hybrid_lstm_predictions.csv`
- `outputs/figures/interactive/hybrid_lstm_rmse_comparison.html`
- `outputs/figures/interactive/hybrid_lstm_rmse.html`
- `outputs/figures/interactive/hybrid_lstm_actual_vs_predicted.html`
- `outputs/figures/interactive/hybrid_lstm_loss_curves.html`
- `outputs/figures/hybrid_lstm_rmse.png`

Preliminary interpretation:

- The best hybrid result is CNN-LSTM with Feature Group D, with test RMSE around `0.060405`.
- This is very close to, but still slightly worse than, the zero-return naive baseline around `0.060360`.
- The best residual-boosted LSTM result is Feature Group C, with test RMSE around `0.060847`.
- The best LSTM-embedding tree result is Feature Group C, with test RMSE around `0.060637`.
- Attention and mixture-of-experts variants are less stable in the current run.
- The paper should frame these hybrid models as a strong robustness attempt: even combining sequence models with convolution, attention, tree residuals, and expert gating does not produce a reliable predictive win.

## Advanced Prediction Robustness Experiments

Additional experiments can be regenerated with:

```powershell
python -m src.models_tree_ensembles
python -m src.models_transformer
python -m src.neural_tuning
python -m src.models_direction
python -m src.event_window_prediction
python -m src.cross_sectional_ranking
```

GPU-capable versions:

```powershell
python -m src.models_transformer --device cuda
python -m src.neural_tuning --device cuda --full
```

Generated outputs:

- `outputs/tables/transformer_results.csv`
- `outputs/tables/tree_ensemble_results.csv`
- `outputs/tables/neural_tuning_results.csv`
- `outputs/tables/direction_classification_results.csv`
- `outputs/tables/event_window_prediction_results.csv`
- `outputs/tables/cross_sectional_ranking_results.csv`

Preliminary interpretation:

- Transformer Group C reached test RMSE around `0.06069`, close to but still worse than the zero-return baseline.
- Tree ensembles did not beat the naive baseline. ExtraTrees with price plus market features was the best tree-family model, with test RMSE around `0.06122`. Gradient Boosting Group C reached test RMSE around `0.06250`.
- The compact neural sweep got extremely close: the best tuned GRU run reached test RMSE around `0.060366`, compared with the zero-return baseline around `0.060360`.
- Direction classification produced a small improvement over majority guessing; the best test accuracy was about `0.515` from a Random Forest classifier using price plus market features.
- Event-window CAR prediction using event metadata did not beat a simple event-mean baseline in leave-one-event-out validation.
- Cross-sectional ranking was not promising in the current setup; mean test Spearman IC values were near zero or negative.

Overall, increasing model complexity and changing the objective produces only tiny gains, not a robust predictive breakthrough. This strengthens the paper's central distinction: COVID/vaccine events affected prices around event dates, but short-horizon return prediction remains weak.

## Robustness Checks

Robustness checks can be regenerated with:

```powershell
python -m src.event_study_robustness
python -m src.target_horizon_robustness
```

Event-study robustness:

- Benchmarks: SPY and XLV.
- Estimation windows: `[-120,-10]`, `[-90,-10]`, and `[-60,-5]`.
- Event windows: `[-1,+1]`, `[-2,+2]`, and `[-5,+5]`.
- Pandemic CAR remains negative in the short windows across benchmark/window choices.
- Vaccine authorization CAR is also consistently negative in `[-2,+2]`, though sample size is small.

Target-horizon robustness:

- Horizons: 1, 5, 10, and 20 trading days.
- Models: naive zero, train mean, Lasso, and ExtraTrees.
- The zero-return naive baseline remains the lowest-RMSE model at all tested horizons.
- Directional accuracy for zero-return predictions is not substantively meaningful because `sign(0)` rarely equals realized nonzero return; use RMSE/MAE for that baseline.

Interpretation:

- The 5-day target choice is not the reason prediction is weak.
- The event-study result is more stable than the predictive-model result.
- This supports the final paper story: impact is observable around event dates, but prediction remains weak across horizons.

## Subperiod Evaluation

Regime/subperiod checks can be regenerated with:

```powershell
python -m src.subperiod_evaluation
```

This script answers the concern that the original 2022-2023 test period may be too late relative to the main COVID shock.

It produces two layers:

- Existing prediction diagnostics by regime. These are useful but not always strict out-of-sample because some regimes overlap the original train/validation windows.
- Rolling-origin regime tests. For each regime, train/validation data end before the evaluation window begins.

Rolling-origin results:

- COVID crash: best model is Random Forest with price-only features, RMSE around `0.16277`.
- Acute COVID 2020: best model is ExtraTrees with price+market features, RMSE around `0.12201`.
- Vaccine/reopening: best model is Lasso with all features, RMSE around `0.08743`, only a tiny improvement.
- Omicron wave: zero-return naive remains best, RMSE around `0.07723`.
- Post-acute 2022-2023: Random Forest with all features reaches RMSE around `0.06011`, slightly below zero-return naive around `0.06036` when training is allowed to roll forward through 2021.

Interpretation:

- Test-window choice matters.
- The original negative prediction result should be framed as the result of a specific conservative split, not as universal proof that COVID variables can never help.
- However, the subperiod gains are small and unstable. During the most acute COVID windows, COVID/event features do not robustly dominate price-only or market-control models.
- The event-study evidence remains the cleaner evidence of COVID shock impact.

## All-Model Subperiod Scoring

Every saved model prediction file can now be scored by 2020-2023 subperiod with:

```powershell
python -m src.neural_tuning
python -m src.subperiod_all_models
```

`src.neural_tuning` was updated to save row-level predictions so tuned LSTM/GRU runs are included.

Coverage:

- Regression prediction files: baseline, tree ensembles, LSTM, GRU, Transformer, tuned neural, hybrid LSTM, and ranking scores.
- Direction classification predictions.
- Cross-sectional ranking metrics.
- Event-window CAR prediction models.

Strict original test-period findings:

- 2022: zero-return naive remains best, RMSE around `0.06975`.
- 2023: tuned GRU slightly beats zero-return naive, RMSE around `0.04882` vs naive around `0.04890`.
- Full 2022-2023: tuned GRU slightly beats zero-return naive, RMSE around `0.060342` vs naive around `0.060360`.

Interpretation:

- Yes, every saved model family is now scored across 2020-2023 subperiods.
- The tiny tuned-GRU edge is not strong enough to reverse the paper's main conclusion.
- 2020/2021 subperiod scores are diagnostic for many advanced models because they overlap the original train/validation periods.

## Lookback-Window Sensitivity

The multi-range experiment can be regenerated with:

```powershell
python -m src.lookback_window_experiments --lookbacks 10,20,40,50,60 --device cuda
```

It evaluates 10, 20, 40, 50, and 60 trading-day input windows across feature groups A-D and the full core model set: naive zero, naive train mean, Lasso, Random Forest, Decision Tree, ExtraTrees, Gradient Boosting, HistGradientBoosting, LSTM, GRU, and Transformer.

Main result:

- The best observed test RMSE is `0.060341` from the 10-day Transformer with price+market+COVID features.
- The zero-return benchmark is `0.060360`, so the best improvement is extremely small.
- No tabular ML model clearly breaks away from the naive-zero benchmark.
- Larger windows do not monotonically improve performance; several neural runs with COVID/all-feature inputs become unstable.

Interpretation:

- Input-window length matters slightly, but it does not create a robust forecasting breakthrough.
- The result strengthens the current paper framing: some flexible sequence models can barely edge the zero-return baseline, but the gain is too small to support a strong stock-prediction claim.
- The generated `paper/lookback_window_results.md` includes a feasibility note for future `hidden_size=128` and possible `128+64` neural architectures. Those should be treated as separate robustness experiments, not changes to the baseline.

## Hidden-Size Robustness

The targeted architecture experiment can be regenerated with:

```powershell
python -m src.neural_hidden_size_robustness --device cuda
```

Architecture definitions:

- `64+64`: the controlled two-layer recurrent baseline.
- `128+128`: two recurrent layers with 128 hidden units each.
- `128+64`: an explicit 128-unit recurrent layer followed by a 64-unit recurrent layer.

The initial 12-run pass found that larger GRUs could outperform their controlled 64-unit reruns, so promising pairs were repeated across seeds 42-46.

Multi-seed findings:

- GRU 10d-A: `128+128` mean RMSE `0.061807` versus `0.062399` for `64+64`; the larger model won 4 of 5 paired seeds.
- GRU 50d-D: `128+128` reduced the median RMSE to `0.060766` versus `0.061665`, but both architectures had severe outlier runs and unstable means.
- LSTM 10d-C: `128+64` was worse on mean RMSE (`0.064858`) than `64+64` (`0.062600`) despite winning 3 of 5 paired seeds.
- No recurrent configuration beat same-lookback naive zero in any of the five seeds.

Interpretation:

- More capacity can improve a recurrent model relative to a smaller recurrent baseline, especially for GRU.
- That relative improvement does not translate into a robust victory over the meaningful zero-return benchmark.
- Seed sensitivity and occasional large-error runs are stronger evidence against further capacity scaling than for it.
- The hidden-size result therefore reinforces the paper's cautious conclusion rather than creating a new predictive claim.

## Group A All-Model Comparison

The existing engineered `A_price_only` group was evaluated with a 10-day window across every core model, including new recurrent-to-Transformer hybrids:

```powershell
python -m src.group_a_all_models --device cuda
```

Key test RMSE results:

- Naive zero: `0.060360`.
- Lasso / train mean: `0.061087`.
- GRU-to-Transformer: `0.061376 ± 0.000039` across seeds 42-46.
- LSTM-to-Transformer: `0.061474 ± 0.000305`.
- Standalone Transformer: `0.061555 ± 0.000311`.
- ExtraTrees: `0.061974`.
- Standalone GRU: `0.062399 ± 0.000561`.
- Standalone LSTM: `0.062520 ± 0.000496`.

Interpretation:

- Passing the full recurrent output sequence into a Transformer improves on the standalone LSTM/GRU models and slightly improves on the standalone Transformer.
- GRU-to-Transformer is the strongest neural/hybrid candidate and is unusually stable across the five tested seeds.
- Nevertheless, no neural or hybrid seed beats naive zero, and the hybrid mean RMSE remains about `0.001016` higher.
- The hybrid result is therefore technically interesting but does not change the paper's main conclusion about weak return predictability.
