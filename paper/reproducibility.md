# Reproducibility Check

Empirical test of whether the reported results depend on the machine that produced
them — CPU core count, thread-level parallelism, GPU non-determinism, and library
versions. Run 2026-07-27 on the reference machine (32-core CPU, RTX 4090 Laptop
GPU, Python 3.13.7). One real defect was found and fixed; the numerical results
themselves proved stable.

---

## 1. Summary

| Question | Verdict |
|---|---|
| Do results change with CPU core count / thread settings? | **No.** Max deviation 1.5e-14 — far below any reported digit. |
| Are the GPU neural runs deterministic on repeat? | **Yes — bit-identical.** |
| Does a fresh clone reproduce the reported numbers? | **It did not** — the repository shipped a stale, pre-leakage-fix dataset. Fixed (§3). |
| Will another machine reproduce them exactly? | Bitwise: not guaranteed. To reported precision: yes, if `requirements-lock.txt` is used. See §4. |

---

## 2. Thread-count and core-count sensitivity (tested)

Each pipeline stage was run twice on the same machine — once pinned to a single
thread (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) and
once with all 32 cores available — and the saved prediction files were compared
element-by-element.

**Return leg** (`src.run_baselines`):

| Quantity | Max absolute difference |
|---|---|
| Saved predictions | 1.1e-16 |
| Reported metrics (RMSE/MAE/R²) | 1.9e-16 |

**Volatility leg** (`src.models_volatility`, default split), by model:

| Model | Max absolute difference in forecast |
|---|---|
| GARCH(1,1) | 0.0 (bit-identical) |
| EWMA | 0.0 (bit-identical) |
| HAR | 0.0 (bit-identical) |
| Lasso | 0.0 (bit-identical) |
| Gradient Boosting | 0.0 (bit-identical) |
| Random Forest | 3.1e-15 |
| Ridge | 1.5e-14 |

Every difference sits at the 14th significant digit or beyond, i.e. in the last
bits of a double-precision float. They arise from the order in which
multi-threaded BLAS accumulates sums, not from any model or data difference. The
paper reports three decimal places; these deviations are roughly eleven orders of
magnitude smaller. **Core count does not affect any reported result.**

Notably, GARCH is bit-identical despite being fitted by iterative numerical
optimization (scipy L-BFGS-B), so the optimizer is not amplifying thread-level
floating-point noise into different parameter estimates.

`n_jobs=-1` (used by the Random Forest and Extra Trees estimators) adapts to the
host's core count, but because each tree is seeded deterministically from
`random_state` and the ensemble average is taken in a fixed order, the fitted
forest does not depend on how many workers are used — confirmed by the 3.1e-15
figure above.

## 3. Defect found: the repository shipped a stale dataset

`data/processed/modeling_dataset.csv` is tracked in git. Its committed copy was
generated **before** the event-window leakage fix, so its event dummies still
activate one to two trading days *before* each announcement (verified: the
committed file flags 2020-03-09 and 2020-03-10 for the 2020-03-11 WHO pandemic
declaration).

The failure mode is silent and serious: anyone cloning the repository and running
the model scripts *without* first re-running `src.build_dataset` would load the
leaky dataset and reproduce the **pre-fix** numbers, while believing they had
reproduced the published ones. The stale copy also predates the volatility leg,
so it lacks the `target_fwd_vol_5d` and HAR columns entirely and the volatility
scripts fail outright against it.

This was found the hard way: merging `master` into the audit branch overwrote the
freshly rebuilt dataset with the committed one, and the volatility leg then
crashed on missing columns.

**Fixed** by regenerating and committing the affected tracked artifacts. After the
rebuild, all eight headline Group D vs. Group A statistics reproduce exactly:

| Split | Estimator | OOS-R² |
|---|---|---|
| default | Lasso | +0.2824 |
| default | Ridge | −0.2261 |
| default | Random Forest | −0.0631 |
| default | Gradient Boosting | +0.0029 |
| in_shock | Lasso | +0.4215 |
| in_shock | Ridge | +0.5603 |
| in_shock | Random Forest | −0.0824 |
| in_shock | Gradient Boosting | +0.0333 |

**Recommendation (open decision).** Generated artifacts under `data/` and
`outputs/` are tracked on `master` (220 files) even though `.gitignore` and
`AGENTS.md` both specify that generated data stays out of git. Keeping them
tracked means every code change silently invalidates them, and a stale artifact
is worse than an absent one because it reproduces quietly and wrongly. Either
untrack them and let `build_dataset` regenerate on clone, or add a CI step that
rebuilds and fails on drift. Until one of those happens, **always run
`python -m src.build_dataset` before any model script.**

## 4. GPU determinism (tested)

`advanced_utils.set_seed` seeds Python, NumPy, and Torch (including all CUDA
devices) and sets `torch.backends.cudnn.deterministic = True` with
`benchmark = False`, which disables cuDNN's autotuner — the usual source of
run-to-run drift on GPU.

Verified by running the LSTM volatility leg twice with identical arguments
(`--device cuda --models lstm --seeds 42 --split-scheme default`) and comparing
the 60,812-row prediction files: **bit-identical, max difference exactly 0.0**,
across all four feature groups.

This establishes determinism *on one machine*. It does not guarantee identical
results on a different GPU: cuDNN may select different kernels for a different
compute capability, and reductions can associate differently. Expect agreement to
several decimal places rather than bitwise equality when replicating on other
hardware.

The separate point that the neural C/D cells are **seed-unstable** — some seeds
diverge to large negative R² — is a property of the models, not of the hardware,
and is reported in the paper's neural robustness section. Determinism means the
same seed reproduces the same divergence, not that the divergence is absent.

## 5. Library versions (the real cross-machine risk)

`requirements.txt` specifies compatible floors (`scikit-learn>=1.3`), not exact
versions. A replicator installing today could receive a newer scikit-learn or
torch whose estimator internals differ — the most likely cause of a failed
replication, well ahead of hardware.

`requirements-lock.txt` now pins the exact versions used:

```
python 3.13.7 · numpy 2.2.4 · pandas 2.3.3 · scipy 1.15.2
scikit-learn 1.5.2 · statsmodels 0.14.5 · matplotlib 3.10.0
plotly 6.3.0 · requests 2.32.3 · torch 2.12.0+cu130 (CUDA 13.0)
GPU: NVIDIA GeForce RTX 4090 Laptop GPU
```

Keep `requirements.txt` for ordinary use and cite `requirements-lock.txt` in the
paper's data-availability statement as the exact environment behind the reported
figures.

## 6. What a replicator should do

```powershell
pip install -r requirements-lock.txt
python -m src.build_dataset          # REQUIRED FIRST - do not trust committed artifacts
python -m src.run_baselines
python -m src.models_volatility --split-scheme default
python -m src.models_volatility --split-scheme in_shock
python -m src.run_forecast_eval
```

Expected agreement: the linear, tree, and econometric benchmark results should
match to every reported digit on any machine using the locked versions. Neural
results should match to several decimals on the same GPU model and are
seed-averaged over seeds 42-46 in any case.

## 7. Suggested wording for the paper

> All results were produced with the package versions pinned in
> `requirements-lock.txt`. Reproducibility was verified by re-running the
> pipeline under single-threaded and fully parallel BLAS settings; all forecasts
> agreed to within 1.5e-14, confirming that results do not depend on the host's
> core count. Neural models set deterministic cuDNN algorithms and fixed seeds,
> and repeated runs on identical hardware were bit-identical. Generated datasets
> should be rebuilt from source before replication rather than read from stored
> artifacts.
