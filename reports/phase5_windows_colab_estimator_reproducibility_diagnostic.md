# Phase 2 — Windows vs. Google Colab Estimator-Level Reproducibility Diagnostic

- **Generated Date:** `2026-12-30`
- **Project Commit Baseline:** `bcdc23e` (`uidai-intelligence-platform/`)
- **Diagnostic Mode:** Strictly read-only inspection (`0` estimator `.fit()` calls executed, `0` source/manifest/model files modified, `0` December test data accessed)
- **Prerequisite Reference Verified:** On `(target="total_demo", horizon=1, geography_level="state", cutoff="2025-11-09", seed=42, target_encoder_cv=5)`, Windows and Colab produce bitwise-identical preprocessed inputs (`matrix_sha256 = d063c1c8e68ce151668d40a197ce76a04e4baaddbc546c60776f3b4c8cf27203`, `target_sha256 = 62f29b5f0957777d84f581a69b37183870c4f939e678ab0997dd0e7cf0b3692d`, shape `(679, 26)`, `74` `NaN`s, `0` `Inf`s).

---

## 1. Executive Summary

Although preprocessing inputs are bitwise identical between Windows and Google Colab, Phase 2 comparisons showed **Random Forest** (`practically identical`), **Ridge Raw** (`negligible differences`), and **Ridge Log1p** (`very small differences`) reproducing closely, whereas **XGBoost (`xgb_hist`)** and **HistGradientBoostingRegressor (`hist_gbr`)** produced maximum single-row prediction differences of approximately **`13,349`** and **`13,249`**, respectively.

Read-only inspection of `src/forecasting/ml_models.py`, `src/forecasting/ml_training.py`, `src/forecasting/ml_preprocessing.py`, and the Windows runtime binary stack reveals **why specifically those two histogram-boosting families diverge cleanly while exact-split bagging (`RandomForestRegressor`) and convex linear solvers (`Ridge`) stay stable**:

1. **Both diverging estimators—and ONLY those two—use OpenMP-parallelized approximate quantile histogram binning (`256` / `255` bins) combined with sequential residual boosting:** Any 1-bin or tie-break split boundary flip caused by cross-OS compiler/OpenMP reduction order or SIMD floating-point summation propagates into every downstream boosting tree.
2. **Confirmed OpenMP Thread-Pool Asymmetry on `HistGBR` (`12` Windows threads vs. unconstrained host VM count on Colab):** `build_estimator("hist_gbr")` passes **no thread-count argument** (scikit-learn `HistGradientBoostingRegressor` exposes no `n_jobs` parameter and reads global OpenMP runtime). On Windows, `threadpoolctl` confirms scikit-learn runs on Microsoft MSVC `vcomp140.dll` with **`num_threads = 12`**, whereas Linux Colab bundles GNU `libgomp.so` typically configured for `2` vCPUs (`OMP_NUM_THREADS` unset). In addition, `HistGBR` enables **`early_stopping=True`** (`validation_fraction=0.1` -> `68` internal validation rows at `n=679`; `tol=1e-07`, `n_iter_no_change=10`), amplifying tiny validation-loss differences into discrete early-stopping tree-count differences.
3. **Confirmed Native Compiler / Build / Hardware Asymmetry on `XGBoost`:** Windows executes `xgboost 3.2.0` (`xgboost.dll`, MSVC `1942`, `USE_OPENMP=true`, `MM_PREFETCH_PRESENT=true`, `USE_CUDA=true [12, 9]`, Intel 12th-Gen hybrid core) with `n_jobs=2`, `tree_method="hist"`, `subsample=0.8`, and `colsample_bytree=0.8`, whereas Google Colab executes Linux ELF `libxgboost.so` with GCC/Clang + GNU `libgomp`. Non-associative OpenMP floating-point gradient/hessian sums inside `hist` binning are **not guaranteed to be bitwise identical across MSVC vs. GCC or different CPU ISAs**.

*(Honesty safeguard: Because Colab `/content/uidai_colab_project` cannot be directly connected from this offline Windows session, Colab-side library/CPU/OpenMP versions remain `UNOBSERVED ON COLAB` until collected, and exact causal attribution awaits the authorized controlled single-thread / early-stopping test proposed in Section 8.)*

---

## 2. Runtime Environment Comparison

*(Read-only `threadpoolctl`, `xgboost.build_info()`, `winreg`, and `platform` telemetry collected on Windows without fitting any estimator. Live Colab Linux telemetry must be captured directly in Colab using the read-only snippet below.)*

| Runtime Dimension | Windows Local (Directly Observed) | Google Colab (`/content/uidai_colab_project`) | Cross-Platform Impact |
|---|---|---|---|
| **OS & Architecture** | `Windows-11-10.0.26200-SP0`, `AMD64 / ('64bit', 'WindowsPE')` | **`UNOBSERVED ON COLAB`** *(expected Linux `x86_64` ELF)* | Different OS ABI, dynamic libraries, and math runtimes (`MSVC CRT` vs. `glibc`). |
| **CPU Model & Logical CPUs** | `12th Gen Intel(R) Core(TM) i5-1235U`, **`12` logical CPUs** | **`UNOBSERVED ON COLAB`** *(typically `2` vCPUs on Colab free CPU)* | Different SIMD capabilities & OpenMP thread counts (`12` vs. ~`2`). |
| **`LOKY_MAX_CPU_COUNT`** | `None` globally; set to `"2"` inside `run_ml_experiments.py` | **`UNOBSERVED ON COLAB`** | Affects joblib/loky worker cap only, not OpenMP directly unless `OMP_NUM_THREADS` is set. |
| **Python Version & Compiler** | `3.13.1` (`MSC v.1942 64 bit (AMD64)`) | **`UNOBSERVED ON COLAB`** | Different Python/C compiler toolchains. |
| **NumPy / SciPy / Pandas** | `numpy 2.6.0`, `scipy 1.18.1`, `pandas 2.3.3` | **`UNOBSERVED ON COLAB`** | Possible Python `<3.12` NumPy version difference on Colab (`numpy < 2.6.0`). |
| **scikit-learn / joblib** | `scikit-learn 1.8.0`, `joblib 1.5.3` | **`UNOBSERVED ON COLAB`** | `HistGBR` implementation and `TargetEncoder` match sklearn version installed. |
| **BLAS Runtime (`threadpoolctl`)** | `libscipy_openblas` `v0.3.31.dev`, `threading_layer=pthreads`, `arch=Haswell`, `num_threads=12` | **`UNOBSERVED ON COLAB`** | Primarily affects `Ridge` linear algebra (observed invariant/negligible diff). |
| **OpenMP Runtime (`threadpoolctl`)** | **`vcomp140.dll`** (`sklearn/.libs/vcomp140.dll`), `num_threads = 12` | **`UNOBSERVED ON COLAB`** *(expected GNU `libgomp.so`)* | **Direct impact on `HistGBR` & `XGBoost` OpenMP parallel reductions.** |
| **XGBoost Version & Build** | `xgboost 3.2.0` (`xgboost.dll`): `USE_OPENMP=true`, `USE_CUDA=true` (`12.9`), `THRUST_VERSION=[2,8,2]`, `MM_PREFETCH_PRESENT=true`, `BUILTIN_PREFETCH_PRESENT=false` | **`UNOBSERVED ON COLAB`** *(expected `libxgboost.so`, `BUILTIN_PREFETCH_PRESENT=true` on GCC)* | Different C++ OpenMP reduction instructions/prefetch in `hist` tree builder. |

### Read-Only Snippet to Collect Missing Colab Environment Telemetry (Zero Fitting)

```python
import json, os, platform, numpy as np, scipy, pandas as pd, sklearn, xgboost as xgb, joblib, threadpoolctl
print("python:", platform.python_version(), platform.python_compiler())
print("os:", platform.platform(), "arch:", platform.machine())
print("cpus:", os.cpu_count(), "OMP_NUM_THREADS:", os.environ.get("OMP_NUM_THREADS"))
print("versions:", {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "xgboost": xgb.__version__, "joblib": joblib.__version__})
print("xgb_build:", json.dumps(xgb.build_info(), indent=2, default=str))
print("threadpool:", json.dumps(threadpoolctl.threadpool_info(), indent=2))
```

---

## 3. Exact Estimator Configuration Audit (`ml_models.py`, `ml_preprocessing.py`, `ml_training.py`)

Inspected `build_estimator()`, `build_ml_pipeline()`, `get_controlled_candidate_configs()`, `train_and_predict_cutoff_slice()`, and saved Batch 2 `.metadata.json` files (`total_demo__h1__state__xgb_hist__l2_d4__cutoff_2025-11-23.metadata.json`, `total_bio__h7__state__hist_gbr__l2_d6__cutoff_2025-11-16.metadata.json`).

### 3.1 XGBoost Effective Unfitted Configuration (`xgb_hist`)

| Parameter | Effective Value (`xgb_hist__l2_d4` / `xgb_hist__l1_d4`) | Code Origin (`ml_models.py` lines 134–160) |
|---|---|---|
| `objective` | `"reg:squarederror"` (`l2_d4`) / `"reg:absoluteerror"` (`l1_d4`) | Explicit candidate param |
| `max_depth` | `4` | Explicit candidate param |
| `learning_rate` | `0.05` | Explicit candidate param |
| `n_estimators` | `200` | Explicit candidate param |
| `subsample` | `0.8` | Explicit candidate param (row subsampling per tree) |
| `colsample_bytree` | `0.8` | Explicit candidate param (feature subsampling per tree) |
| `tree_method` | `"hist"` | Hardcoded CPU histogram tree builder |
| `device` | `"cpu"` | Hardcoded |
| `n_jobs` (`nthread`) | `2` (passed from `run_ml_experiments.py` `--n-jobs 2`) | Hardcoded arg forwarding |
| `random_state` | `42` | Explicit `random_seed` |
| `missing` | `NaN` (`np.nan` default) | Unset default; receives `74` native `NaN`s |
| `enable_categorical` | `False` | Unset default (uses `TargetEncoder` float + `OrdinalEncoder` float `0..35`) |
| `max_bin` | `None` (XGBoost internal `hist` default = `256`) | Unset default |

### 3.2 HistGradientBoosting Effective Unfitted Configuration (`hist_gbr`)

| Parameter | Effective Value (`l1/l2`, `d4/d6`) | Code Origin (`ml_models.py` lines 96–117) |
|---|---|---|
| `loss` | `"absolute_error"` (`l1`) / `"squared_error"` (`l2`) | Explicit candidate param |
| `max_depth` | `4` (`lr=0.05, min_leaf=10 state / 20 dist`) or `6` (`lr=0.08, min_leaf=15 state / 35 dist`) | Explicit candidate param |
| `max_iter` | `200` | Explicit candidate param |
| `max_bins` | `255` (sklearn default) | Unset default |
| `max_leaf_nodes` | `31` (sklearn default) | Unset default |
| **`early_stopping`** | **`True`** | Explicit candidate param |
| **`validation_fraction`** | **`0.1`** (`68` internal validation rows out of `679` at `cutoff=2025-11-09`) | Hardcoded inside `build_estimator` |
| **`n_iter_no_change`** | **`10`** (`scoring="loss"`, `tol=1e-07` defaults) | Hardcoded inside `build_estimator` |
| **`categorical_features`** | **`[25]`** (`TREE_PARENT_STATE_COL_INDEX` = `OrdinalEncoder(parent_state)`) | Explicit from `ml_preprocessing.py` line 33 |
| **`n_jobs` / OpenMP threads** | **UNBOUNDED (`None` — parameter does not exist in sklearn HGBR)** | **Uses `12` MSVC `vcomp140.dll` threads on Windows!** |
| `random_state` | `42` | Explicit `random_seed` |

---

## 4. Specific Structural Findings for XGBoost

1. **Approximate Quantile Sketching & Multi-Threaded Histogram Sums (`tree_method="hist"`):** Even with identical `float64` matrix bytes (`d063c1c8...`) and `n_jobs=2`, XGBoost's `hist` builder constructs weighted quantile bin boundaries and accumulates gradient (`g`) / hessian (`h`) histograms across `n_jobs=2` OpenMP threads using platform-compiled C++ loops (`xgboost.dll` MSVC + `MM_PREFETCH_PRESENT=true` on Windows vs. `libxgboost.so` GCC + `libgomp` on Colab).
2. **Stochastic Interaction Amplified by Boosting Residuals:** With `subsample=0.8` and `colsample_bytree=0.8` on a small `679`-row state training set (`36` heterogeneous states spanning ~`10` to `131,852` daily demographic events), a single 1-ULP difference in bin threshold or gain tie-break changes which state falls left vs. right in an early tree, cascading across all `200` additive residual trees—readily shifting single-day predictions on huge states (`Maharashtra`, `UP`) by ~`13,349`.

---

## 5. Specific Structural Findings for HistGradientBoostingRegressor

1. **Unconstrained OpenMP Thread Count (`12` on Windows vs. ~`2` on Colab):** `HistGBR` cannot accept `n_jobs`; scikit-learn's Cython histogram builder spawns whatever OpenMP threads `vcomp140.dll` (`12` on local Intel i5-1235U) vs. GNU `libgomp` provides. Non-associative parallel OpenMP gradient reductions across `12` vs. `2` threads yield tiny float differences in bin totals.
2. **Ultra-Sensitive Internal Early Stopping (`validation_fraction=0.1`, `tol=1e-07`, `n_iter_no_change=10`):** On `679` training rows, `validation_fraction=0.1` creates an internal validation fold of **`~68` rows**. Moreover, `ml_training.py` sets `tol=1e-07` (default): if float bin differences or a small train-splitter/version difference causes tree `k` to stop early on one OS and continue boosting on the other OS, predictions diverge substantially (~`13,249` on high-volume states).
3. **Why Random Forest & Ridge Stayed Aligned:** `RandomForestRegressor` builds independent trees with **exact threshold sorting** (no quantile binning, no sequential residual compounding, fixed `n_jobs=2`), and averaging `100` trees damps isolated boundary ties. `Ridge` solves a strictly convex normal equation whose tiny BLAS float differences stay negligible.

---

## 6. Confirmed Discrepancies

### Verified Facts Observed Directly in Code & Windows Runtime
- **Confirmed:** Preprocessing matrix (`d063c1c8...`) and targets (`62f29b5f...`) on `(total_demo, h=1, state, 2025-11-09)` match **bit-for-bit** between Windows and Colab.
- **Confirmed:** `HistGBR` lacks thread pinning and runs on **12 OpenMP threads** via Microsoft **`vcomp140.dll`** (`sklearn/.libs/vcomp140.dll`) on Windows, alongside **`early_stopping=True` (`validation_fraction=0.1` -> `68` internal rows, `tol=1e-07`, `n_iter_no_change=10`)** and categorical column **`[25]`**.
- **Confirmed:** `XGBRegressor` uses **`tree_method="hist"`**, **`n_jobs=2`**, **`subsample=0.8`**, **`colsample_bytree=0.8`**, and MSVC binary **`xgboost.dll`** (`USE_OPENMP=true`, `MM_PREFETCH_PRESENT=true`, `BUILTIN_PREFETCH_PRESENT=false`, `USE_CUDA=true [12, 9]`).
- **Confirmed:** Reported Batch 2 prediction discrepancies occurred specifically on the two OpenMP histogram-boosting families (`XGBoost ~13,349`, `HistGBR ~13,249`), whereas `RandomForest` and `Ridge` stayed aligned.

---

## 7. Hypotheses Requiring Further Testing

| # | Candidate Explanation (Investigation D) | Assessment & Plausibility Status |
|---|---|---|
| 1 | **Native XGBoost binary/build differences** (`MSVC xgboost.dll` vs. `GCC libxgboost.so`) | **HIGHLY PLAUSIBLE (Hypothesized)** — Needs cross-OS isolated `n_jobs=1` vs `n_jobs=2` test to separate compiler/SIMD math from thread scheduling. |
| 2 | **CPU histogram implementation differences** (`hist` 256/255 quantile binning vs. exact splits) | **HIGHLY PLAUSIBLE (Hypothesized)** — Explains why `XGB(hist)` + `HistGBR` diverged while exact `RandomForest` remained stable. |
| 3 | **OpenMP or thread scheduling effects** (`HistGBR` `12` MSVC threads vs. ~`2` Colab GNU threads; `XGB` `n_jobs=2` `vcomp` vs `libgomp`) | **HIGHLY PLAUSIBLE (Confirmed asymmetry on Windows; causal effect untested)** — Easily tested by setting `OMP_NUM_THREADS=1` & `n_jobs=1` on both OSes. |
| 4 | **Floating-point reduction order** in parallel bin `sum(grad)/sum(hess)` | **HIGHLY PLAUSIBLE Mechanism** underlying (1) & (3). |
| 5 | **HistGBR early-stopping behavior** (`validation_fraction=0.1` on `68` rows, `tol=1e-07`, `n_iter_no_change=10`) | **HIGHLY PLAUSIBLE Amplifier** — Compare `best_iter_` / `n_iter_` and test `early_stopping=False`. |
| 6 | **Different estimator-internal data partitioning** (e.g., `XGB` C++ RNG / `HistGBR` stratified vs uniform internal split across sklearn versions if versions differ) | **MODERATELY PLAUSIBLE (Pending Colab versions check)** — Unverified if Colab installed exact `sklearn 1.8.0` & `xgboost 3.2.0` vs older versions under Python `<3.12`. |
| 7 | **Native numerical-library differences (`BLAS` / `NumPy`)** | **LOW IMPACT HERE** — Same OpenBLAS differences would affect `Ridge` most, yet `Ridge` showed only negligible differences; preprocessing already matches bit-for-bit (`d063c1c8...`). |
| 8 | **Other evidence-supported causes** (`HistGBR categorical_features=[25]` categorical bitset tie-breaking & `XGB` subsample=`0.8` + colsample=`0.8` compounding on heterogeneous `36`-state scales) | **MODERATELY PLAUSIBLE Amplifier** — Small `679`-row state panels span ~`10` to `131,852` demographic events, so a single shifted split between large states yields `~13k` swings. |

---

## 8. Recommended Minimal Controlled Experiment (Awaiting Explicit Authorization — NOT Executed)

Before modifying any project policy or running any cross-OS reproduction fixes, we propose **one lightweight, strictly read-only/in-memory diagnostic script** on Windows and Colab (zero writes to `experiments/` or `reports/`, zero December data accessed, zero Batch 2 files touched):

1. **Exact Input Slice:** Use ONLY the exact verified `679 × 26` transformed array `X_array` (`SHA-256: d063c1c8e68ce151668d40a197ce76a04e4baaddbc546c60776f3b4c8cf27203`) and `y_train` (`SHA-256: 62f29b5f0957777d84f581a69b37183870c4f939e678ab0997dd0e7cf0b3692d`) at `(total_demo, h=1, state, cutoff="2025-11-09")`, predicting strictly on `cutoff_slice.val_mask` (`252` validation rows `2025-11-10..2025-11-16`; zero December rows).
2. **Proposed `4`-Run Matrix (Run Identically in Both Windows & Colab):**
   - **Run 1 (`xgb_baseline_cfg`):** `XGBRegressor(objective="reg:squarederror", max_depth=4, lr=0.05, n_estimators=200, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cpu", n_jobs=2, random_state=42)` — isolates raw cross-OS `XGB` difference.
   - **Run 2 (`xgb_single_thread_exact`):** Same `XGBRegressor` with **`n_jobs=1`** (and a second check with `tree_method="exact"` vs `"hist"`) — directly isolates OpenMP thread scheduling vs. histogram approximation vs. MSVC/GCC binary math.
   - **Run 3 (`hgbr_baseline_cfg`):** `HistGradientBoostingRegressor(loss="squared_error", max_depth=6, lr=0.08, min_samples_leaf=15, max_iter=200, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, categorical_features=[25], random_state=42)` under default OpenMP vs. **`OMP_NUM_THREADS=1`** (`threadpool_limits(limits=1, user_api="openmp")`) — records **`n_iter_`** and isolates `12`-vs-`2` OpenMP threads.
   - **Run 4 (`hgbr_no_early_stop`):** Same `HistGBR` with **`early_stopping=False`** + `OMP_NUM_THREADS=1` — isolates whether validation-loss stopping caused the `~13,249` jump.
3. **Compare Diagnostics Without Overwriting Any Artifact:** Record only in-memory `val_pred_sha256`, `max_abs_diff`, `n_iter_`, and serialized booster JSON tree-node count (`save_model` in `tempfile`).

**Safety Guarantee:** No official artifacts will be touched; awaiting your explicit go-ahead before running this controlled test.

---

## 9. Safety & Artifact-Integrity Verification

- **Git Status Before Investigation:** Clean tracked files; only pre-existing untracked `reports/phase5_windows_vs_colab_preprocessing_diagnostic.md` (commit `bcdc23e`).
- **Git Status After Investigation:** Verified zero modifications to `src/`, `configs/`, `data/`, `experiments/`, frozen Batch 2 `.joblib`/`.metadata.json`, or Phases 1–5.4.3 reports; **only** `reports/phase5_windows_colab_estimator_reproducibility_diagnostic.md` created as requested.
- **Execution Flags:** Confirmed untouched; `0` model training runs executed during this session.
