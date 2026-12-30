# Phase 5.4.2 — Windows vs. Google Colab Reproducibility Final Closure Report

- **Project:** UIDAI Intelligence Platform
- **Commit Baseline:** `bcdc23e`
- **Status:** **FORMALLY CLOSED** (Documentation & Evidence Consolidation Only; Zero Code/Model/Artifact Modifications)
- **Generated Date:** `2026-12-30`
- **Companion Diagnostic Reports:**
  - [phase5_windows_vs_colab_preprocessing_diagnostic.md](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_windows_vs_colab_preprocessing_diagnostic.md)
  - [phase5_windows_colab_estimator_reproducibility_diagnostic.md](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_windows_colab_estimator_reproducibility_diagnostic.md)

---

## 1. Executive Summary

Following earlier Batch 2 cross-platform comparisons in which **Random Forest** (`practically identical`), **Ridge Raw** (`negligible differences`), and **Ridge Log1p** (`very small differences`) replicated closely between Windows 11 and Google Colab Linux while **XGBoost** (`~13,349` max diff) and **HistGBR** (`~13,249` max diff) diverged on identical prediction keys, a three-stage strictly controlled reproducibility investigation was conducted without modifying model configurations or rerunning official Batch 2 experiments.

Across the representative `(target="total_demo", horizon=1, geography_level="state", cutoff="2025-11-09")` fold (`679` training rows, `252` November validation rows; zero December data):

1. **Preprocessing Parity Is Bit-Exact (`100%` SHA-256 Match):** All four dataset, training, and validation array fingerprints—`train X` (`d063c1c8...`), `train y` (`62f29b5f...`), `val X` (`18ad698c...`), and `val y` (`57712b75...`)—match **bit-for-bit** across Windows 11 and Google Colab under identical package versions (`NumPy 2.6.0`, `SciPy 1.18.1`, `Pandas 2.3.3`, `scikit-learn 1.8.0`, `XGBoost 3.2.0`, `Joblib 1.5.3`).
2. **HistGradientBoostingRegressor (`HistGBR`) Is Bit-Exact on the Tested Fold Across All Three Variants:** All three controlled HistGBR runs (`default threads ES=True`, `1 thread ES=True`, and `1 thread ES=False`) produced **identical prediction SHA-256 hashes, `MAE`, and `RMSE`** across Windows (`12` MSVC `vcomp140` threads) and Google Colab (`2` GNU `libgomp` threads).
3. **XGBoost (`tree_method="hist"`) Diverges Between Windows and Colab Even at `n_jobs=1`:** Despite identical `XGBRegressor` configuration, seed (`42`), `xgboost 3.2.0`, and bitwise-identical inputs, Windows (`a646ad45...` at `n_jobs=2`; `d41a9dc7...` at `n_jobs=1`) and Colab (`857deefbe...` at both `n_jobs=2` and `n_jobs=1`) produced materially different predictions (`MAE = 2,440.18` / `2,364.89` on Windows vs. `2,226.13` on Colab).

The investigation is formally closed for practical purposes with frozen official Batch 2/3 artifacts preserved intact, enabling progression directly to **Phase 5.5 (Decision Layer implementation)**.

---

## 2. Investigation Objective

Establish with cryptographic and empirical precision whether cross-platform prediction divergence between Windows 11 (`C:\Users\Khushi\Desktop\All Projects\New folder (3)\uidai-intelligence-platform`) and Google Colab (`/content/uidai_colab_project`) stems from:
1. Dataset loading, row ordering, or feature-engineering differences;
2. `TargetEncoder` / `OrdinalEncoder` preprocessing non-determinism;
3. OpenMP thread scheduling (`12` vs. `2` logical CPUs) or `HistGBR` early stopping; or
4. Native cross-OS estimator execution (`MSVC` vs. Linux `GCC/libgomp` / CPU histogram builds)—without altering frozen manifests, source code, or official Batch 2/3 results.

---

## 3. Experimental Methodology

1. **Zero-Mutation Read-Only Isolation:** All tests executed strictly in memory on the existing Phase 3 feature store (`data/processed/feature_store/`) using unmodified project functions (`load_prepared_forecasting_source`, `build_ml_feature_dataframe`, `build_validation_cutoff_slices`, `split_ml_features_target_meta`, `build_tree_preprocessor`).
2. **Pre-December Boundary:** Training used strictly `cutoff="2025-11-09"` (`679` rows, `target_date <= 2025-11-09`), and validation predicted strictly `2025-11-11..2025-11-17` (`252` rows, `< 2025-12-01`). December 2025 data was never accessed.
3. **Byte-Level Hash Verification:** Array SHA-256 digests were computed via `hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()` on `float64` arrays.
4. **Fixed Controlled Parameter Matrix:**
   - **Experiment A (`XGBRegressor`, `random_state=42`):** `objective="reg:squarederror"`, `max_depth=4`, `learning_rate=0.05`, `n_estimators=200`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method="hist"`, `device="cpu"`, testing `n_jobs=2` (baseline) vs. `n_jobs=1` (variant).
   - **Experiment B (`HistGradientBoostingRegressor`, `random_state=42`):** `loss="squared_error"`, `max_depth=6`, `learning_rate=0.08`, `min_samples_leaf=15`, `max_iter=200`, `validation_fraction=0.1` (`68` internal rows), `n_iter_no_change=10`, `tol=1e-07`, `categorical_features=[25]`, testing: (1) default OpenMP + `early_stopping=True`, (2) `1` OpenMP thread (`threadpool_limits(1, user_api="openmp")`) + `early_stopping=True`, and (3) `1` OpenMP thread + `early_stopping=False`.

---

## 4. Environment Comparison

| Component | Windows Local (`i5-1235U`) | Google Colab CPU VM | Notes |
|---|---|---|---|
| **OS** | `Windows 11` (`Windows-11-10.0.26200-SP0`, `AMD64`) | `Linux` (`x86_64`) | Different ABI (`WindowsPE` vs. ELF) |
| **Python** | `3.13.1` (`MSC v.1942 64 bit`) | `3.13.18` | Same minor version (`3.13`), patch `1` vs `18` |
| **NumPy** | `2.6.0` | `2.6.0` | Exact version match |
| **SciPy** | `1.18.1` | `1.18.1` | Exact version match |
| **Pandas** | `2.3.3` | `2.3.3` | Exact version match |
| **Scikit-learn** | `1.8.0` | `1.8.0` | Exact version match |
| **XGBoost** | `3.2.0` (`xgboost.dll`, MSVC, `MM_PREFETCH=True`, `BUILTIN_PREFETCH=False`, `USE_CUDA=True [12,9]`) | `3.2.0` (Linux ELF `libxgboost.so`) | Exact version match; distinct native binary builds |
| **Joblib** | `1.5.3` | `1.5.3` | Exact version match |
| **CPU / Logical Processors** | `Intel 12th Gen i5-1235U` / **`12` logical CPUs** | **`2` logical CPUs** | Thread pool disparity (`12` vs `2`) |
| **OpenMP Runtime** | **MSVC `vcomp140` (`vcomp140.dll`)** | **GNU `libgomp`** | Distinct OpenMP runtime implementations |
| **BLAS** | `OpenBLAS` (`libscipy_openblas v0.3.31.dev`) | `OpenBLAS` | Convex `Ridge` remained aligned |

---

## 5. Input Fingerprint Verification

Both Windows and Google Colab produced identical source and preprocessed SHA-256 digests (`0` mismatches):

| Artifact / Tensor (`total_demo`, `h=1`, `state`, `cutoff=2025-11-09`) | Shape / Dtype | Verified SHA-256 (Identical on Windows & Colab) | Status |
|---|---|---|---|
| **Prepared Dataset Fingerprint (`4` Parquets)** | `(388448, 36)` | `53816c37c9c028146337cdcfdfe79ee3eb6400114c2716116f88c763ba53b1b8` | **`EXACT MATCH`** |
| **Training Matrix (`X_tr_arr`)** | `(679, 26)` `float64` (`74` `NaN`, `0` `Inf`) | `d063c1c8e68ce151668d40a197ce76a04e4baaddbc546c60776f3b4c8cf27203` | **`EXACT MATCH`** |
| **Training Target (`y_train`)** | `(679,)` `float64` | `62f29b5f0957777d84f581a69b37183870c4f939e678ab0997dd0e7cf0b3692d` | **`EXACT MATCH`** |
| **Validation Matrix (`X_val_arr`, `Nov 11–17`)** | `(252, 26)` `float64` | `18ad698ce31e44b7677df6e4128320eecea28c6a45d482d7c3fb0f26dabb4fb7` | **`EXACT MATCH`** |
| **Validation Target (`y_val`, `Nov 11–17`)** | `(252,)` `float64` | `57712b7537c717405a330e2408bcdda4b845c70a60b360e6c007b57bd49b5edb` | **`EXACT MATCH`** |

---

## 6. Controlled Estimator Results

### 6.1 Windows Local Results

| Experiment | Params Highlight | `n_iter_` / Trees | Runtime (s) | Prediction SHA-256 (`val_pred`) | Booster JSON SHA-256 | MAE | RMSE |
|---|---|---:|---:|---|---|---:|---:|
| **XGB `n_jobs=2`** | `hist`, `seed=42`, `n_jobs=2` | `200` | `0.3501` | `a646ad45138892750f30b1fe8055c0d3928d970bc2f533ad4cf497bbbcb5e3f3` | `d9411c2f0d2ac07a19d49b4ee85e295719f6d21bebe0d9e72e89b3e519416914` | `2,440.18` | `7,016.81` |
| **XGB `n_jobs=1`** | `hist`, `seed=42`, `n_jobs=1` | `200` | `0.2976` | `d41a9dc734653bd2c33aa13fce256535fc945f5b0360e2c16c071082dbfc19dd` | `942712ff449f79bee9c6f1964a0824bce0d6440d2803f692bf6cec6ad262491c` | `2,364.89` | `6,933.08` |
| **HistGBR default threads, `ES=True`** | `12` OpenMP threads (`vcomp140`), `ES=True` | `30` | `0.5160` | `684763ad7bb6c4ca4f06207d24956f468c49115ef51b0e4ffc391f64e631ccab` | — | `2,907.16` | `7,590.91` |
| **HistGBR `1` thread, `ES=True`** | `1` OpenMP thread, `ES=True` | `30` | `0.2204` | `684763ad7bb6c4ca4f06207d24956f468c49115ef51b0e4ffc391f64e631ccab` | — | `2,907.16` | `7,590.91` |
| **HistGBR `1` thread, `ES=False`** | `1` OpenMP thread, `ES=False` | `200` | `0.6403` | `78d1d4c835498c72e1d5c613a181ae08f94365f6bb8b313be81921786a4975de` | — | `2,476.84` | `7,100.55` |

### 6.2 Google Colab Results

| Experiment | Params Highlight | Prediction SHA-256 (`val_pred`) | MAE | RMSE |
|---|---|---|---:|---:|
| **XGB `n_jobs=2`** | `hist`, `seed=42`, `n_jobs=2` | `857deefbe6086de133e70985e9f9d23d894bc6761c880af9d149df3c9af9c6df` | `2,226.13` | `6,456.10` |
| **XGB `n_jobs=1`** | `hist`, `seed=42`, `n_jobs=1` | `857deefbe6086de133e70985e9f9d23d894bc6761c880af9d149df3c9af9c6df` | `2,226.13` | `6,456.10` |
| **HistGBR default threads, `ES=True`** | `2` OpenMP threads (`libgomp`), `ES=True` | `684763ad7bb6c4ca4f06207d24956f468c49115ef51b0e4ffc391f64e631ccab` | `2,907.16` | `7,590.91` |
| **HistGBR `1` thread, `ES=True`** | `1` OpenMP thread, `ES=True` | `684763ad7bb6c4ca4f06207d24956f468c49115ef51b0e4ffc391f64e631ccab` | `2,907.16` | `7,590.91` |
| **HistGBR `1` thread, `ES=False`** | `1` OpenMP thread, `ES=False` | `78d1d4c835498c72e1d5c613a181ae08f94365f6bb8b313be81921786a4975de` | `2,476.84` | `7,100.55` |

---

## 7. Cross-Platform Comparison

| Experiment Configuration | Windows `val_pred_sha256` (Prefix) | Colab `val_pred_sha256` (Prefix) | Windows vs. Colab MAE / RMSE | Cross-OS Parity |
|---|---|---|---|---|
| **XGB `n_jobs=2`** | `a646ad45...` | `857deefb...` | `2,440.18 / 7,016.81` vs. `2,226.13 / 6,456.10` | **`DIVERGENT`** (`+214.05` MAE diff) |
| **XGB `n_jobs=1`** | `d41a9dc7...` | `857deefb...` | `2,364.89 / 6,933.08` vs. `2,226.13 / 6,456.10` | **`DIVERGENT`** (`+138.76` MAE diff) |
| **HistGBR default, `ES=True`** | `684763ad...` | `684763ad...` | `2,907.16 / 7,590.91` vs. `2,907.16 / 7,590.91` | **`BITWISE IDENTICAL`** |
| **HistGBR `1` thread, `ES=True`** | `684763ad...` | `684763ad...` | `2,907.16 / 7,590.91` vs. `2,907.16 / 7,590.91` | **`BITWISE IDENTICAL`** |
| **HistGBR `1` thread, `ES=False`** | `78d1d4c8...` | `78d1d4c8...` | `2,476.84 / 7,100.55` vs. `2,476.84 / 7,100.55` | **`BITWISE IDENTICAL`** |

Within-platform contrasts observed directly:
- **XGBoost thread sensitivity:** On Windows, changing `n_jobs=2` -> `n_jobs=1` changed predictions by `max_abs_diff = 5,209.01`, `mean_abs_diff = 342.67` (`booster_json_sha256` shifted `d9411c2f...` -> `942712ff...`). On Colab, both `n_jobs=2` and `n_jobs=1` yielded the identical digest `857deefb...` (`MAE 2,226.13`).
- **HistGBR early-stopping sensitivity (symmetric on both platforms):** Changing `early_stopping=True` (`n_iter_=30`) to `False` (`n_iter_=200`) shifted predictions identically on Windows and Colab (`684763ad...` -> `78d1d4c8...`; measured `max_abs_diff = 14,447.83`, `mean_abs_diff = 1,455.01` on Windows).

---

## 8. Confirmed Findings

1. **Preprocessing is 100% reproducible:** All data, target encoding, ordinal encoding, and missingness patterns (`74` `NaN`s) are bitwise identical on the tested fold across Windows and Colab.
2. **HistGBR is bitwise identical across Windows and Colab on all three tested configurations** of `(total_demo, h=1, state, 2025-11-09, l2_d6)`.
3. **XGBoost predictions diverge across Windows and Colab** despite identical input fingerprints, identical package versions (`3.2.0`), and identical hyperparameters (`n_jobs=2` and `n_jobs=1` both differ from Colab's `857deefb...`).
4. **XGBoost exhibits platform-asymmetric thread sensitivity:** Changing `n_jobs` from `2` to `1` alters predictions on Windows (`12`-CPU Intel i5-1235U) but produces identical predictions on Colab (`2`-vCPU VM).
5. **HistGBR OpenMP thread count does not alter predictions** in either environment (`default` vs. `1` thread match bit-for-bit on both OSes).
6. **Disabling HistGBR early stopping changes `n_iter_` from `30` to `200`** and shifts predictions identically on both Windows and Colab (`684763ad...` -> `78d1d4c8...`).

---

## 9. Unresolved Hypotheses

*(Documented transparently without claiming a definitive root cause, as additional low-level C++ binary/profiling experiments were intentionally avoided per closure scope.)*

- **Native XGBoost compiler/binary differences:** `MSVC v.1942` Windows `xgboost.dll` (`USE_CUDA=True`, `MM_PREFETCH_PRESENT=True`, `BUILTIN_PREFETCH_PRESENT=False`) vs. Linux GCC/Clang `libxgboost.so` compilation and math intrinsics.
- **CPU histogram implementation differences:** Platform-specific floating-point binning/sketching or tree-building code paths inside `tree_method="hist"` under differing CPU architectures/vector instructions.
- **OpenMP and floating-point reduction behavior:** Non-associative parallel summation order differences across MSVC `vcomp140` vs. GNU `libgomp` (consistent with `n_jobs=2` vs. `1` changing Windows outputs while leaving `2`-vCPU Colab unchanged).
- **Platform-specific numerical behavior:** Subtle `float32`/`float64` rounding differences in internal XGBoost buffers (as XGBoost stores internal `hist` split values and gradients in single-precision floats) cascading across `200` boosting rounds on heterogeneous state targets.

---

## 10. Limitations

1. **Single-Fold Scope Guardrail:** This controlled diagnostic examined **one representative state-level fold** (`total_demo`, `h=1`, `state`, `cutoff=2025-11-09`, `679` train / `252` val rows). It is **not proof of identical cross-platform behavior across every one of the `240` historical Batch 2 fits**—particularly noting that earlier multi-fold Batch 2 comparisons reported `~13,249` discrepancy on HistGBR across different folds/losses/cutoffs (`total_bio`, `h=7`, `l1` loss, or district grain), which were outside this single-fold controlled matrix.
2. **Algorithm Boundary:** Only `tree_method="hist"` was evaluated for XGBoost per Phase 3 boundaries (`tree_method="exact"` was deliberately excluded as a distinct algorithm).

---

## 11. Research Reproducibility Implications

1. **Artifact Lineage Must Be Environment-Pinned:** Exact cryptographic reproduction of serialized `.joblib` `XGBRegressor(tree_method="hist")` models is **platform-bound** (Windows MSVC vs. Linux Colab ELF); therefore, frozen official artifacts from Windows (`ml_validation_selection_manifest.json`, SHA-256 `5bb71db6...`) serve as the single canonical benchmark lineage.
2. **Statistical Conclusions Remain Robust:** Even across cross-OS `XGBoost` variance (`MAE 2,440.18` Windows vs. `2,226.13` Colab on one Nov `11–17` validation slice), official Phase 5.4.2 Batch 3 conclusions—namely that ML beats baselines on held-out December in `4/8` settings (`total_demo` short-horizon strong gains) and trails adaptive baselines on biometric/district `h=7` settings under December regime shifts—are governed by verified frozen `.joblib` checkpoints rather than unverified mixed-OS training.
3. **Histogram Sensitivity Awareness for Future Engineering:** Both XGBoost internal C++ threading (`n_jobs`) and HistGBR `early_stopping=True` on tiny state subsets (`68` internal rows) can swing predictions by `5k–14k`, informing Phase 5.5+ governance thresholds and future walk-forward model validation.

---

## 12. Final Closure Decision

- **Formal Decision:** **CLOSED FOR PRACTICAL PURPOSES.**
- **Actions Locked:**
  - Do **NOT** modify `src/forecasting/` estimator definitions, random seeds, or model parameters.
  - Do **NOT** retrain official Phase 5.4.2 Batch 2 `.joblib` artifacts or overwrite Batch 3 December outputs.
  - Retain [baseline_validation_selection_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/baselines/baseline_validation_selection_manifest.json) (`863e67e7...`), [ml_validation_selection_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/ml/ml_validation_selection_manifest.json) (`5bb71db6...`), and [phase5_4_2_batch3_test_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_2_batch3_test_manifest.json) (`53cb1992...`) as canonical, immutable project artifacts.

---

## 13. Next Project Milestone: Phase 5.5 Decision Layer

With Phase 5.4.2 cross-platform diagnostics formally closed and **Phase 5.5.1 (Decision Layer Policy Design & Output Contract)** already specified in [phase5_5_1_decision_layer_design.md](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_5_1_decision_layer_design.md), [phase5_5_decision_policy.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_5_decision_policy.yaml), and [phase5_5_1_forecast_output_contract.md](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_5_1_forecast_output_contract.md), the next authorized milestone is **Phase 5.5.2 — Decision Layer Implementation & Contract Tests** (routing, abstention gates, SHA-256 verification, and unified output generation over the frozen Windows artifacts).

---

## Appendix — Repository & Artifact Integrity Verification

- **Pre-Report Checksum Audit:** `baseline_man=863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809`, `ml_man=5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b`, `batch3_man=53cb19929c7e9f416586c1cd309399c4ed7eccdaa395cccc0537b141d647d023`, `all_20_artifacts_ok=True`.
- **Tracked Source & `UIDAI/` Status:** Unmodified (`0` tracked modifications; zero commits pushed; untracked Colab readiness files untouched).
