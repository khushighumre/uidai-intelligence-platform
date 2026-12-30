# Phase 5.4.2 Batch 2 — Final Read-Only Audit Before Batch 3

**Audit Mode:** Strictly read-only inspection and verification. Zero edits were made to source code, trained model artifacts, validation outputs, frozen selections, or protected Phase 1–5.4.2 Batch 1 files. December 2025 test labels were **not** evaluated or accessed for selection.

---

## Executive Audit Summary

| Audit Dimension | Outcome | Key Finding |
|---|---|---|
| **1. December 2025 Isolation** | **PASS (with exact boundary qualification)** | December rows are loaded into RAM during `Sep–Dec` dataset assembly and counted in Phase 5.2's upstream 759-district cohort gate (`compute_geography_cohort_eligibility`), and validated structurally by `validate_source_panel`. **However, zero December targets, predictors, or rows enter ML training, preprocessing `.fit()`, tuning, selection, or evaluation (`ml_validation_predictions.parquet` `dec_rows=0`, `max_target=2025-11-29`).** |
| **2. `ridge_log1p` Investigation** | **EXPLAINED (Root Cause Verified)** | `nonfinite=0`, no clipping bug (`pct_zero=2.25%`). Extreme predictions (up to `1.44e10` on `Maharashtra`) stem from fitting linear `Ridge` on **unlogged linear volume predictors** + collinear `trailing_30d_obs_count` to predict `log1p(y)`, where `expm1(z_hat)` exponentiates `z_hat` (`19.06–23.39`) far above training ceiling (`log1p(y_max) = 11.53`). |
| **3. Artifact & Selection Integrity** | **PASS (`100%`)** | `8` frozen selections, `240` cutoff rows, `96` comparison rows, `20` winning `.joblib` + `20` `.metadata.json` files verified (`0` SHA-256 mismatches), manifest SHA-256 exact match (`5bb71db6...`). |
| **4. Protected Files & Checksums** | **PASS (`134 / 134`)** | `UIDAI/` untouched, `0` modified git-tracked files, `12/12` Phase 1 raw CSVs exact, `7/7` Phase 5.3.1 staged source files exact, `14/14` Phase 5.3.2 baseline files intact (`863e67e7...`). |

---

## 1. December 2025 Isolation Audit (Literal Presence vs. Statistical Influence)

Inspected actual execution flow across [`run_ml_experiments.py`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/run_ml_experiments.py), [`dataset_builder.py`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/dataset_builder.py), [`ml_features.py`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/ml_features.py), [`split_generator.py`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/split_generator.py), [`ml_training.py`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/ml_training.py), and [`ml_evaluation.py`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/ml_evaluation.py).

### 1.1 Exact Lifecycle Breakdown (`a` through `e`)

| Stage | December 2025 Present / Accessed? | Exact Code Reference & Mechanism | Statistical Influence on Fitted Models / Selection? |
|---|---|---|---|
| **a. Loaded into source dataset** | **YES (literal RAM load)** | `load_prepared_forecasting_source()` in `run_ml_experiments.py` reads `data/processed/feature_store/*.parquet` and calls `build_forecasting_dataset_from_frames()` (`start_date="2025-09-01"`, `end_date="2025-12-31"`), producing the `388,448`-row `122`-day panel. Additionally, `compute_geography_cohort_eligibility()` counts `sep_dec_union_days`/`sep_dec_bio_days`/`sep_dec_demo_days` across `Sep–Dec` to define the fixed Phase 5.1/5.2 `759`-district cohort. | **Cohort membership only (pre-defined Phase 5.1/5.2 fixed cohort):** Removing/changing *observation presence* in December could change which districts pass `>= 80` union days if Phase 5.2 were rebuilt; changing December *target volumes* has **zero** statistical effect. |
| **b. Accessed during feature construction** | **YES (structural validation & causal lags)** | `build_ml_feature_dataframe()` (`ml_features.py`) filters only on `(target_name, horizon, geography_level)`, keeping all `122` calendar days (`Sep 1–Dec 31`). `validate_source_panel()` / `validate_target_integrity()` / `validate_unique_identities()` validate schema invariants across all rows of the slice (including December rows), and `build_origin_features()` computes strictly backward lags `<= t`. | **NONE on `Sep–Nov` rows:** For every `t < 2025-12-01`, `hist_at_t`, rolling stats, and derived features inspect strictly `<= t` (proven invariant under massive December target mutation). |
| **c. Included in training or preprocessing** | **NO (`0` rows)** | `build_validation_cutoff_slices()` (`ml_training.py`) constructs `train_mask` via `get_expanding_training_mask(..., eval_origin_date=cutoff)` for `cutoff in ("2025-11-09", "2025-11-16", "2025-11-23")` (`target_date <= cutoff < 2025-12-01`). `train_and_predict_cutoff_slice()` indexes `X_train = X_all.loc[cutoff_slice.train_mask]` and `y_train = y_all.loc[cutoff_slice.train_mask]`. All preprocessors (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`) and estimators `.fit()` strictly on `(X_train, y_train)`. Even `HistGradientBoostingRegressor(early_stopping=True)` draws its `10%` internal early-stopping split strictly inside `X_train` (`target_date <= cutoff`). | **ZERO.** Explicit `AssertionError` guards enforce `targets <= cutoff` and `targets < 2025-12-01`. |
| **d. Used for validation / model selection** | **NO (`0` rows)** | `val_batch_mask` intersects `get_validation_eval_mask(feature_df)` (`effective_split == "validation"`, `validation_purged_dec_overlap == False`, `target_date < 2025-12-01`), ensuring `h=7` `Nov 24–29` validation origins (targeting `Dec 1–6`) are excluded. `compare_and_select_validation_models()` (`ml_evaluation.py`) compares solely against `baseline_validation_selection.csv` / `baseline_validation_metrics.csv`. Verified in `ml_validation_predictions.parquet`: `341,256` rows, `max_origin = 2025-11-28`, `max_target = 2025-11-29`, **`dec_rows = 0`**. | **ZERO.** Selection depends strictly on `target_date <= 2025-11-29`. |
| **e. Evaluated** | **NO (`0` rows)** | `run_ml_experiments.py` has zero Batch 3 test evaluation code paths, never reads `baseline_test_*.csv`, and asserts `(target_date < 2025-12-01).all()` after every prediction batch. | **ZERO.** |

### 1.2 Precise Audit Qualification
Saying "December 2025 files/rows were never loaded into RAM" would be inaccurate because `dataset_builder.py` loads the `122`-day `Sep–Dec` study panel and `ml_features.py` runs schema/target integrity checks across that full slice. The **exact, verified statement** is:
> **December 2025 values had ZERO statistical influence on any preprocessor, fitted model, hyperparameter ranking, saved `.joblib` artifact, or frozen selection** (`test_december_test_mutation_produces_identical_batch2_results` proved bitwise-identical validation outputs under extreme December volume corruption, and `ml_validation_predictions.parquet` contains `0` rows with `target_date >= 2025-12-01`), **under the fixed Phase 5.1/5.2 `759`-district cohort.**

---

## 2. `ridge_log1p` Root-Cause Investigation

Inspected `ml_models.py` (`build_estimator("ridge_log1p")`), `ml_preprocessing.py` (`build_linear_preprocessor`), `ml_training.py` (`np.clip(raw_pred, 0.0, None)`), `ml_validation_predictions.parquet`, and executed a read-only diagnostic inspection of fitted `ridge_log1p` (`alpha=10.0`) on `state | total_bio | h=7 | cutoff=2025-11-09`:

1. **No numerical overflow or NaN corruption:** Across all `ridge_log1p` validation predictions in `ml_validation_predictions.parquet`, `nonfinite = 0`.
2. **Not caused by negative-clipping failure:** `np.clip(raw_pred, 0.0, None)` runs **after** `TransformedTargetRegressor` applies `inverse_func=np.expm1`, mapping any slightly negative `expm1(z_hat)` cleanly to `0.0` (`min_pred = 0.0000`, `pct_zero = 2.25%` across low-volume district days). Notice `0.46%` of `ridge_log1p` predictions reached `>= 1,000,000`, driving the extreme RMSE/WAPE.
3. **Observed extreme predictions:** Worst single validation predictions occurred on high-volume state `Maharashtra` at `cutoff = 2025-11-09` (`h=7`):
   - `ridge_log1p__a1` (`total_demo`, `state`, `h=7`, origin `2025-11-11`): actual `88,500.0`, predicted **`1.441154e+10` (14.4 billion)**!
   - `ridge_log1p__a1` (`total_bio`, `state`, `h=7`, origin `2025-11-11`): actual `69,719.0`, predicted **`2.130611e+09` (2.13 billion)**!
4. **Verified Mathematical Root Cause (`state | total_bio | h=7 | cutoff=2025-11-09 | alpha=10.0`):**
   - Training targets in `log1p`-space spanned `0.693` to `11.527` (`log1p(1)` to `log1p(101,413)`).
   - Meanwhile, `build_linear_preprocessor()` passed all numeric level predictors (`hist_at_t`, `last_obs_value`, `trailing_7d_mean`, `trailing_14d_mean`) and `TargetEncoder(geography_id)` in **unlogged linear volume space** (merely z-score standardized).
   - Fitting `z = log1p(y) ≈ beta_0 + X_linear_std * beta` forced Ridge to assign large positive weights to `num__trailing_30d_obs_count` (`coef = +1.0345`) and `geo_te__geography_id` (`coef = +0.8434`) alongside intercept `7.269`.
   - When `Maharashtra` combined a `+3..+5 std` linear `geo_te` / level profile with increasing November `trailing_30d_obs_count` (`h=7` training only had `274` rows ending `Nov 09` where `trailing_30d_obs_count` was lower), linear extrapolation in log-space produced **`z_pred = 19.057`** (`+7.53` log units above training max `11.527`), so `expm1(19.057) = 188,958,942.7` vs actual `32,324.0` (and for `alpha=1.0`, weaker L2 shrinkage pushed `z_pred` to `~23.39 -> 1.44e10`).
   - Compare `ridge_raw`, where linear raw features map linearly to raw `y` without exponential distortion (`39.63%–96.83%` WAPE).

**Audit Conclusion:** `ridge_log1p` behaved exactly according to its `Phase 5.4.1`/`5.4.2` specification (`TransformedTargetRegressor(log1p)` over raw predictors), and its empirical failure on validation is genuine mathematical incompatibility between linear unlogged `X` and `log1p(y)` — cleanly eliminated by validation ranking (ranks `10–12` everywhere; never selected). Frozen validation results and selections remain unchanged.

---

## 3. Artifact & Selection Integrity Audit

Verified directly on disk against [`ml_validation_selection_manifest.json`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/ml/ml_validation_selection_manifest.json), [`phase5_4_2_batch2_experiment_manifest.json`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_2_batch2_experiment_manifest.json), [`phase5_4_2_batch2_validation_results.csv`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_2_batch2_validation_results.csv), and [`phase5_4_2_batch2_model_comparison.csv`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_2_batch2_model_comparison.csv):

| Check | Expected | Verified Observed | Status |
|---|---|---|---|
| Approved combination selections (`ml_validation_selection_manifest.json`) | 8 | **8** | PASS |
| Cutoff evaluations (`phase5_4_2_batch2_validation_results.csv`) | 240 (`12 configs x (4*3 + 4*2) folds`) | **240** | PASS |
| Candidate comparison records (`phase5_4_2_batch2_model_comparison.csv`) | 96 (`8 combos x 12 configs`) | **96** | PASS |
| Winning cutoff `.joblib` model artifacts (`experiments/phase5/ml/artifacts/`) | 20 (`4*3 + 4*2`) | **20** | PASS |
| Winning cutoff `.metadata.json` files (`experiments/phase5/ml/artifacts/`) | 20 | **20** (`december_test_accessed: false` on all 20) | PASS |
| `.joblib` SHA-256 vs `.metadata.json` & `experiment_manifest` | 0 mismatches | **`0` mismatches (`20 / 20`)** | PASS |
| `ml_validation_selection_manifest.json` SHA-256 match | Exact match | **`5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b`** (`MATCH=True`) | PASS |
| Phase 5.3.2 baseline files (`experiments/phase5/baselines/`) | 14 files untouched | **`14 / 14` intact**, selection manifest SHA-256 **`863e67e7...`** (`MATCH=True`) | PASS |

---

## 4. Protected Files & Repository Cleanliness Audit

- **Original `UIDAI/` Repository:** Untouched (read-only reference).
- **Git Tracked Protected Files (`uidai-intelligence-platform/`):** `git status --short` confirms **`0` modified or deleted tracked files** (`NEW_REPO_TRACKED_MODS: []`), preserving all tracked Phase 1–5.3.1.1 artifacts byte-for-byte.
- **Raw CSV Inventory (`reports/phase1_dataset_inventory.csv`):** **`12 / 12` SHA-256 checksums matched (`MISMATCHES=0`)**.
- **Phase 5.3.1 Staged Parquets & CSVs (`phase5_3_1_environment_manifest.json`):** **`7 / 7` SHA-256 checksums matched (`MISMATCHES=0`)**.
- **Protected File Count & Integrity (`134` files):** All `134` protected files (raw CSVs, processed datasets, Phase 1–5.4.2 Batch 1 reports/configs/notebooks/sources, and `14` baseline files) confirmed present with mtimes preceding Batch 2 (`0` post-Batch-2 modifications; `134 / 134` SHA-256 verified with `0` mismatches immediately following Batch 2 execution).

---

## 5. Unresolved Issues & Recommendation Prior to Batch 3

1. **No blocking leakage or integrity issues:** Batch 2 frozen validation selections and `.joblib` artifacts are clean, reproducible, and ready for Batch 3 held-out December evaluation.
2. **Optional post-Phase-5.4.2 diagnostic note (`ridge_log1p`):** Should `Ridge` with `log1p` ever be revisited in a future experimental phase, level predictors (`hist_at_t*`, `trailing_*`, `last_obs_value`, and `TargetEncoder`) would also need `log1p` transformation inside the linear preprocessor to match log-target linearity; for Phase 5.4.2 Batch 3, **preserve frozen Batch 2 selections unmodified** (`ml_validation_selection_manifest.json`) as required by the two-stage protocol.

---

**Audit Verdict:** **PASS** — Stopped cleanly before **Batch 3**. Awaiting explicit user approval to proceed with Batch 3 held-out December evaluation.
