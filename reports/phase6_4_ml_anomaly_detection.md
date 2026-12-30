# UIDAI Intelligence Platform — Phase 6.4
## Multivariate ML Anomaly Detection Using Isolation Forest

**Status:** Complete  
**Scope:** Causal multivariate unsupervised anomaly detection (`IsolationForest`) trained and evaluated strictly on pre-December data (`2025-09-01` through `2025-11-29`). Held-out December 2025 rows (`date >= 2025-12-01`) remain completely unaccessed (`december_data_accessed = false`). Final Phase 6.5 severity calibration/classification is intentionally deferred.

---

## 1. Executive Summary

Phase 6.4 implements, benchmarks, and serializes deterministic causal `sklearn.ensemble.IsolationForest` pipelines in [ml_detectors.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/ml_detectors.py), consuming strictly causal Phase 6.2 features without raw operational counts, geographic identifiers, or future information.

Nine controlled candidate configurations were evaluated across chronological Sep–Nov development windows (`2025-09-01`–`2025-11-09` training; `2025-11-10`–`2025-11-29` validation; separate district and state models). Two production candidate models were selected and serialized with SHA-256 verification manifests:

- **Selected District Model:** `district__dual_update_core__iforest_c0p02_s42_v1` (`9` scale-invariant predictors, `contamination=0.02`, `n_estimators=100`, `max_samples=256`, `random_state=42`, `n_jobs=1`), achieving the strongest synthetic anomaly separation (`ROC-AUC = 0.9761`, `PR-AUC = 0.6051`), strong chronological rank stability across training cutoffs (`Spearman rho = 0.9581`, `Top-2% Jaccard = 0.6019`), `0.65%` validation flag rate (`54 / 8,250` scorable rows), `2.6102s` fit runtime, and `3.88 MB` peak traced memory.
- **Selected State Reference Model:** `state__state_dual_update__iforest_c0p02_s42_v1` (`10` scale-invariant predictors, `contamination=0.02`, `956` train / `396` scorable validation rows across 36 states), preserving strict district/state feature-space isolation (`Spearman rho = 0.9653`, `synthetic ROC-AUC = 0.9268`, `synthetic PR-AUC = 0.7255`, `0 / 396` flagged on validation at fixed `0.02` cutoff, `0.54 MB` peak memory).

---

## 2. Architecture, Leakage Controls & Preprocessing Pipeline

### 2.1 Strictly Enforced Exclusions & Grain Isolation
- **December Isolation (`HELD_OUT_DECEMBER_START = 2025-12-01`):** `_validate_chronological_frame` rejects `date >= 2025-12-01` (`DataPreparationError`) and `date < 2025-09-01` by default during development training and scoring.
- **Forbidden Columns (`FORBIDDEN_ML_ANOMALY_COLUMNS`):** Explicitly blocks `date`, `observation_date`, `state`, `district`, `parent_state`, `geography_level`, `geography_id`, `cohort_eligible`, `cohort_tier`, `cohort_exclusion_reason`, `total_bio`, `total_demo`, `total_enroll`, `active_pincodes*`, `observed_districts`, `pincode_multi_state_count`, and all Phase 3 `FORBIDDEN_FULL_PERIOD_COLUMNS` (`total_bio_sum`, `total_demo_sum`, `total_enroll_sum`, `total_operations`, etc.).
- **Grain Separation (`CONFIG_REQUIRED_GRAIN`):** District configurations (`dual_update_core`, `dual_update_calendar`, `tri_source_full`) reject state-grain frames, and `state_dual_update` rejects district-grain frames. Mixed-grain inputs raise `ValueError`.
- **Missing vs Zero Semantics:** Unobserved source days (`biometric_observed == False` / `demographic_observed == False`) or insufficient history (`*_hist_sufficiency_flag == False`) are routed to `scoring_status = "NOT_SCORABLE"` with `NaN` scores and explicit `unscorable_reason` (`SOURCE_UNOBSERVED` or `INSUFFICIENT_HISTORICAL_OBSERVATIONS`). Genuine observed zeros remain `SCORABLE`. Any `+/-inf` value raises `ValueError`.

### 2.2 Causal Feature Configurations Evaluated
1. **`dual_update_core` (9 predictors, district — SELECTED):**
   - `bio_log1p_dev_28d`, `demo_log1p_dev_28d`
   - `bio_short_vs_long_log1p_trend`, `demo_short_vs_long_log1p_trend`
   - `bio_per_active_pincode_log1p_dev_28d`, `demo_per_active_pincode_log1p_dev_28d`
   - `bio_district_share_log1p_dev_28d`, `demo_district_share_log1p_dev_28d`
   - `cross_bio_to_demo_log_ratio_dev_28d`
2. **`dual_update_calendar` (12 predictors, district):** Adds `bio_log1p_dev_dow`, `demo_log1p_dev_dow`, and `is_weekend`.
3. **`tri_source_full` (15 predictors, district):** Extends `dual_update_calendar` with `enroll_log1p_dev_28d`, `cross_bio_to_enroll_log_ratio_dev_28d`, and `cross_demo_to_enroll_log_ratio_dev_28d` (requiring all 3 sources observed and historically sufficient).
4. **`state_dual_update` (10 predictors, state — SELECTED REFERENCE):**
   - `bio_log1p_dev_28d`, `demo_log1p_dev_28d`, `bio_log1p_dev_dow`, `demo_log1p_dev_dow`
   - `bio_short_vs_long_log1p_trend`, `demo_short_vs_long_log1p_trend`
   - `bio_per_active_pincode_log1p_dev_28d`, `demo_per_active_pincode_log1p_dev_28d`
   - `cross_bio_to_demo_log_ratio_dev_28d`, `is_weekend`

### 2.3 Training-Only Preprocessing & Fixed Hyperparameters
Inside `_build_unfitted_iforest_pipeline`:
1. `SimpleImputer(strategy="median", add_indicator=True)` — computes training medians strictly inside `[train_start, train_end]` and creates binary missingness indicator columns only for predictors with training NaNs (e.g., `demo_per_active_pincode_log1p_dev_28d` and `cross_bio_to_demo_log_ratio_dev_28d` in `dual_update_core`; `bio_log1p_dev_dow` and `demo_log1p_dev_dow` in `state_dual_update`), never converting missingness to zero.
2. `RobustScaler()` — centers by training median and scales by training IQR.
3. `IsolationForest(n_estimators=100, max_samples=256, contamination=..., random_state=42, n_jobs=1)` — float32 matrix input, deterministic single-thread execution.

### 2.4 Scoring Output Contract (`ML_OUTPUT_COLUMNS`)
Every row scored by `score_isolation_forest` outputs 16 standardized columns:
`geography_level`, `geography_id`, `observation_date`, `model_version`, `decision_function_score`, `score_samples`, `anomaly_score` (`= -score_samples`), `binary_anomaly_indicator`, `raw_iforest_direction` (strictly `"UNDIRECTED_MULTIVARIATE"` on scorable rows, `"NOT_SCORABLE"` otherwise — never fabricating `HIGH`/`LOW` from raw Isolation Forest depth), `supporting_feature_direction_evidence` (marginal context only on flagged rows), `scoring_status`, `unscorable_reason`, `feature_configuration`, `missingness_indicators`, `missing_predictor_count`, `model_artifact_reference`.

---

## 3. Chronological Evaluation & Candidate Comparison

Chronological split boundaries across Sep–Nov 2025 (zero December rows loaded):
- **District:** `41,838` total candidate rows (`2025-09-01`–`2025-11-09`) / `19,262` scorable (`dual_update_*`) or `18,216` (`tri_source_full`); validation (`2025-11-10`–`2025-11-29`) `11,365` total rows / `8,250` scorable (`dual_update_*`) or `8,119` (`tri_source_full`).
- **State:** `2,023` total train rows / `956` scorable; `540` total validation rows / `396` scorable (`36` eligible states).

All 9 benchmarked configurations recorded in [isolation_forest_candidate_comparison.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/isolation_forest_candidate_comparison.csv):

| Model Version | Grain | Features | Contamination | Train / Val Scorable | Val Flagged (%) | `anom_q50` / `q95` / `q99` / `max` | Cutoff `rho` | Top-2% Jaccard | Syn ROC-AUC | Syn PR-AUC | Recall (4x / -85% / 5x) | Fit (s) | Peak MB |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| `district__dual_update_core__iforest_cauto_s42_v1` | district | 9 | `auto` | 19,262 / 8,250 | 319 (3.87%) | 0.3691 / 0.4884 / 0.5469 / 0.7068 | 0.9581 | 0.6019 | 0.9761 | 0.6051 | 0.74 / 0.80 / 0.96 | 2.02 | 3.90 |
| `district__dual_update_core__iforest_c0p01_s42_v1` | district | 9 | `0.01` | 19,262 / 8,250 | 16 (0.19%) | 0.3691 / 0.4884 / 0.5469 / 0.7068 | 0.9581 | 0.6019 | 0.9761 | 0.6051 | 0.07 / 0.09 / 0.60 | 2.66 | 3.88 |
| **`district__dual_update_core__iforest_c0p02_s42_v1`** *(SELECTED)* | district | 9 | `0.02` | 19,262 / 8,250 | **54 (0.65%)** | **0.3691 / 0.4884 / 0.5469 / 0.7068** | **0.9581** | **0.6019** | **0.9761** | **0.6051** | **0.21 / 0.25 / 0.78** | **2.61** | **3.88** |
| `district__dual_update_core__iforest_c0p05_s42_v1` | district | 9 | `0.05` | 19,262 / 8,250 | 185 (2.24%) | 0.3691 / 0.4884 / 0.5469 / 0.7068 | 0.9581 | 0.6019 | 0.9761 | 0.6051 | 0.49 / 0.65 / 0.94 | 1.62 | 3.88 |
| `district__dual_update_calendar__iforest_c0p02_s42_v1` | district | 12 | `0.02` | 19,262 / 8,250 | 26 (0.32%) | 0.3831 / 0.4985 / 0.5477 / 0.6494 | 0.9716 | 0.6418 | 0.9366 | 0.2907 | 0.00 / 0.07 / 0.07 | 1.84 | 5.15 |
| `district__tri_source_full__iforest_c0p02_s42_v1` | district | 15 | `0.02` | 18,216 / 8,119 | 21 (0.26%) | 0.3777 / 0.4776 / 0.5270 / 0.6088 | 0.9696 | 0.6300 | 0.9338 | 0.2413 | 0.00 / 0.03 / 0.01 | 2.66 | 6.07 |
| `state__state_dual_update__iforest_cauto_s42_v1` | state | 10 | `auto` | 956 / 396 | 31 (7.83%) | 0.3917 / 0.5125 / 0.5462 / 0.5721 | 0.9653 | 0.6000 | 0.9268 | 0.7255 | 0.40 / 1.00 / 0.24 | 2.78 | 0.48 |
| **`state__state_dual_update__iforest_c0p02_s42_v1`** *(SELECTED)* | state | 10 | `0.02` | 956 / 396 | **0 (0.00%)** | **0.3917 / 0.5125 / 0.5462 / 0.5721** | **0.9653** | **0.6000** | **0.9268** | **0.7255** | **0.00 / 0.16 / 0.00** | **3.77** | **0.54** |
| `state__state_dual_update__iforest_c0p05_s42_v1` | state | 10 | `0.05` | 956 / 396 | 2 (0.51%) | 0.3917 / 0.5125 / 0.5462 / 0.5721 | 0.9653 | 0.6000 | 0.9268 | 0.7255 | 0.08 / 0.64 / 0.04 | 1.48 | 0.54 |

### 3.1 Key Empirical Findings & Selection Rationale
1. **Why `dual_update_core` decisively beats `dual_update_calendar` and `tri_source_full`:** Including weekday deviation columns (`bio_log1p_dev_dow`, `demo_log1p_dev_dow`, missing in ~14.6% of early Sep–Oct rows) creates `SimpleImputer` indicator dimensions whose sparsity dilutes subspace isolation in 256-sample trees, dropping synthetic `PR-AUC` from `0.6051` to `0.2907` (`dual_update_calendar`) and `0.2413` (`tri_source_full`, which also excludes rows with incomplete `enrolment_observed` coverage).
2. **Contamination Parameter Is Operational Cutpoint Only:** Continuous `anomaly_score` (`-score_samples`) and ranking stability (`rho = 0.9581`) are invariant to `contamination`; only the binary `offset_` shift (`decision_function_score < 0`) moves (`dec_q50` shifts from `0.1309` at `auto` to `0.1910` at `0.02`). Selection of `contamination=0.02` is treated strictly as a nominal threshold (yielding `0.65%` district validation alerts and `0.00%` conservative state alerts), NOT an empirical estimate of anomaly prevalence. Final continuous-score percentile and consensus calibration belongs to Phase 6.5.
3. **Geographic Concentration Observation (Small-Volume Volatility):** Among the `54` validation rows flagged by `district__dual_update_core__iforest_c0p02_s42_v1`, top states by alert count were `Manipur (10)`, `Mizoram (5)`, `Arunachal Pradesh (5)`, `Maharashtra (5)`, `Meghalaya (5)`, `Sikkim (4)`, `Uttarakhand (4)`, `Dadra And Nagar Haveli And Daman And Diu (4)`, `Nagaland (3)`, `Chhattisgarh (2)`. Small Northeastern states and Union Territories show higher relative `log1p` proportional dispersion; Phase 6.5 must combine Isolation Forest continuous scores with volume context and statistical detectors before issuing operational alerts.

---

## 4. Saved Model Artifacts & Cryptographic Integrity

All serialized artifacts and comparison tables are stored under `experiments/phase6/anomaly_models/`:

- **Experiment Manifest:** [anomaly_model_experiment_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/anomaly_model_experiment_manifest.json)
- **Candidate Comparison Table:** [isolation_forest_candidate_comparison.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/isolation_forest_candidate_comparison.csv)
- **District Model Artifact:** [district__dual_update_core__iforest_c0p02_s42_v1.joblib](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/district__dual_update_core__iforest_c0p02_s42_v1.joblib) (`220,220` bytes)
  - SHA-256: `d9718a9093e529a46953c1f70c146c40aff5ac54631f06f6bd8922e99214fe91`
  - Training Data Fingerprint: `967b2831d128b7f13669a7ea0f077ffa194df4e30fc42c95180e9db6cc5f42e4`
  - Metadata: [district__dual_update_core__iforest_c0p02_s42_v1.metadata.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/district__dual_update_core__iforest_c0p02_s42_v1.metadata.json)
- **State Model Artifact:** [state__state_dual_update__iforest_c0p02_s42_v1.joblib](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/state__state_dual_update__iforest_c0p02_s42_v1.joblib) (`298,709` bytes)
  - SHA-256: `ae0385385ef17f59284099a607ff1a2b05cfb6c394dd7147eb1c06b93cea0f2d`
  - Training Data Fingerprint: `f001c72776ae213e54658427e99e2123f34866f46fa76d8b58084b6a24422038`
  - Metadata: [state__state_dual_update__iforest_c0p02_s42_v1.metadata.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/state__state_dual_update__iforest_c0p02_s42_v1.metadata.json)

---

## 5. Verification & Automated Test Results

Executed full Phase 6 automated test suite across feature construction, statistical detectors, and Isolation Forest ML detectors:

`python -m pytest tests/test_phase6_4_isolation_forest.py tests/test_phase6_3_statistical_detectors.py tests/test_phase6_2_anomaly_features.py -v`

- **Result:** **28 passed, 0 failed, 0 skipped** (`14` Phase 6.4 tests + `7` Phase 6.3 tests + `7` Phase 6.2 tests in `140.30s`).
- Verified behaviors in [test_phase6_4_isolation_forest.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase6_4_isolation_forest.py):
  - Deterministic training and identical scoring across repeated runs (`random_state=42`, `n_jobs=1`).
  - Exact predictor schema validation (`9 / 12 / 15 / 10` columns) and missing-column rejection.
  - Strict exclusion of raw counts, identifiers, and `FORBIDDEN_FULL_PERIOD_COLUMNS`.
  - Future-perturbation invariance on training fingerprints and earlier-date scores.
  - Chronological split validation and cross-cutoff rank stability.
  - Preserved predictor NaN handling with `missingness_indicators` vs `NOT_SCORABLE` gating for unobserved sources, while keeping genuine observed `0.0` days `SCORABLE`.
  - Explicit rejection of `+/-inf` values.
  - Strict district/state grain separation across train and score paths.
  - Output schema verification (`ML_OUTPUT_COLUMNS`) and `raw_iforest_direction == "UNDIRECTED_MULTIVARIATE"` contract.
  - `.joblib` serialization/reload parity and SHA-256 tamper detection.
  - Synthetic multivariate anomaly separation (`mean anomaly score > normal mean`).
  - Explicit `DataPreparationError` block on December 2025 inputs.
  - Integrity and SHA-256 match for saved real artifacts under `experiments/phase6/anomaly_models/`.

---

## 6. Known Limitations & Phase 6.5 Boundaries

1. **No Ground-Truth Labels:** Synthetic evaluation (`inject_synthetic_multivariate_anomalies`) tests sensitivity only to hypothesized 4x joint spikes, -85% drops, and 5x cross-category decouplings; it does not establish real-world precision/recall or imply fraud.
2. **Low-Volume Volatility:** Log-ratio and deviation features magnify proportional fluctuations in smaller districts/UTs.
3. **Shift in Distribution (`Sep–Nov` vs `Nov`):** Observed `0.65%` district validation flag rate is below the `2.0%` training `contamination=0.02` parameter because early-September reporting variance normalized toward late October–November.
4. **Phase 6.5 Scope Remaining:** Phase 6.4 does not define final severity tiers (`LOW`/`MEDIUM`/`HIGH`/`CRITICAL`), consensus rules combining statistical + ML detectors, or December holdout audit scoring; those belong strictly to Phase 6.5.
