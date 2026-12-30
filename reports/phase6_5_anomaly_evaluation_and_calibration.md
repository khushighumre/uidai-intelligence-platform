# UIDAI Intelligence Platform — Phase 6.5
## Anomaly Evaluation, Threshold Calibration & Severity Scoring

**Status:** Complete (`Phase 6.5 ONLY`)  
**Calibration & Evaluation Windows:** `2025-09-01` to `2025-11-09` (calibration fit; settled reference `2025-10-01` to `2025-11-09`); `2025-11-10` to `2025-11-29` (validation).  
**December Holdout Rule:** `december_data_accessed = false` (`2025-12-01` to `2025-12-31` strictly locked and unaccessed).

---

## 1. Executive Summary & Deliverables Created

Phase 6.5 evaluates all four causal statistical detectors alongside the two frozen Phase 6.4 Isolation Forest models (`district` and `state`), calibrates empirical CDF percentiles and physical floor thresholds strictly on `2025-09-01`–`2025-11-09`, implements non-redundant multi-pillar scoring, defines deterministic five-tier severity classification (`NOT_SCORABLE`, `NORMAL`, `WATCH`, `HIGH`, `CRITICAL`), and builds geographic and source-conditioned alert aggregation:

- **Modules Implemented (`src/anomaly_detection/`):**
  - [calibration.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/calibration.py) — Chronological empirical CDF fitting (`105` quantile knots per grain/target/detector), December/pre-September access guards, cross-detector Spearman agreement, and state Isolation Forest zero-alert diagnostics.
  - [scoring.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/scoring.py) — Per-detector empirical percentile normalization, non-redundant 3-pillar aggregation (`point`, `shift`, `multivariate`), directional conflict detection (`HIGH`, `LOW`, `MIXED_CONFLICT`, `UNDIRECTED_MULTIVARIATE`), and unscorable preservation.
  - [severity.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/severity.py) — Deterministic 5-tier severity rules with anti-single-detector `CRITICAL` safeguard, persistence streak tracking, low-volume (`median28 < 100`) and multi-state pincode flags, and mandatory non-fraud caveat (`OPERATIONAL_ANOMALY_INDICATOR_NOT_FRAUD_OR_DEMAND`).
  - [geo_aggregator.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/geo_aggregator.py) — District rollups, state multi-district concurrent alerts (`>= 3` districts AND `>= 25%` scorable share, without inferring unverified spatial adjacency), persistent regional shifts (`>= 3` days), and source-conditioned summaries.
- **Versioned Policy Config:** [phase6_5_anomaly_calibration.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase6/phase6_5_anomaly_calibration.yaml)
- **Saved Calibration & Diagnostic Artifacts (`experiments/phase6/calibration/`):**
  - [phase6_5_calibration_reference.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_calibration_reference.json) (`config_sha256` embedded)
  - [phase6_5_detector_evaluation_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_detector_evaluation_summary.csv)
  - [phase6_5_validation_severity_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_validation_severity_summary.csv)
  - [phase6_5_validation_state_geo_rollup.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_validation_state_geo_rollup.csv)
  - [phase6_5_district_bio_detector_spearman.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_district_bio_detector_spearman.csv)
  - [phase6_5_district_demo_detector_spearman.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_district_demo_detector_spearman.csv)
  - [phase6_5_state_iforest_investigation.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_state_iforest_investigation.json)
- **Automated Test Suite:** [test_phase6_5_calibration_and_severity.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase6_5_calibration_and_severity.py) (`10` unit & artifact-integrity tests)

---

## 2. Evaluation of All Six Detectors (`Sep 1–Nov 9` Calibration vs `Nov 10–29` Validation)

Every source/grain combination was evaluated independently across `41,838` district calibration rows (`759` Tier-1 districts), `11,365` district validation rows, `2,023` state calibration rows (`36` states), and `540` state validation rows (`zero` December rows). Summary from [phase6_5_detector_evaluation_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_detector_evaluation_summary.csv):

| Grain | Target | Detector | Val Scorable (`n / %`) | Primary Unscorable Reasons (Val) | Cal `q98` | Val `q50` / `q98` / `max` | Val `> Cal q98` |
|---|---|---|---:|---|---:|---|---:|
| district | `total_bio` | `rolling_median_mad` | `8,313` (`73.15%`) | `Unobs=3,052` | `4.59` | `0.68 / 3.59 / 19.00` | `1.12%` |
| district | `total_bio` | `weekday_stratified_mad` | `8,277` (`72.83%`) | `Unobs=3,052`, `ZeroMAD=33`, `Insuff=3` | `70.68` | `0.91 / 8.46 / 60.03` | `0.00%` |
| district | `total_bio` | `cusum_persistent_shift` | `8,313` (`73.15%`) | `Unobs=3,052` | `20.35` | `1.15 / 9.37 / 25.48` | `0.05%` |
| district | `total_bio` | `two_window_median_shift` | `7,554` (`66.47%`) | `Unobs=3,052`, `Insuff=759` | `1.65` | `0.27 / 1.31 / 4.05` | `0.82%` |
| district | `total_demo` | `rolling_median_mad` | `11,301` (`99.44%`) | `Unobs=64` | `3.56` | `0.64 / 2.93 / 11.40` | `0.99%` |
| district | `total_demo` | `weekday_stratified_mad` | `11,277` (`99.23%`) | `Unobs=64`, `ZeroMAD=23`, `Insuff=1` | `34.40` | `0.79 / 7.98 / 115.13` | `0.11%` |
| district | `total_demo` | `cusum_persistent_shift` | `11,301` (`99.44%`) | `Unobs=64` | `11.91` | `0.99 / 7.79 / 32.85` | `0.80%` |
| district | `total_demo` | `two_window_median_shift` | `9,027` (`79.43%`) | `Insuff=2,274`, `Unobs=64` | `1.35` | `0.30 / 1.47 / 5.30` | `2.75%` |
| district | `total_enroll` | `rolling_median_mad` | `8,138` (`71.61%`) | `Unobs=3,161`, `ZeroMAD=59`, `Insuff=7` | `4.44` | `0.67 / 4.87 / 18.35` | `2.86%` |
| district | `total_enroll` | `weekday_stratified_mad` | `8,014` (`70.51%`) | `Unobs=3,161`, `ZeroMAD=171`, `Insuff=19` | `20.91` | `1.02 / 9.20 / 84.99` | `0.25%` |
| district | `total_enroll` | `cusum_persistent_shift` | `8,138` (`71.61%`) | `Unobs=3,161`, `ZeroScale=59`, `Insuff=7` | `32.55` | `0.82 / 7.23 / 14.71` | `0.00%` |
| district | `total_enroll` | `two_window_median_shift` | `7,391` (`65.03%`) | `Unobs=3,161`, `Insuff=766`, `ZeroMAD=47` | `1.35` | `0.25 / 1.00 / 1.69` | `0.47%` |
| district | `dual_update` | `isolation_forest` | `8,250` (`72.59%`) | `Unobs=3,115` | `0.5601` | `0.3691 / 0.5248 / 0.7068` | `0.65%` |
| state | `total_bio` | `rolling_median_mad` | `396` (`73.33%`) | `Unobs=144` | `4.63` | `0.65 / 3.97 / 8.66` | `0.51%` |
| state | `total_demo` | `rolling_median_mad` | `540` (`100.00%`) | `None` | `3.49` | `0.63 / 3.04 / 5.90` | `0.93%` |
| state | `total_enroll` | `rolling_median_mad` | `395` (`73.15%`) | `Unobs=145` | `4.54` | `0.67 / 4.41 / 8.09` | `2.03%` |
| state | `dual_update` | `isolation_forest` | `396` (`73.33%`) | `Unobs=144` | `0.5916` | `0.3917 / 0.5271 / 0.5721` | `0.00%` |

*(Full 26-row table covering all state `weekday`, `cusum`, and `two_window` detectors is persisted in `phase6_5_detector_evaluation_summary.csv`.)*

---

## 3. State Isolation Forest Zero-Alert Investigation

Root-cause investigation persisted in [phase6_5_state_iforest_investigation.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_state_iforest_investigation.json) confirms the state model (`state__state_dual_update__iforest_c0p02_s42_v1`) behaved correctly and **must NOT have its threshold lowered blindly**:

1. **Training vs Validation Dispersion Compression:** Across `956` scorable training rows (`Sep 1–Nov 9`), the `contamination=0.02` offset (`-0.5916`, equivalent to `anomaly_score >= 0.5916`) flagged `20 / 956` rows (`2.09%`), concentrated heavily in early September transition volatility (`12` in `2025-09`, `2` in `2025-10`, `6` in `2025-11`), with `9 / 20` carrying early-September missing `dow` indicator flags (`139` training NaNs vs `0` validation NaNs in `bio_log1p_dev_dow` / `demo_log1p_dev_dow`).
2. **Geniuinely Calmer State-Level Validation Tails:** Every major predictor's `98th`-percentile absolute dispersion contracted sharply in `Nov 10–29`:
   - `bio_log1p_dev_28d`: `train abs_q98 = 2.2015` vs `val = 1.2677`
   - `demo_log1p_dev_28d`: `train abs_q98 = 2.0523` vs `val = 1.5072`
   - `bio_short_vs_long_log1p_trend`: `train abs_q98 = 2.6001` vs `val = 0.5192`
   - `bio_per_active_pincode_log1p_dev_28d`: `train abs_q98 = 1.5505` vs `val = 1.0322`
3. **Boundary Verification:** Top validation state anomaly scores (`Maharashtra 2025-11-10 = 0.5721`, `Mizoram 2025-11-25 = 0.5655`, `Manipur 2025-11-25 = 0.5579`) all remained comfortably inside the `decision_function > 0` inlier boundary (`min decision_function = +0.0195`), with only `2` rows (`Maharashtra` and `Mizoram`) crossing `train q95 = 0.5595` (`WATCH` tier).

---

## 4. Detector Agreement, Empirical Normalization & Multi-Pillar Fusion

### 4.1 Pairwise Detector Spearman Correlation (`Nov 10–29` District Validation)

From [phase6_5_district_bio_detector_spearman.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_district_bio_detector_spearman.csv) and [phase6_5_district_demo_detector_spearman.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_district_demo_detector_spearman.csv):

- **Point detectors (`rolling_median_mad` vs `weekday_stratified_mad`):** moderately correlated (`rho = 0.486` on `total_bio`, `0.408` on `total_demo`).
- **Low correlation across distinct families:** `isolation_forest` vs statistical detectors ranges from `rho = 0.171` to `0.387`, and `two_window_median_shift` vs `weekday_stratified_mad` is `rho = 0.074`–`0.102`, confirming genuine statistical complementarity across point, shift, and multivariate dimensions.

### 4.2 Mathematical Formulation of Score Normalization & Fusion

1. **Empirical CDF Normalization (`[0.0, 1.0]`):** For each `(grain, target, detector)`, non-negative score magnitudes $|s_t|$ (or `anomaly_score` for `IsolationForest`) are mapped via piecewise-linear interpolation `np.interp` against the frozen `2025-09-01`–`2025-11-09` empirical CDF (`105` quantile knots spanning `0.00` to `1.00`, fine-spaced `0.9925, 0.995, 0.9975, 0.999` in the upper tail). Unscorable detectors remain strictly `NaN`.
2. **Grouping Correlated Detectors Into Non-Redundant Pillars (Zero Double-Counting):**
   - `P_point = 0.70 * pct_rolling_mad + 0.30 * pct_weekday_mad` (renormalized when only one is scorable)
   - `P_shift = 0.65 * pct_cusum + 0.35 * pct_two_window` (renormalized when only one is scorable)
   - `P_multi = pct_iforest` (`total_bio` and `total_demo` when dual-update IF is scorable)
3. **Combined Score (`combined_anomaly_score`):** Weighted average across **currently scorable** pillars only (`w_point = 0.40`, `w_shift = 0.30`, `w_multi = 0.30`, divided by sum of scorable weights; strictly `NaN` when `0` pillars are scorable). All 6 raw detector scores and individual percentiles remain stored alongside the combined score.

### 4.3 Fusion Comparison Against Individual Detectors

Evaluated on two controlled `Nov 10–29` synthetic anomaly benchmarks (`zero` real labels exist):

1. **Mixed Operational Suite (`n = 7,482` common scorable rows, `79` injected anomalies spanning `+5x` point spikes, `+2.2x` 7-day sustained shifts, and `+3.5x/-75%` cross-category decouplings):**
   - **`combined_score` (`0.40/0.30/0.30`):** **`ROC-AUC = 0.8353` (highest overall)**, `PR-AUC = 0.0527`
   - `weekday_mad`: `ROC-AUC = 0.8210`, `PR-AUC = 0.0497`
   - `rolling_mad`: `ROC-AUC = 0.8145`, **`PR-AUC = 0.1135`** *(strongest on sharp unshifted spikes)*
   - `iforest`: `ROC-AUC = 0.7551`, `PR-AUC = 0.0262`
   - `cusum`: `ROC-AUC = 0.6721`, `PR-AUC = 0.0163`
   - `two_window`: `ROC-AUC = 0.4986`, `PR-AUC = 0.0101`
2. **Sharp Point + Cross-Decoupling Subset (`n = 8,216`, `118` injected `+5x` spikes / cross-decouplings):**
   - `iforest` (`ROC-AUC = 0.9564`, `PR-AUC = 0.4387`), `combined_score` (`ROC-AUC = 0.9445`, `PR-AUC = 0.3173`), `rolling_mad` (`ROC-AUC = 0.9300`, `PR-AUC = 0.5149`), `weekday_mad` (`0.8954 / 0.2137`), `cusum` (`0.7540 / 0.0297`). Injected anomaly tier distribution under the calibrated policy: `CRITICAL = 31`, `HIGH = 7`, `WATCH = 59`, `NORMAL = 21` (residual unflagged cases are modest perturbations absorbed by local noise).

**Conclusion:** Multi-pillar fusion improves overall ranking (`ROC-AUC = 0.8353`) across heterogeneous point + shift + multivariate anomalies, whereas sharp single-day spikes benefit from preserving `rolling_mad` and `iforest` individual percentiles inside the severity gate (`triggered_high_count >= 2`).

---

## 5. Threshold Selection, Severity Classification & Validation Alert Budget

### 5.1 Calibrated Hybrid Thresholds & Severity Rules

Each detector watch/high/critical flag requires **both** the training-period empirical quantile (`0.95 / 0.98 / 0.99`) **and** a physical robustness floor (`rolling_mad >= 3.0 / 4.0 / 5.5`; `weekday_mad >= 5.0 / 10.0 / 20.0`; `cusum >= 4.5 / 7.0 / 12.0`; `two_window >= 1.25 / 1.65 / 2.25`; plus frozen `contamination=0.02` offset for `iforest`).

Deterministic `classify_operational_severity` (`pillar_trigger_percentile = 0.95`):
- **`NOT_SCORABLE`:** `source_observed == False`, `combined_scorability_status != "SCORABLE"`, or non-finite combined score.
- **`CRITICAL`:** `corroborating_pillar_count >= 2` AND `trailing_28d_obs_count >= 14` AND (`combined_anomaly_score >= 0.98` OR both `triggered_critical_count >= 2` and `triggered_high_count >= 2`). Single-detector extremes can **never** escalate directly to `CRITICAL`.
- **`HIGH`:** (`corroborating_pillar_count >= 2` AND `combined_anomaly_score >= 0.96` AND `triggered_high_count >= 1`) OR (`combined_anomaly_score >= 0.985` AND `triggered_high_count >= 2`) OR (`corroborating_pillar_count >= 2` AND `triggered_high_count >= 2`).
- **`WATCH`:** `combined_anomaly_score >= 0.93` OR `triggered_watch_count >= 1` OR `directional_conflict_flag == True`.
- **`NORMAL`:** Scorable observations below all `WATCH` gates.

### 5.2 Validation Alert Counts & Rates (`Nov 10–29`, 2025)

From [phase6_5_validation_severity_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_validation_severity_summary.csv):

| Grain | Target | Scorable / Total (`%`) | `NOT_SCORABLE` | `NORMAL` | `WATCH` | `HIGH` | `CRITICAL` | `HIGH + CRIT` (`%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| district | `total_bio` | `8,313 / 11,365` (`73.15%`) | `3,052` | `7,779` | `515` (`6.20%`) | `11` | `8` | **`19 (0.23%)`** |
| district | `total_demo` | `11,301 / 11,365` (`99.44%`) | `64` | `10,521` | `757` (`6.70%`) | `14` | `9` | **`23 (0.20%)`** |
| district | `total_enroll` | `8,171 / 11,365` (`71.90%`) | `3,194` | `7,449` | `722` (`8.84%`) | `0` | `0` | **`0 (0.00%)`** |
| state | `total_bio` | `396 / 540` (`73.33%`) | `144` | `377` | `19` (`4.80%`) | `0` | `0` | **`0 (0.00%)`** |
| state | `total_demo` | `540 / 540` (`100.00%`) | `0` | `507` | `33` (`6.11%`) | `0` | `0` | **`0 (0.00%)`** |
| state | `total_enroll` | `395 / 540` (`73.15%`) | `145` | `348` | `47` (`11.90%`) | `0` | `0` | **`0 (0.00%)`** |

- **Budget Sensitivity Check (District `bio + demo`):** Selected `watch=0.93, high=0.96, crit=0.98` gives `WATCH=6.49%`, `HIGH+CRIT=0.21%`; lowering to `0.89 / 0.925 / 0.955` yields `HIGH+CRIT=0.25%` (`CRIT=0.16%`); `0.86 / 0.905 / 0.94` yields `HIGH+CRIT=0.30%`. Per the calibration principle, thresholds remain conservative rather than forcing alerts to hit a `1%–2%` quota when late-November validation tails are calm.
- **Cross-Cutoff Stability (`2025-11-02` vs `2025-11-09` CDF references scored on `Nov 10–29`):** `total_bio Spearman rho = 0.99966` (`n = 8,313`), `total_demo Spearman rho = 0.99950` (`n = 11,301`).
- **Negative Controls (`Nov 10–29` District):**
  - *Genuine Sunday low-volume control (`total_demo`):* `n = 750`, **`HIGH + CRIT = 0.00% (0 / 750)`**, `WATCH = 7.33%` (Mon–Sat: `0.22%` `HIGH + CRIT`, `6.65%` `WATCH`).
  - *Simulated API outage masking (`200` `biometric_observed=False` rows on `total_bio`):* **`NOT_SCORABLE = 200 / 200 (100%)`**, **zero (`0`) false drop alerts**.

---

## 6. Geographic & Source-Conditioned Aggregation Results (`Nov 10–29`)

- **Top Flagged Districts (`HIGH + CRITICAL`):** `Manipur | Imphal West` (`total_demo`: `5 CRITICAL, 6 WATCH`, `max = 0.9989`), `Maharashtra | Yavatmal` (`2 HIGH, 1 CRITICAL`), `Maharashtra | Washim` (`1 HIGH, 2 CRITICAL`), `Manipur | Ukhrul` (`2 HIGH, 1 CRITICAL`), `Uttarakhand | Rudraprayag` (`total_bio`: `3 CRITICAL`, flagged `low_volume_district=True`), `Dadra And Nagar Haveli And Daman And Diu | Diu` (`total_bio`: `3 CRITICAL`, `low_volume_district=True`), `Arunachal Pradesh | Namsai` (`total_bio`: `2 HIGH, 1 CRITICAL`, `low_volume_district=True`).
- **Multi-District State Event & Persistent Regional Shifts:** `1` state-day met the concurrent multi-district criterion (`Manipur` on `2025-11-10`, `total_demo`: `3 / 11` scorable districts = `27.27%` concurrent `HIGH+CRITICAL`, `state_direct_severity_tier = WATCH`); `25` `(date, state, target)` rows exhibited `>= 3`-day `persistent_regional_shift_flag` across [phase6_5_validation_state_geo_rollup.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_validation_state_geo_rollup.csv).

---

## 7. Locked December Held-Out Protocol (`Phase 6.6` Readiness)

All thresholds, empirical CDF knots, pillar weights, and Phase 6.4 Isolation Forest `.joblib` SHA-256 checksums are now **locked** in [phase6_5_anomaly_calibration.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase6/phase6_5_anomaly_calibration.yaml) and [phase6_5_calibration_reference.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_calibration_reference.json). Future Phase 6.6 evaluation on `2025-12-01`–`2025-12-31` must:
1. Never refit CDFs, medians, scalers, or Isolation Forests on December rows.
2. Enforce `enrolment_observed == False -> NOT_SCORABLE` on all `20/31` missing December enrolment days (no zero-coercion, no cross-to-enrolment scoring).
3. Verify Phase 6.4 model SHA-256 digests (`d9718a90...` district, `ae038538...` state) and `phase6_5_anomaly_calibration.yaml` checksum prior to scoring.

---

## 8. Runtime, Memory, Testing & Integrity Summary

- **Clean Core Pipeline Benchmark (feature load + causal engineering + 4 statistical detectors + 2 Isolation Forests + calibration + bio/demo scoring):** **`56.76 s`** runtime, **`318.58 MB`** peak traced memory (`tracemalloc`). *(Full audit script running validation rollups + outage masks + synthetic re-engineering concurrently peaked at `699.93 MB` in `132.56 s`.)*
- **Automated Test Execution:** `python -m pytest tests/test_phase6_5_calibration_and_severity.py tests/test_phase6_4_isolation_forest.py tests/test_phase6_3_statistical_detectors.py tests/test_phase6_2_anomaly_features.py -v` -> **`38 passed, 0 failed, 0 skipped`** in **`312.46 s`** (`10` Phase 6.5 tests + `14` Phase 6.4 + `7` Phase 6.3 + `7` Phase 6.2).
- **Preservation Verification:** Zero December rows accessed (`december_data_accessed: false`), zero modifications to frozen Phase 1–5.5 artifacts/configs or Phase 6.4 `.joblib` artifacts, and clean `git diff --name-only`.

---

## 9. Unresolved Limitations

1. **Zero Real-World Ground-Truth Labels:** All precision/PR-AUC figures reflect controlled synthetic perturbations only and do not establish empirical fraud/incident precision.
2. **Low-Volume Relative Volatility:** Small districts/UTs (`Rudraprayag`, `Diu`, `Namsai`) show elevated relative deviation tails; operational triage must inspect the emitted `low_volume_flag` boolean before dispatching investigations.
3. **Distribution Shift Between Sep–Oct Training and Nov Validation:** Because September operational dispersion exceeded late-November variance, `HIGH+CRITICAL` alert rates under calibrated `q98` (`0.20%–0.23%`) fall conservatively below the initial `1%–2%` upper budget rather than artificially lowering boundaries to manufacture alerts.
4. **Population-Denominator Absence:** Counts measure Aadhaar transaction events only, never per-capita rates or true citizen demand.
