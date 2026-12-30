# UIDAI Intelligence Platform — Phase 6.6
## Locked December 2025 Anomaly Evaluation

**Status:** Complete (`Phase 6.6 ONLY` — Non-Refit Out-of-Sample Evaluation)  
**Holdout Window:** `2025-12-01` through `2025-12-31` (`31` calendar days; causal `[t-W, t-1]` references computed strictly from prior `Sep–Nov` and prior `< t` December dates)  
**Comparison Reference:** Pre-December Validation Window (`2025-11-10` through `2025-11-29`)  
**Strict Governance:** Frozen Phase 6.4 `.joblib` Isolation Forest artifacts, frozen Phase 6.5 YAML policy (`v1.0.0`), and frozen Phase 6.5 empirical CDFs evaluated **without any refitting, rescaling, retraining, or threshold tuning**. `ground_truth_labels_available = false`.

---

## 1. Mandatory Preflight & Cryptographic Preservation

Prior to loading any December rows, [december_evaluation.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/december_evaluation.py) verified all protected SHA-256 digests and recorded the complete audit trail in [phase6_6_integrity_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/december_evaluation/phase6_6_integrity_manifest.json):

| Protected Artifact | Verified SHA-256 | Role |
|---|---|---|
| [phase6_5_anomaly_calibration.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase6/phase6_5_anomaly_calibration.yaml) | `c42ff55d141df3e93bd4fc305510a0175e52da0ca8e3ce02cac81d767445113b` | Frozen Phase 6.5 policy (`calibration_locked: true`) |
| [phase6_5_calibration_reference.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/calibration/phase6_5_calibration_reference.json) | `8c529616530d0fef37870569346b79706d389ebbc0a4aa9b694f08695ee6e228` | Frozen empirical CDF knots (`config_sha256` matched) |
| [district__dual_update_core__iforest_c0p02_s42_v1.joblib](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/district__dual_update_core__iforest_c0p02_s42_v1.joblib) | `d9718a9093e529a46953c1f70c146c40aff5ac54631f06f6bd8922e99214fe91` | Frozen Phase 6.4 district Isolation Forest |
| [state__state_dual_update__iforest_c0p02_s42_v1.joblib](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/state__state_dual_update__iforest_c0p02_s42_v1.joblib) | `ae0385385ef17f59284099a607ff1a2b05cfb6c394dd7147eb1c06b93cea0f2d` | Frozen Phase 6.4 state Isolation Forest |
| [anomaly_model_experiment_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/anomaly_models/anomaly_model_experiment_manifest.json) | `66a6604cf82210f11f7223cfb6da5501520b16a4a062a25bbf41fa6977ba34ed` | Phase 6.4 model selection manifest |
| [phase5_5_decision_policy.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_5_decision_policy.yaml) | `379e23fac4441dbe23cc96acb587a9bd03555fc5c0a5d41af81f731edaed514d` | Frozen Phase 5.5 policy untouched |
| [ml_validation_selection_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/ml/ml_validation_selection_manifest.json) | `5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b` | Frozen Phase 5 ML manifest untouched |

*(Technical note: Prior to running the December pipeline, an empty open editor save truncated `ml_detectors.py` to `0` bytes; it was restored verbatim from the Phase 6.4 write before Phase 6.6 preflight verification and verified unchanged thereafter across all 149 tests.)*

---

## 2. Source Coverage Shift (`Nov 10–29` vs `Dec 1–31`)

From [phase6_6_source_coverage.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/december_evaluation/phase6_6_source_coverage.csv):

| Grain | Source | Nov Observed Days / 20 | Nov Observed Rows (`%`) | Dec Observed Days / 31 | Dec Observed Rows (`%`) | Operational Structural Shift |
|---|---|---:|---:|---:|---:|---|
| district | `total_bio` | `11 / 20` | `8,313 / 11,365` (`73.15%`) | **`26 / 31`** | `18,297 / 21,967` (`83.29%`) | Improved calendar coverage (`+10.14 pp`), `5` missing days |
| district | `total_demo` | `15 / 20` | `11,301 / 11,365` (`99.44%`) | **`28 / 31`** | `21,013 / 21,967` (`95.66%`) | Consistently high reporting (`3` missing days) |
| district | `total_enroll` | `11 / 20` | `8,204 / 11,365` (`72.19%`) | **`11 / 31`** | `8,137 / 21,967` (`37.04%`) | **`20` missing calendar days** (`-35.15 pp` row coverage) |
| district | `all_sources` | `11 / 20` | `8,124 / 11,365` (`71.48%`) | **`8 / 31`** | `4,589 / 21,967` (`20.89%`) | Simultaneous 3-source coverage falls to `20.89%` |
| state | `total_bio` | `11 / 20` | `396 / 540` (`73.33%`) | `26 / 31` | `900 / 1,044` (`86.21%`) | `5` missing days |
| state | `total_demo` | `15 / 20` | `540 / 540` (`100.00%`) | `28 / 31` | `1,007 / 1,044` (`96.46%`) | `3` missing days |
| state | `total_enroll` | `11 / 20` | `395 / 540` (`73.15%`) | **`11 / 31`** | `393 / 1,044` (`37.64%`) | **`20` missing calendar days** preserved cleanly as `NaN` |

---

## 3. Severity Comparison (`Nov 10–29` vs `Dec 1–31`)

From [phase6_6_severity_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/december_evaluation/phase6_6_severity_summary.csv):

| Period | Grain | Target | Scorable / Total (`%`) | `NOT_SCORABLE` | `NORMAL` | `WATCH` (`% of scorable`) | `HIGH` | `CRITICAL` | `HIGH + CRIT` (`%`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `nov_val` | district | `total_bio` | `8,313 / 11,365` (`73.15%`) | `3,052` | `7,779` | `515` (`6.20%`) | `11` | `8` | `19 (0.23%)` |
| **`dec_holdout`** | district | `total_bio` | `18,297 / 21,967` (`83.29%`) | `3,670` | `15,743` | `2,493` (`13.63%`) | `26` | `35` | **`61 (0.33%)`** |
| `nov_val` | district | `total_demo` | `11,301 / 11,365` (`99.44%`) | `64` | `10,521` | `757` (`6.70%`) | `14` | `9` | `23 (0.20%)` |
| **`dec_holdout`** | district | `total_demo` | `21,013 / 21,967` (`95.66%`) | `954` | `17,219` | `3,757` (`17.88%`) | `21` | `16` | **`37 (0.18%)`** |
| `nov_val` | district | `total_enroll` | `8,171 / 11,365` (`71.90%`) | `3,194` | `7,449` | `722` (`8.84%`) | `0` | `0` | `0 (0.00%)` |
| **`dec_holdout`** | district | `total_enroll` | `7,913 / 21,967` (`36.02%`) | `14,054` | `7,086` | `827` (`10.45%`) | `0` | `0` | **`0 (0.00%)`** |
| `nov_val` | state | `total_bio` | `396 / 540` (`73.33%`) | `144` | `377` | `19` (`4.80%`) | `0` | `0` | `0 (0.00%)` |
| **`dec_holdout`** | state | `total_bio` | `900 / 1,044` (`86.21%`) | `144` | `700` | `182` (`20.22%`) | `4` | `14` | **`18 (2.00%)`** |
| `nov_val` | state | `total_demo` | `540 / 540` (`100.00%`) | `0` | `507` | `33` (`6.11%`) | `0` | `0` | `0 (0.00%)` |
| **`dec_holdout`** | state | `total_demo` | `1,007 / 1,044` (`96.46%`) | `37` | `813` | `191` (`18.97%`) | `3` | `0` | **`3 (0.30%)`** |
| `nov_val` | state | `total_enroll` | `395 / 540` (`73.15%`) | `145` | `348` | `47` (`11.90%`) | `0` | `0` | `0 (0.00%)` |
| **`dec_holdout`** | state | `total_enroll` | `391 / 1,044` (`37.45%`) | `653` | `357` | `34` (`8.70%`) | `0` | `0` | **`0 (0.00%)`** |

---

## 4. Individual Detector, Pillar & Combined Distributions (`Dec 1–31`)

From [phase6_6_detector_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/december_evaluation/phase6_6_detector_summary.csv):

- **District Scorable Breakdown & Magnitude Quantiles (`q50` / `q98` / `max`):**
  - `total_bio`: `rolling_median_mad` (`83.29%` scorable, `0.83 / 3.61 / 15.90`, `224 HIGH / 176 LOW`), `weekday_stratified_mad` (`83.14%`, `0.98 / 8.21 / 99.29`, `1,361 H / 560 L`), `cusum` (`83.29%`, `1.85 / 14.71 / 62.48`, `637 H / 4,834 L`), `two_window` (`72.60%`, `0.39 / 1.99 / 9.98`, `203 H / 112 L`, `2,349 InsuffHist`).
  - `total_demo`: `rolling_median_mad` (`95.66%` scorable, `0.75 / 2.87 / 13.00`, `144 H / 34 L`), `weekday_stratified_mad` (`95.53%`, `0.86 / 5.67 / 53.00`, `961 H / 361 L`), `cusum` (`95.66%`, `2.13 / 15.56 / 29.51`, `314 H / 6,503 L`), `two_window` (`95.61%`, `0.34 / 1.22 / 4.07`, `39 H / 7 L`).
  - `total_enroll`: `rolling_median_mad`, `cusum`, and `two_window` dropped to **`3.11%` (`684 / 21,967`)** scorable because `20` missing December calendar days broke `trailing_28d_obs_count >= 10` (`13,830` `SOURCE_UNOBSERVED` + `7,452` `INSUFFICIENT_HISTORICAL_OBSERVATIONS` + `1` `ZERO_HISTORICAL_MAD`), whereas `weekday_stratified_mad` retained `36.01%` (`7,911 / 21,967`) via 8-week matching-weekday lookback.
  - **Dual-Update Isolation Forest:** District flagged **`428 / 18,129 (2.36%)`** (`q50 = 0.3638`, `q98 = 0.5717`, `max = 0.6905`, `3,838 SOURCE_UNOBSERVED`); State flagged **`82 / 899 (9.12%)`** (`q50 = 0.3976`, `q98 = 0.6385`, `max = 0.6718`, `145 SOURCE_UNOBSERVED`).
- **Pillar & Combined Score Quantiles (`Dec` District `q50 / q95 / q99 / max`):**
  - `total_bio`: `point` (`0.50 / 0.85 / 0.91 / 0.99`), `shift` (`0.56 / 0.88 / 0.95 / 1.00`), `multivariate` (`0.42 / 0.95 / 1.00 / 1.00`), `combined` (`0.48 / 0.82 / 0.89 / 0.97`).
  - `total_demo`: `point` (`0.48 / 0.84 / 0.91 / 0.99`), `shift` (`0.65 / 0.93 / 0.98 / 1.00`), `multivariate` (`0.42 / 0.95 / 1.00 / 1.00`), `combined` (`0.52 / 0.80 / 0.87 / 0.97`).
- **Detector Agreement (`Dec` Spearman Correlation):** On `total_bio` (`n = 15,787`), `rolling_mad` correlates moderately with `iforest` (`0.4678`), `cusum` (`0.4514`), and `weekday_mad` (`0.4154`), while `two_window` stays orthogonal (`-0.0141` vs `rolling_mad`). On `total_demo` (`n = 18,104`), `cusum` correlates with `iforest` (`0.3177`) while `two_window` vs `rolling_mad` is `-0.0011`.

---

## 5. Mandatory Special Investigations

Detailed results logged in [phase6_6_special_investigations.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/december_evaluation/phase6_6_special_investigations.json):

1. **20 Missing December Enrolment Days (`Inv 1`):** All **`13,830`** unobserved district enrolment rows (across `20 / 31` missing December calendar days) retained `raw_observed_value = NaN`, remained `NOT_SCORABLE` with **`0` zero-coercions**, triggered **`0` false enrolment alerts**, and yielded **`0`** non-NaN `cross_bio_to_enroll_log_ratio` / `cross_demo_to_enroll_log_ratio` entries.
2. **State Isolation Forest Shift Under Frozen Threshold (`Inv 2`):** Using the unchanged Phase 6.4 cutoff (`offset = -0.5916`, `anomaly_score >= 0.5916`), state alerts shifted cleanly from **`0 / 396 (0.00%)`** in calm `Nov 10–29` validation to **`82 / 899 (9.12%)`** in December (`dec_q95 = 0.6189`, `dec_max = 0.6718`, `min decision_function = -0.0801`). Strong state-level multivariate elevation clustered on **`2025-12-18`** (`Rajasthan 0.6718`, `Arunachal Pradesh 0.6668`, `Chandigarh 0.6663`, `Bihar 0.6628`, `Chhattisgarh 0.6607`) and **`2025-12-23`**, validating the decision not to distort thresholds in Phase 6.5.
3. **Two-Window Detector Signal vs Noise (`Inv 3`):** In December district scoring, `two_window_median_shift` triggered `1,233` times on `total_bio`, of which **`1,082 (87.75%)`** were solo uncorroborated triggers and only `151` corroborated (`23` in `HIGH+CRITICAL`); on `total_demo`, `257 / 378 (67.99%)` were solo (`121` corroborated, `9` in `HIGH+CRITICAL`). Its noise inflates uncorroborated `WATCH` rates (`total_bio WATCH: 6.20% -> 13.63%`, `total_demo WATCH: 6.70% -> 17.88%`) but is prevented by the anti-single-detector safeguard from causing false `HIGH` or `CRITICAL` escalations.
4. **November vs December `HIGH+CRITICAL` Stability & Dec 22–23 Event (`Inv 4`):** District `total_demo` stayed stable (`0.20% -> 0.18%`), `total_bio` increased modestly (`0.23% -> 0.33%`), while **state `total_bio` jumped from `0.00%` to `2.00% (18 / 900)`**. Daily breakdown in [phase6_6_december_daily_pattern.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/december_evaluation/phase6_6_december_daily_pattern.csv) reveals that **`56 / 98 (57.1%)`** of all December `bio+demo` `HIGH+CRITICAL` alerts concentrated on a single date (**`2025-12-23`**: `24 HIGH, 32 CRITICAL` = `5.93%` across `944` scorable district-target rows, vs `0.00%–0.47%` on normal December days). Crucially, reporting breadth dipped by ~`50%` on `Dec 21–24` (`742–944` scorable district-target rows vs `~1,500`), showing that partial-breadth reporting contraction coincided with sharp biometric spikes on reporting districts.
5. **Low-Volume District Contribution (`Inv 5`):** Impact is target-specific: on `total_demo`, low-volume districts (`median28 < 100`) experienced **`2.2x` higher `HIGH+CRITICAL` rates (`0.31%` [`15 / 4,849`] vs `0.14%` [`22 / 16,164`])**, including `Mizoram | Aizawl`, `Nagaland | Tuensang`, `Nagaland | Zunheboto`, and `Meghalaya | West Garo Hills`. Conversely, on `total_bio`, standard-volume districts led (`0.37%` [`53 / 14,509`] vs `0.21%` [`8 / 3,788`]), led by `Jammu And Kashmir | Anantnag`, `Madhya Pradesh | Indore`, `Maharashtra | Satara`, and `Tamil Nadu | Tiruvallur`.
6. **Geographic Concentration, Persistent Shifts & Source Warnings (`Inv 6`):** All **`3`** December multi-district state concurrent events occurred on **`2025-12-23` (`total_bio`)**: **`Maharashtra` (`8 / 12` = `66.67%`, state `CRITICAL`)**, **`Bihar` (`3 / 8` = `37.50%`, state `CRITICAL`)**, and **`Tamil Nadu` (`10 / 29` = `34.48%`, state `CRITICAL`)**. Across December, `117` `(date, state, target)` rows triggered `persistent_regional_shift_flag` (sustained downward `CUSUM` shifts + `Dec 22–28` clusters), `15` district rows had `directional_conflict_flag` (safely held at `WATCH`), and `10` `HIGH+CRITICAL` alerts carried `multi_state_pincode_flag == True`.

---

## 6. Execution Performance, Testing & Preservation

- **Evaluation Pipeline Performance (`Sep–Dec` prep, causal features, 6 detectors, severity, geo rollups):** **`132.10 s`** runtime, **`507.76 MB`** peak traced memory (`tracemalloc`).
- **Full Repository Test Execution:** Ran `python -m pytest tests/ -v` across Phases 1–6.6:
  - **Result:** **`149 passed, 0 failed, 0 skipped`** in **`607.04 s` (`10m 07s`)** (including `5` new tests in [test_phase6_6_december_evaluation.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase6_6_december_evaluation.py), plus Phases 6.2–6.5 `38` tests and Phases 1–5.5 `106` regression tests).
- **Outputs Saved Under `experiments/phase6/december_evaluation/`:**
  `phase6_6_integrity_manifest.json`, `phase6_6_source_coverage.csv`, `phase6_6_detector_summary.csv`, `phase6_6_severity_summary.csv`, `phase6_6_geographic_rollup.csv`, `phase6_6_district_geographic_rollup.csv`, `phase6_6_december_daily_pattern.csv`, `phase6_6_special_investigations.json`.
- **Non-Production Guarantee:** `production_active = false`, thresholds remain locked and unedited, and flagged patterns represent statistical/multivariate operational deviations—not proof of fraud, anomalies verified by ground truth, or citizen demand.

---

## 7. Known Methodological Caveats

1. **Zero Ground-Truth Labels:** No real-world operational incident labels exist; December flags cannot be scored for real-world precision, recall, F1, or fraud accuracy.
2. **December Enrolment Thinness (`20/31` Unreported Calendar Days):** `CUSUM`, `RollingMAD`, and `TwoWindowShift` drop to `3.11%` scorable district coverage in December due to missing enrolment snapshots failing the `>= 10 / 28d` history requirement; only `WeekdayMAD` (`36.01%`) maintains usable historical lookback across sparse enrolment returns.
3. **Sustained Negative CUSUM Drift & `WATCH` Inflation:** Because Oct–Dec update/enrolment volumes trended gradually downward relative to early-September baselines while solo `two_window` noise increased, `WATCH` rates expanded from `6.2%–8.8%` (Nov) to `10.5%–17.9%` (Dec) without corrupting the tight `0.18%–0.33%` district `HIGH+CRITICAL` triage tier.
4. **Dec 21–24 Reporting Breadth Drop:** Reduced reporting district counts (`~50%` lower denominator on `Dec 21–24`) amplify contemporaneous `district_share_of_state` features and state-level severity synchronization on `Dec 23`.
