# UIDAI Intelligence Platform — Phase 6 Final Research & Engineering Report
## Causal Unsupervised Operational Anomaly Detection (`Phases 6.1 – 6.7`)

**System Status:** Complete, Audited, Frozen Reference Pipeline (`production_active = false`, `ground_truth_labels_available = false`)  
**Scope:** End-to-end anomaly detection lifecycle spanning feasibility formulation (`6.1`), causal feature engineering (`6.2`), statistical detectors (`6.3`), multivariate Isolation Forest training (`6.4`), chronological calibration and severity scoring (`6.5`), locked December 2025 out-of-sample evaluation (`6.6`), and post-evaluation robustness review (`6.7`).

---

## 1. System Architecture & Non-Fraud Operational Framing

Because the verified UIDAI dataset (`4,938,837` raw CSV rows -> `4,347,294` cleaned rows across March–December 2025; `759` sufficiently observed Tier-1 districts and `36` states inside the dense `Sep–Dec` regime) contains **zero verified fraud or operational-incident ground-truth labels**, Phase 6 formulates anomaly detection strictly as **causal unsupervised and statistical operational monitoring** emitting an explicit caveat on every record: `OPERATIONAL_ANOMALY_INDICATOR_NOT_FRAUD_OR_DEMAND`.

```text
[Phase 3 Feature Store (Sep–Dec, Selective PyArrow Read, Tier-1 759 Districts + 36 States)]
       │
       ▼  (Phase 6.2: Strictly <= t-1 causal windows, NaN != 0.0 preserved, full-period cols banned)
[Causal Feature Matrices: 99 District / 81 State Derived Predictors]
       │
       ├──► [Phase 6.3 Statistical Suite]
       │      • Rolling 28d Median + MAD (point spike/drop)
       │      • Weekday-Stratified MAD (8-week same-DOW peer)
       │      • Two-Sided CUSUM on log1p residuals (gap decay=0.5, reset>=4d)
       │      • Two-Window Shift ([t-7,t-1] vs [t-28,t-1])
       │
       ├──► [Phase 6.4 Multivariate ML Models]
       │      • District IF (dual_update_core, 9 scale-invariant predictors, c=0.02, SHA-256 locked)
       │      • State IF (state_dual_update, 10 predictors across 36 states, c=0.02, SHA-256 locked)
       │
       ▼  (Phase 6.5: Frozen Sep 1–Nov 9 empirical CDF knots -> 3 non-redundant pillars)
[Pillar Fusion (Point 0.40, Shift 0.30, Multivariate 0.30) + Deterministic Severity (NOT_SCORABLE / NORMAL / WATCH / HIGH / CRITICAL)]
       │
       ▼
[Geographic & Source-Conditioned Rollups (Multi-district State Events without Unverified Adjacency)]
```

---

## 2. Summary of Evidentiary Categories (`What Is Known vs Hypothesized`)

| Evidence Category | Established Facts & Exact References |
|---|---|
| **Engineering Guarantees (Verified by Automated Tests)** | • Missing/unobserved days (`NaN`) are **never** coerced to `0.0` (`DataPreparationError`).<br>• Unscorable records (`SOURCE_UNOBSERVED`, `INSUFFICIENT_HISTORICAL_OBSERVATIONS`, `ZERO_HISTORICAL_MAD`) always emit `severity_tier = NOT_SCORABLE` and never enter `NORMAL`.<br>• Rolling statistics strictly exclude date `t` (`<= t - 1`) and any future dates.<br>• District (`759`) and state (`36`) grains never mix in training, calibration, or scoring.<br>• Single-detector extremes cannot reach `CRITICAL` (`pillars >= 2` + `hist >= 14d` enforced).<br>• Isolation Forest directions remain `UNDIRECTED_MULTIVARIATE`; SHA-256 verification blocks tampered `.joblib`/YAML artifacts. |
| **Synthetic Benchmark Results (`Sep–Nov` Perturbations Only)** | • **District IF (`dual_update_core` vs `dual_update_calendar` vs `tri_source_full`):** `9` predictors achieved `ROC-AUC = 0.9761`, `PR-AUC = 0.6051` (halving sparse missingness dilution seen in `dual_update_calendar` `0.2907` and `tri_source_full` `0.2413`).<br>• **Mixed Multi-Shape Suite (`79` spikes + 7d shifts + decouplings, `n=7,482`):** `combined_score (0.40/0.30/0.30)` led overall **`ROC-AUC = 0.8353`** (`weekday=0.8210`, `rolling=0.8145`, `iforest=0.7551`, `cusum=0.6721`), while `rolling_mad` led sharp single-day spike `PR-AUC` (`0.5149`).<br>• **Synthetic Negative Controls:** Validated `0.00% (0/750)` Sunday `HIGH+CRITICAL` rate on `total_demo` and `0 / 200` outage drop false alerts. *(Never measures real-world precision/recall.)* |
| **Observed Calibration & Validation Results (`Nov 10–29`)** | • Cross-cutoff stability (`2025-11-02` vs `2025-11-09`): `Spearman rho = 0.99966` (`bio`), `0.99950` (`demo`).<br>• Conservative `HIGH + CRITICAL` rates under locked thresholds (`watch=0.93, high=0.96, crit=0.98`): district `total_bio = 0.23% (19/8,313)`, `total_demo = 0.20% (23/11,301)`, `total_enroll = 0.00%`; state `0.00%` (IF `val_max = 0.5721 < 0.5916` due to calmer late-Nov state dispersion).<br>• Concurrent multi-district event: `Manipur 2025-11-10 total_demo` (`3/11 = 27.27%`). |
| **Locked Holdout Results (`Dec 1–31`)** | • District `total_bio HIGH+CRIT = 0.33% (61/18,297)`, `total_demo = 0.18% (37/21,013)`, `total_enroll = 0.00% (0/7,913)` with `13,830` missing-enrolment rows (`20` missing days) strictly `NOT_SCORABLE` and `0` false alerts.<br>• State `total_bio HIGH+CRIT` jumped from `0.00%` to **`2.00% (18/900)`**, and State IF jumped from `0.00%` to **`9.12% (82/899)`** under the identical frozen `0.5916` cutoff. |
| **Post-Hoc December Diagnostic Findings (`POST-HOC` — Phase 6.7)** | • **`Dec 18` Slump:** Broad `724–729` district coverage experienced sharp count drops (`bio sum 57k`, `demo sum 35k`), triggering `101` district IF and `32/36` state IF flags.<br>• **`Dec 21–24` Biometric Outage & `Dec 23` Spike (`56` alerts):** `total_demo` (`742–756` districts) and `total_enroll` (`726–737` districts) remained normal, while `total_bio` went dark on `Dec 21`/`24` (`0` districts) and logged `1–7` event trickles across `32`/`188` districts (`sum = 39`/`289`) on `Dec 22–23` before restoring (`505,035`) on `Dec 25`.<br>• All `56` Dec 23 alerts were multi-pillar corroborated (`54 LOW`, `2 MIXED_CONFLICT`), `0` low-volume, `100%` state-agreed (`Maharashtra 66.7%`, `Bihar 37.5%`, `Tamil Nadu 34.5%`), yet `16/56` were `total_demo` spillover from shared dual-update IF triggered by the `total_bio` drop. |
| **Unverified Hypotheses** | • Why `1–7` biometric records Trickled into `32`/`188` districts on `Dec 22–23` instead of clean `0`-district outage.<br>• Whether `Dec 18` operational slump reflects real holiday/administrative closures vs upstream batch truncation.<br>• True empirical precision and false-positive cost in live UIDAI operations. |

---

## 3. Why Production Deployment Is Blocked & Required Future Prerequisites

Phase 6 **must NOT be activated in production** (`production_active = false`) for four evidence-based reasons:

1. **Zero Real-World Validation Labels:** Real-world precision, recall, F1, alert-fatigue cost, and time-to-incident confirmation remain unknown. Operational deployment requires logging **human analyst triage outcomes** (`CONFIRMED_OUTAGE`, `KNOWN_CAMPAIGN_SURGE`, `BENIGN_CALENDAR_ARTIFACT`, `FALSE_ALARM`) across a prospective multi-month shadow run.
2. **External Pipeline Telemetry Missing:** Current aggregate CSVs cannot distinguish a true service-center shutdown (`0` demand) from partial API ingestion drop (`1–7` surviving events on `Dec 22–23`). Integration with ingestion completeness / upstream ETL heartbeats is required before automated alerting.
3. **Shared-Feature Isolation Forest Spillover:** A single `dual_update_core` Isolation Forest flagged demographic rows on `Dec 23` solely because biometric inputs collapsed while demographic counts remained normal (`rolling_mad` median `+0.64`). Future iteration should pair target-specific univariate/multivariate attribution before emitting per-target critical tickets.
4. **Two-Window & CUSUM `WATCH` Noise (`13.6%–17.9%` in Dec):** While prevented from escalating to `HIGH`/`CRITICAL`, high solo `WATCH` volume (`1,339 / 1,611` solo `two_window` triggers, `2,478 / 2,954` solo `CUSUM` triggers) would overwhelm human analysts unless `WATCH` remains diagnostic-only behind `HIGH`/`CRITICAL` triage queues or `two_window` is de-emphasized after multi-month shadow review.

---

## 4. Consolidated Deliverables Index

- **Modules (`src/anomaly_detection/`):** `data_prep.py`, `feature_builder.py`, `statistical_detectors.py`, `ml_detectors.py`, `calibration.py`, `scoring.py`, `severity.py`, `geo_aggregator.py`, `december_evaluation.py`, `post_evaluation_audit.py`.
- **Policy & Model Artifacts:** [phase6_5_anomaly_calibration.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase6/phase6_5_anomaly_calibration.yaml), `experiments/phase6/anomaly_models/`, `experiments/phase6/calibration/`, `experiments/phase6/december_evaluation/`, `experiments/phase6/post_evaluation/`.
- **Reports (`reports/`):** `phase6_1_*.md` (4 design reports), `phase6_2_anomaly_feature_engineering.md`, `phase6_3_statistical_anomaly_detection.md`, `phase6_4_ml_anomaly_detection.md`, `phase6_5_anomaly_evaluation_and_calibration.md`, `phase6_6_locked_december_evaluation.md`, `phase6_7_post_evaluation_robustness_review.md`, and this consolidated final report.
- **Verification Status:** Full `tests/` run recorded **`152 passed, 1 failed, 0 skipped`** in `497.99 s` (`47 / 47` Phase 6 tests passed; single failure was frozen Phase 5.5.2D `3e-14` ULP OpenMP variance in `test_phase5_5_2d_output_contract_and_engine.py::test_engine_executes_verified_frozen_ml_and_is_deterministic`, left untouched under strict freeze rules), with zero protected artifact mutations.
