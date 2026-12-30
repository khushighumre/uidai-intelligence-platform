# Phase 6.1 — Anomaly Detection Problem Definition & Feasibility Assessment

- **Phase:** `6.1` (Audit & Research Design Only — No Models Trained, No Detection Code Implemented)
- **Date:** `2026-12-30`
- **Repository:** `uidai-intelligence-platform/` (`UIDAI/` read-only; Phase 1–5.5 frozen artifacts untouched; December 2025 held-out test values unaccessed)
- **Host Environment Observed:** Windows (`12` logical CPUs, `7.68 GB` total RAM, `0.53 GB` live available RAM during audit); installed scientific stack: `numpy 2.6.0`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.8.0`, `xgboost 3.2.0`, `joblib 1.5.3` (`statsmodels`, `ruptures`, and `pyod` are **not installed**).

---

## 1. Executive Summary

Operational anomaly detection on the UIDAI Intelligence Platform is **feasible in Phase 6** strictly as an **unsupervised and robust statistical monitoring problem** over the dense **September–December 2025** reporting window (`101` national union days across `36` states and `759` sufficiently observed Tier-1 districts), provided detectors rigorously separate **genuine operational volume/proportion shifts** from **reporting-pipeline gaps and calendar cadence artifacts**.

Supervised anomaly classification is **scientifically invalid and rejected** because the repository contains **zero ground-truth anomaly or fraud labels** (`89` Phase 2 quarantine records reflect malformed geography/pincode fields, and `540` Phase 4 `IQR_1.5x`/`MAD_modified_z_gt_3.5` flags are purely univariate statistical heuristics). Furthermore, operational counts reflect recorded Aadhaar transactions—never unique residents, population-normalized demand, or evidence of fraud.

---

## 2. Correct Problem Formulation & Rejection of Supervised Classification

### 2.1 Label Audit

An exhaustive audit of `data/`, `reports/`, `configs/`, and `experiments/` confirms:

1. **Zero Ground-Truth Anomaly / Fraud / Incident Labels:** Neither raw CSV exports (`4,938,837` raw rows) nor cleaned Parquet outputs (`4,347,294` cleaned rows) include verified operational incident logs, audit investigation outcomes, or fraud ground truth.
2. **Phase 2 Quarantine (`89` rows):** Captures deterministic data-hygiene rejections (`56` cross-state district mismatches, `23` placeholder `100000` geographies, `7` unmapped non-state labels, `2` pincode conflicts, `1` `"?"` district). These are ingestion schema errors already filtered prior to the feature store.
3. **Phase 4 Outlier Ledger (`540` flags across `796` comparable districts):** Derived mechanically from cross-sectional `IQR_1.5x` and `MAD_modified_z_gt_3.5` rules. Treating these heuristic outputs as supervised labels would create circular threshold memorization without external validity.

### 2.2 Selected Multi-Pillar Formulation

| Formulation | Verdict | Justification |
|---|---|---|
| **Supervised Anomaly Classification** | **Rejected** | No ground-truth positive/negative operational anomaly labels exist. Any supervised classifier would only mimic arbitrary heuristic rules and fail out-of-distribution. |
| **Robust Univariate & Calendar Statistical Detection** | **Primary Pillar** | Rolling causal median/MAD (`|MZ| > 3.5`), weekday-stratified peer residuals (`day_of_week`), and forecast-residual monitoring handle severe right-skew (`district skewness = 3.12` bio, `4.39` demo), missingness (`NaN`), and interpretable alerting within `< 20 MB` RAM. |
| **Forecast-Residual Time-Series Anomaly Detection** | **Primary Phase-5-Coupled Pillar** | Consumes realized prediction residuals `(y_true - y_pred)` from Phase 5.3–5.5 verified baselines/ML routes on `ELIGIBLE` units, normalizing error magnitude by rolling causal error MAD (`no retraining of Phase 5 models`). |
| **Multivariate Unsupervised ML (`IsolationForest`)** | **Complementary Cross-Category Pillar** | Detects joint unusual patterns across biometric, demographic, enrolment, age-share, and pincode-density dimensions strictly on `all_sources_observed == True` days (`45,796` district-days), without parametric Gaussian assumptions. |
| **Semi-Supervised Clean-Baseline Modelling** | **Conditional** | Usable only by defining empirically "normal" calibration intervals (`Sep 1 – Nov 9`, excluding extreme known event days above `p99`), since true clean labels cannot be guaranteed. |

---

## 3. Causal Leakage Controls & Validation Strategy

### 3.1 Non-Negotiable Data & Temporal Guardrails

1. **Regime Isolation (`Sep–Dec 2025` Only):** March–July 2025 (`14/153` union dates) represents sparse monthly snapshot exports, and August 2025 has `0` reporting dates across all sources. Rolling anomaly baselines must operate exclusively inside the dense September–December 2025 regime (`<= 122` calendar days), discarding March–August snapshot spikes from daily variance/MAD calibration.
2. **Causal Rolling Estimation:** At target/evaluation date `t`, rolling medians, MADs, quantiles, scalers, and `IsolationForest` decision boundaries must be fitted strictly on historical observations `<= t - 1` (or `<= cutoff` in frozen-calibration mode), never peering into `> t` observations.
3. **Exclusion of Leaky Precomputed Features:**
   - [district_summary_features.parquet](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/feature_store/district_summary_features.parquet) (`807` rows) contains full-period (`Mar–Dec`) statistics (`bio_daily_mean`, `reporting_coverage_pct`, `district_reporting_days`) and is **strictly prohibited** as an input predictor for causal daily anomaly scoring.
   - Contemporaneous `total_operations` and unconditioned `bio_to_enroll_ratio`/`demo_to_enroll_ratio` suffer mechanical step-drops whenever `biometric_observed`, `demographic_observed`, or `enrolment_observed` is `False`; cross-category detectors must condition strictly on `all_sources_observed == True`.
4. **Missingness (`NaN`) vs. Zero (`0.0`) Discipline:** Unobserved `(date, state, district)` slots (`36.6%` biometric, `29.5%` demographic, `42.8%` enrolment across Sep–Dec district calendar slots) represent missing API feeds (`pd.NA`) and must **never** be zero-filled prior to anomaly scoring—otherwise every reporting gap triggers a catastrophic `-100%` drop false positive.
5. **Contamination Resilience:** Calibration windows can still contain isolated real spikes (e.g., `401` historical `total_demo >= 10,000` district-days observed in Phase 4). Using median/MAD (breakdown point `50%`) and bounded `IsolationForest` tree subsampling (`max_samples=256`) prevents calibration extreme days from masking subsequent smaller anomalies.

### 3.2 Chronological Split & Unlabelled Evaluation Framework

Following Phase 5.2 isolation boundaries (without inspecting held-out December 2025 target realizations during Phase 6.1–6.2 threshold tuning):

- **Baseline Calibration Window:** `2025-09-01` through `2025-11-09` (initial `Sep` warmup + stable `Oct–Nov` operating history).
- **Pre-December Validation & Sensitivity Window:** `2025-11-10` through `2025-11-29` (`Nov 30` preserved as unobserved boundary date).
- **Held-Out Final Audit Window (Locked Until Validation Complete):** `2025-12-01` through `2025-12-31` (enrolment missing `20/31` Dec days must remain explicitly masked/excluded for enrolment anomaly evaluation).

Because ground-truth labels do not exist, evaluation in Phase 6.2+ must combine three explicit validation tiers—**never presenting synthetic detection metrics as real-world operational precision**:

1. **Tier 1 — Controlled Synthetic Anomaly Injection (Quantitative Sensitivity Audit):**
   - Inject parameterized perturbations into clean pre-December validation trajectories (`Nov 10 – Nov 29`):
     - *Point volume spikes:* `+3x`, `+5x`, `+10x` multiplicative spikes respecting `NaN` gaps.
     - *Sustained step/trend shifts:* `+2.5x` or `-60%` shifts sustained over `5–7` observed days.
     - *Cross-category decoupling:* `+4x` surge in `total_demo` while `total_bio` and `total_enroll` remain baseline on `all_sources_observed == True` days.
     - *Geographic cluster burst:* Synchronized `+3x` elevation across `>= 30%` of districts inside a single state.
   - Measure **Synthetic Recall**, **PR-AUC / ROC-AUC against injected masks**, **Time-to-Detection (lag days)**, and **False Positive Rate on Negative Controls**.
2. **Tier 2 — Pipeline-Outage & Calendar Negative Controls (False-Alarm Prevention Audit):**
   - Inject partial-source outages (e.g., setting `enrolment_observed=False` on real baseline days so coalesced `total_operations` drops while biometric/demographic remain normal) and genuine Sunday dips (`Sep–Nov` Sundays where median ops are `~356k` vs `~677k–705k` Tue/Thu).
   - Verify **near-zero false operational-drop alerts** on reporting outages and expected Sunday cycles.
3. **Tier 3 — Cross-Cutoff Stability & Alert Budget Audit:**
   - Verify alert rates remain operationally tractable (`1%–5%` flagged district-days under default severity thresholds), quantify Jaccard overlap and Spearman rank correlation (`rho`) of anomaly scores across adjacent calibration cutoffs (`2025-11-09` vs `2025-11-16` vs `2025-11-23`), and generate structured human-triage dossiers for extreme unlabelled events.

---

## 4. Feature Engineering Feasibility Summary

All candidate anomaly features are derivable purely from existing [district_daily_features.parquet](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/feature_store/district_daily_features.parquet), [state_daily_features.parquet](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/feature_store/state_daily_features.parquet), [national_daily_features.parquet](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/feature_store/national_daily_features.parquet), and frozen Phase 5 forecasts without modifying Phase 3 schemas:

- **Causal Temporal Context (`<= t - 1`):** `log1p(y_t)` vs rolling causal `[t-14, t-1]` and `[t-28, t-1]` medians & MADs (requiring `>= 10–14` finite observations), plus Phase 3 precomputed strictly-shifted `lag_1`, `lag_7`, `lag_14`, `rolling_mean_7`, `rolling_mean_14` (safe for **realized day `t` evaluation** whenever row `t` is observed).
- **Weekday-Stratified Peer Deviations:** `y_t` (for `observed` days) minus trailing median of same `day_of_week` in `[t-42, t-1]`, neutralizing weekend operational drops.
- **Geographic Peer Context:** District share of parent-state daily activity (`y_{d,t} / state_y_{s,t}`, computed on `>= t` contemporaneous reporting states where state sum uses only observed districts `<= t`) compared against trailing `[t-28, t-1]` district-share median/MAD—detecting localized district surges independent of state-wide reporting shocks.
- **Cross-Category & Composition Signals (`all_sources_observed == True`):** `log((total_bio + 1) / (total_demo + 1))`, `log((total_bio + 1) / (total_enroll + 1))`, age-share shifts (`bio_child_share`, `demo_adult_share`, `child_enrollment_share`), and intensity per active pincode (`bio_per_active_pincode`, `demo_per_active_pincode`).
- **Forecast-Residual Features:** Standardized residual `(y_t - y_hat_t) / max(rolling_mad_error_t, floor)` using `DecisionExecutionResult` / historical backtest predictions (zero Phase 5 model retraining).

---

## 5. Resource & Scalability Feasibility (`8 GB` RAM Laptop Constraint)

With `7.68 GB` system RAM (`0.53 GB` observed live available RAM during the session):

- **Primary Working Set Size:** Reading selectively from `district_daily_features.parquet` (`7.54 MB` compressed; `81,446 x 69`, filtering to Sep–Dec ~`69k` observed rows across `759` eligible districts) with `~15–20` projected columns requires `< 35 MB` in memory (`float32`/`int32`). State grain (`3,831` rows, `0.75 MB`) requires `< 3 MB`.
- **Avoiding Heavy Memory Traps:** `district_calendar_features.parquet` (`246,942` rows) inflates memory ~`3x` with empty gap rows; Phase 6 should filter and project only needed columns from `district_daily_features.parquet` and reindex only causal trailing windows per geography/date or vectorized rolling calendar maps. Pincode-level Parquets (`~4.03M` aggregated rows across 3 categories) exceed comfortable `0.53 GB` live RAM headroom unless processed via explicit out-of-core chunking by state/month for secondary drill-down only.
- **Model Scaling Verdict:** Pooled global/state models plus vectorized Pandas/NumPy/SciPy per-district rolling median/MAD complete in seconds (`< 100 MB` peak RAM). Fitting `759` separate ML `IsolationForest` instances is rejected (`~759` models over ~`70` points each severely underpowers splits and wastes memory); instead, scale features relative to each district's causal history (`robust z-scores` / `log ratios`) and fit one pooled `IsolationForest` (e.g., `100` trees, `max_samples=256`).

---

## 6. Unresolved Questions for Review Before Phase 6.2

1. **Operational Alert Target Budget:** Should default severity calibration target an exploratory operational review budget of `~1%`–`2%` `HIGH/CRITICAL` alerts per active cohort week (`759` Tier-1 districts), or a stricter `top-K` daily triage cap?
2. **Enrolment December Masking:** Given enrolment missed `20/31` December days in the Phase 3–5 dataset, should Phase 6 evaluation strictly disable December cross-category & enrolment anomaly scoring when `enrolment_observed == False`, limiting December evaluation to `total_bio`, `total_demo`, and the `11` observed enrolment dates?
3. **Pincode Drill-Down Scope:** Should pincode-level anomaly attribution remain strictly an **on-demand drill-down** inside flagged district-days (`Phase 6.4+` optional utility) rather than an autonomous daily scoring table across `19,000+` pincodes?
