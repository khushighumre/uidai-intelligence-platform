# Phase 6.1 — Modular Anomaly Detection Architecture & Phase 6 Roadmap

- **Phase:** `6.1` (Architecture Design Only — No Code Implemented)
- **Date:** `2026-12-30`
- **Design Principle:** Strict decoupling from frozen `src/forecasting/` and `src/decision_layer/`; read-only consumption of Phase 3 feature store and Phase 5 manifests/outputs.

---

## 1. Proposed Package Layout (`src/anomaly_detection/`)

All Phase 6 code will live in a dedicated, standalone package separate from [src/forecasting/](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/dataset_builder.py) and [src/decision_layer/](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/__init__.py):

```text
src/anomaly_detection/
├── __init__.py
├── data_prep.py             # Selective Sep-Dec Parquet projection, cohort filtering, NaN!=0 checks
├── feature_builder.py       # Causal [t-W, t-1] deviations, weekday norms, state shares, source-gated ratios
├── statistical_detectors.py # Rolling Median/MAD, Weekday-stratified MAD, Forecast Residual Z, CUSUM shift
├── ml_detectors.py          # Constrained IsolationForest pipeline (strictly pre-cutoff calibration fit)
├── calibration.py           # Chronological empirical quantile/rank calibration & negative-control tuning
├── scoring.py               # Multi-pillar score fusion (univariate + calendar + multivariate + residual)
├── severity.py              # Alert severity tiers (LOW/MODERATE/HIGH/CRITICAL) + caveat & lineage tagging
├── geo_aggregator.py        # District -> State -> National alert rollups & regional concentration stats
└── evaluation.py            # Synthetic anomaly injection, gap negative-control audit, reporting exports
```

---

## 2. Module Responsibilities & Contracts

1. **`data_prep.py` (Anomaly Data Preparation & Safeguards):**
   - Selectively reads only required columns from `district_daily_features.parquet`, `state_daily_features.parquet`, and `national_daily_features.parquet` (avoiding loading full `district_calendar_features.parquet` `246,942` rows into memory).
   - Filters strictly to the `Sep–Dec 2025` operational window (never treating `Mar–Jul` snapshot batches or `Aug` 0-day outage as continuous daily history).
   - Joins Phase 5.1 governance cohorts from [forecast_eligibility_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/forecasting/forecast_eligibility_summary.csv) (`759` `sufficiently_observed` districts vs `48` excluded districts, `36` states, `ALL_INDIA`).
   - Attaches explicit source availability masks (`biometric_observed`, `demographic_observed`, `enrolment_observed`, `all_sources_observed`) and preserves `NaN` vs genuine `0.0`.
2. **`feature_builder.py` (Strictly Causal Feature Construction):**
   - Never accesses `t + k` (`k > 0`) observations when computing features for date `t`, and strictly bans `district_summary_features.parquet` full-period averages from scoring inputs.
   - Generates vectorized per-unit causal features:
     - `log1p` deviations from trailing `[t-28, t-1]` and `[t-14, t-1]` medians (`>= 10` observed history gate).
     - Day-of-week stratified residuals (`y_t` minus trailing median of same `day_of_week` in `[t-56, t-1]`, falling back cleanly to overall trailing median if `< 3` same-weekday observations).
     - District-to-state contemporaneous share deviations (`district_y_t / state_y_t` vs trailing `[t-28, t-1]` median share).
     - Cross-category log-ratios & intensity ratios (`log((total_bio+1)/(total_demo+1))`, `bio_per_active_pincode`, `demo_per_active_pincode`) guarded by exact `observed` source masks.
3. **`statistical_detectors.py` (Interpretable Statistical Scoring):**
   - *Univariate Rolling MAD Detector:* Computes signed `MZ_{raw}` and `MZ_{log1p}` on `total_bio`, `total_demo`, `total_enroll` (observed-only), and `district_state_share`.
   - *Calendar-Residual Detector:* Scores weekday-demeaned `log1p` counts with trailing residual MAD.
   - *Forecast-Residual Detector:* Reuses Phase 5 prediction artifacts (`ml_validation_predictions.parquet` / `baseline_validation_predictions.parquet` or `DecisionExecutionResult` records) to compute median-centered forecast error `|e_t - median(e_{<=t-1})| / MAD(e_{<=t-1})`.
   - *CUSUM Regime-Shift Detector:* Pure NumPy/SciPy one-sided/two-sided `CUSUM` over `log1p` median deviations with gap attenuation across `> 2`-day outages.
4. **`ml_detectors.py` (Multivariate IsolationForest Pipeline):**
   - Uses `sklearn.ensemble.IsolationForest(n_estimators=100, max_samples=256, random_state=42, n_jobs=1)` (`float32` input matrix) fitted **strictly** on pre-cutoff calibration slices (`2025-09-01`..`2025-11-09`) where `all_sources_observed == True` (`multi-source multivariate mode`) or `biometric_observed & demographic_observed` (`dual-update mode`).
   - Deterministic `n_jobs=1` avoids multi-threaded ULP jitter and controls memory spikes on `8 GB` systems.
5. **`calibration.py` & `scoring.py` (Score Normalization & Corroboration):**
   - Maps raw detector statistics (`|MZ|`, `|CUSUM|`, `IsolationForest` inverted `score_samples`, `|Residual_MZ|`) onto calibration-fold empirical percentiles (`[0.0, 1.0]`) without touching validation/test rows during quantile estimation.
   - Emits decomposed pillar scores alongside a combined **Corroborated Anomaly Score** distinguishing:
     - *Volume Spike / Drop*
     - *Calendar / Weekday Deviation*
     - *Sustained Shift*
     - *Cross-Category Multivariate Decoupling*
     - *Forecast-Residual Surprise*
6. **`severity.py` (Operational Severity Tiers & Guardrails):**
   - Classifies alerts deterministically (`NORMAL`, `LOW_WATCH`, `MODERATE`, `HIGH`, `CRITICAL`) based on calibrated multi-pillar thresholds and corroboration count (`e.g., CRITICAL requires >= 2 independent pillars or extreme |MZ| > 6.0 with verified source coverage >= 14/30d`).
   - Attaches mandatory metadata flags matching Phase 5.5 discipline: `pipeline_outage_risk`, `partial_source_abstained`, `multistate_pincode_flag`, `low_volume_denominator_warning` (`trailing_28d_sum < 500`), and `"operational_indicator_not_fraud_or_demand"`.
7. **`geo_aggregator.py` (Multi-Grain Aggregation):**
   - Summarizes daily district alerts up to `(date, state)` and `(date, national)` (`flagged_district_count`, `flagged_volume_share_pct`, regional burst flags when `>= 3` districts and `>= 25%` of a state's Tier-1 cohort spike concurrently), enabling rapid triage across India's `36` states.
8. **`evaluation.py` (Validation & Synthetic Injection Harness):**
   - Implements chronological cutoff verification, synthetic spike/shift/decoupling/cluster injection (`Sep–Nov` validation), reporting-outage negative controls, and cross-cutoff rank-stability checks.

---

## 3. Integration With Phase 5 Forecasting & Decision Intelligence Layers

```mermaid
flowchart LR
    FS["Phase 3 Feature Store<br>(Sep-Dec, Read-Only)"] --> PREP["Phase 6 data_prep & feature_builder"]
    P5F["Phase 5.3-5.5 Verified Forecasts<br>(GENERATED_ML / GENERATED_BASELINE)"] --> RES["Phase 6 Forecast-Residual Detector"]
    PREP --> STAT["Phase 6 Statistical & CUSUM Detectors"]
    PREP --> ISO["Phase 6 Pooled IsolationForest"]
    RES --> FUSE["Phase 6 Calibration, Scoring & Severity"]
    STAT --> FUSE
    ISO --> FUSE
    FUSE --> GEO["Phase 6 State/National Aggregator"]
    GEO --> TRIAGE["Operational Monitoring & Triage Ledger<br>(Advisory Flags Only; No Phase 5 Override)"]
```

1. **Non-Invasive Read-Only Coupling:** Phase 6 reads `DecisionExecutionResult` / Phase 5 prediction logs as *inputs* to the Forecast-Residual Detector without modifying [src/forecasting/](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/dataset_builder.py), [src/decision_layer/](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/engine.py), or [configs/phase5_5_decision_policy.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_5_decision_policy.yaml).
2. **Closing Phase 5.5.1 Section 7 Monitoring Gaps:** Phase 6 directly operationalizes the monitoring requirements scoped in [phase5_5_1_decision_layer_design.md](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_5_1_decision_layer_design.md) Section 7 (`reporting_completeness`, `feature_distribution_drift`, `prediction_distribution_shift`, and `rolling_prediction_bias` / residual surprise).
3. **Human-in-the-Loop Feedback Separation:** Anomaly flags **never** auto-disable or swap frozen Phase 5 ML models; instead, severe forecast-residual or distribution-drift alerts surface advisory triage tickets alongside Phase 5.5 outputs while keeping `is_production_active=False`.

---

## 4. Scalability Engineering for `8 GB` RAM Laptop

1. **Selective Column Projection:** Load only ~`18–22` columns (`< 35 MB`) from `district_daily_features.parquet`, avoiding `69`/`70`-column wide scans and avoiding `district_calendar_features.parquet` except for precomputed compact missing-date masks.
2. **Per-Geography Sorted Indexing:** Partition or group district arrays by `(state, district)` using contiguous NumPy `float32` views rather than creating large multi-level Pandas reindexed Cartesian frames.
3. **Explicit Memory Cleanup:** Release intermediate arrays cleanly between detector pillars (`del`, `gc.collect()`), keeping total Phase 6 pipeline RSS well below `~200 MB` alongside OS overhead.

---

## 5. Phased Implementation Roadmap (Phase 6.2 Onward — Requires Authorization)

- **Phase 6.2 — Causal Data Prep, Feature Engineering & Statistical/CUSUM Detectors:** Implement `data_prep.py`, `feature_builder.py`, and `statistical_detectors.py` with leakage/outage-separation unit tests.
- **Phase 6.3 — Multivariate `IsolationForest`, Forecast-Residual & Calibration Layer:** Implement `ml_detectors.py`, `calibration.py`, `scoring.py`, and `severity.py`; benchmark on `Sep 1 – Nov 9` fit and `Nov 10 – Nov 29` validation using synthetic anomaly injection + outage negative controls.
- **Phase 6.4 — Geographic Rollup, Multi-Grain Triage & Optional Pincode Drill-Down:** Implement `geo_aggregator.py`, pre-December anomaly inspection report, and optional memory-bounded pincode drill-down (`top-K` flagged district-days only).
- **Phase 6.5 — Held-Out December Validation & Final Phase 6 Consolidated Report:** Execute single frozen held-out check on December `total_bio`/`total_demo` (keeping missing Dec enrolment masked), publish Phase 6 validation report, and run full repository regression tests.
