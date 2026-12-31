# Phase 8.1 — Artifact & Data Inventory

**Project:** UIDAI Intelligence Platform  
**Audit Date:** 2026-12-31  
**Mode:** Memory-bounded metadata inspection (`pyarrow.parquet.ParquetFile`, CSV header scans, JSON key inspection; zero full-table loads into RAM)

---

## 1. Executive Summary

Every downstream dashboard artifact in `uidai-intelligence-platform/` was verified directly on disk across `data/processed/`, `experiments/phase5/`, `experiments/phase6/`, `configs/`, and `reports/`.

- **Available & Verified:**
  - `3` cleaned transaction Parquets (`4,347,294` combined rows), `12` aggregated category Parquets, `5` unified feature-store Parquets (`district_daily_features.parquet`, `state_daily_features.parquet`, `national_daily_features.parquet`, `district_summary_features.parquet`, `district_calendar_features.parquet`), and `3` quarantine Parquets (`89` rows).
  - `8` Phase 4 EDA/statistical summary CSVs.
  - `7` Phase 5 forecasting metadata/eligibility CSVs and **4 prediction Parquets** (`baseline_validation_predictions.parquet`, `baseline_test_predictions.parquet`, `ml_validation_predictions.parquet`, `ml_heldout_december_predictions.parquet`) plus **`20`** frozen Phase 5 ML `.joblib` cutoff artifacts and baseline/ML manifests.
  - **`2`** Phase 6 Isolation Forest `.joblib` artifacts (`district` and `state`), `7` Phase 6.5 calibration/validation files, `8` Phase 6.6 December evaluation files, and `6` Phase 6.7 post-evaluation diagnostic files.
  - `3` canonical geography lookup/documentation files (`36` canonical states, `807` districts mapped via `245` district aliases & `52` state aliases).
  - `70+` analytical Markdown reports, CSV summaries, JSON manifests, and PNG figures under `reports/`.
- **Identified Repository Gaps (Honest Accounting):**
  1. **No Local GeoJSON / Shapefile / Centroid Coordinates:** Neither `configs/geography/` nor `data/` contains India state/district polygon boundaries or centroid lat/lon coordinates (`0` `.geojson`/`.topojson`/`.shp` files). Leaflet choropleth rendering in Phase 8.3 will require adding verified canonical boundary assets mapped strictly to the `36` state / `807` district names or falling back cleanly to interactive tabular/bar rankings.
  2. **No Persisted Row-Level Daily District Anomaly Parquet:** Phase 6.5/6.6 persisted aggregated state-day geographic rollups (`phase6_5_validation_state_geo_rollup.csv`, `phase6_6_geographic_rollup.csv`), district summary rollups (`phase6_6_district_geographic_rollup.csv`), and Dec 23 breakdowns (`phase6_7_december_23_alert_breakdown.csv`), but did not materialize a ~70k-row district-day anomaly table on disk. `/api/v1/anomalies/series` for single-district views must either serve state rollups directly or evaluate a single requested district lazily via PyArrow row-group projection + frozen Phase 6 scorers with LRU caching.
  3. **Forecasting Panel (`388,448 × 36`) Not Materialized on Disk:** `data/processed/forecasting/` stores the `7` manifest/feasibility/eligibility/split CSVs; the 4 precomputed prediction Parquets under `experiments/phase5/` satisfy forecasting series, comparison, and evaluation queries without reconstructing the full panel.

---

## 2. Processed & Feature-Store Parquet Datasets

| Artifact Path | Format | Size (KB) | Rows | Cols | Key Schema Highlights | Primary Dashboard Usage |
|---|---|---:|---:|---:|---|---|
| `data/processed/feature_store/national_daily_features.parquet` | Parquet | 67.15 | 115 | 64 | `date`, `total_bio`, `total_demo`, `total_enroll`, `total_operations`, `*_observed`, `observed_states`, `observed_districts`, `observed_source_count`, lag/rolling cols | **Overview:** national headline KPIs, daily volume trend, source coverage |
| `data/processed/feature_store/state_daily_features.parquet` | Parquet | 736.57 | 3,831 | 64 | `date`, `state`, `total_bio`, `total_demo`, `total_enroll`, `total_operations`, `*_observed`, `observed_districts`, shares/ratios | **Geography & Anomaly:** state comparison, daily state trends, state on-demand anomaly scoring |
| `data/processed/feature_store/district_daily_features.parquet` | Parquet | 7,365.24 | 81,446 | 69 | `date`, `state`, `district`, `total_bio`, `total_demo`, `total_enroll`, `total_operations`, `*_observed`, `active_pincodes*`, shares | **Geography & Anomaly:** column-projected single-district series (`date`, `total_*`, `*_observed`) |
| `data/processed/feature_store/district_summary_features.parquet` | Parquet | 128.61 | 807 | 36 | `state`, `district`, `first/last_observed_date`, `active_reporting_days`, `*_sum`, `*_daily_mean/median`, `reporting_coverage_pct` | **Overview & Geography:** fast `807`-district lookup table, volume ranking & coverage filter |
| `data/processed/feature_store/district_calendar_features.parquet` | Parquet | 7,765.52 | 246,942 | 70 | Dense `807 × 306` calendar grid (`any_source_observed`, `*_observed`, `total_*`) | **Evaluation / Coverage:** missing-day gap audits (use selective projection only) |
| `data/processed/aggregated/*_{district,state,national}_daily.parquet` | Parquet | 7–606 each | 89–71,283 | 6–11 | Per-category daily sums (`age_0_5`, `bio_age_5_17`, `demo_age_17_`, etc.) | **Phase 3 / Age Breakdown:** optional demographic/biometric age-band views |
| `data/processed/aggregated/*_pincode_daily.parquet` | Parquet | 4,484–9,354 | 936k–1.62M | 10–11 | Pincode-day granular records | **Excluded from eager API loads** (too large for interactive dashboard RAM; audit reference only) |
| `data/processed/*_clean.parquet` & `quarantine/*.parquet` | Parquet | 5.8–11.1 MB (`clean`) | 983k–1.77M (`clean`); `89` (`quarantine`) | 10–12 | Row-level cleaned & rejected ingestion records (`quarantine_reason`) | **Excluded from eager loads**; quarantine counts/summaries only |

---

## 3. Exploratory & Statistical Analysis Artifacts (`data/processed/analysis/`)

| Artifact Path | Rows | Cols | Key Columns | Dashboard Usage |
|---|---:|---:|---|---|
| `reporting_coverage_statistics.csv` | 10 | 14 | `year_month`, `calendar_days`, `union_reporting_dates`, `*_reporting_dates`, `total_*`, `cadence_regime` | **Overview & Data Quality:** Mar–Dec reporting regime timeline chart (`Mar–Jul sparse`, `Aug outage`, `Sep–Dec dense`) |
| `state_descriptive_statistics.csv` | 36 | 37 | `state`, `observed_reporting_days`, `total_*`, `mean_daily_*`, `rank_total_*`, shares | **Geography:** 36-state directory & summary cards |
| `district_descriptive_statistics.csv` | 807 | 56 | `state`, `district`, `reporting_coverage_pct`, `total_*_sum`, age-band shares | **Geography:** district metrics enrichment |
| `category_distribution_statistics.csv` | 16 | 20 | `grain`, `metric`, `mean`, `median`, `iqr`, `mad`, `skewness`, `p99` | **Overview / Evaluation:** distribution skew & dispersion summary |
| `national_descriptive_statistics.csv` | 12 | 17 | `grain`, `metric`, descriptive percentiles | **Overview:** national baseline statistics |
| `hypothesis_test_results.csv` | 16 | 19 | `test_id`, `family_name`, `audit_status`, `test_method`, `raw_p_value`, `fdr_adjusted_p_value_global`, `significant_fdr_0_05` | **Evaluation:** verified statistical hypothesis testing ledger |
| `correlation_results.csv` | 48 | 16 | `variable_x`, `variable_y`, `correlation`, `ci_95_low/high`, `fdr_adjusted_p_value` | **Evaluation / EDA:** cross-category correlation findings |
| `outlier_results.csv` | 540 | 14 | `state`, `district`, `category`, `metric`, `observed_value`, `threshold`, `outlier_detection_flags` | **EDA Archive:** Phase 4 cross-sectional outlier flags (distinct from Phase 6 causal alerts) |

---

## 4. Forecasting Artifacts (`data/processed/forecasting/` & `experiments/phase5/`)

### 4.1 Feasibility, Eligibility & Split Metadata
- `data/processed/forecasting/forecast_eligibility_summary.csv` (`844 rows`, `8 cols`: `geography_level`, `geography_id`, `sep_dec_union_days`, `cohort_eligible`, `cohort_tier`, `cohort_exclusion_reason`) — populates `/api/v1/forecast/metadata` & geography filters (`759` districts, `36` states, `1` national, `48` excluded).
- `data/processed/forecasting/forecast_dataset_manifest.csv` (`12 rows`, `12 cols`) and `forecast_split_summary.csv` (`48 rows`, `20 cols` incl. `purged_validation_dec_overlap_rows` = `9,552` across `h=7`) — powers split integrity cards & evaluation explanations.
- `data/processed/forecasting/target_feasibility_summary.csv` (`33 rows`), `geographic_feasibility_summary.csv` (`844 rows`), `temporal_coverage_summary.csv` (`40 rows`), `feature_availability_audit.csv` (`102 rows`) — metadata & audit provenance.

### 4.2 Prediction Series & Benchmark Outputs
- `experiments/phase5/baselines/baseline_validation_predictions.parquet` (`142,370 rows`, `558.37 KB`, `13 cols`) & `baseline_test_predictions.parquet` (`349,465 rows`, `1.34 MB`, `14 cols`) — filtered by `(geography_level, geography_id, target_name, forecast_horizon, baseline_name)` via PyArrow predicate/column projection.
- `experiments/phase5/ml/ml_validation_predictions.parquet` (`341,256 rows`, `3.41 MB`, `14 cols`) & `experiments/phase5/ml/heldout_december/ml_heldout_december_predictions.parquet` (`69,801 rows`, `1.12 MB`, `15 cols`) — matched actual vs ML vs frozen baseline predictions for `/api/v1/forecast/series`.
- `experiments/phase5/baselines/baseline_validation_selection.csv` (`12 rows`), `baseline_validation_selection_manifest.json`, `baseline_experiment_manifest.json`, `baseline_validation_metrics.csv` (`60 rows`), `baseline_test_metrics.csv` (`60 rows`), `baseline_test_common_cohort_metrics.csv` (`60 rows`).
- `experiments/phase5/ml/ml_validation_selection_manifest.json` (`12.41 KB`, frozen winners for `8` combinations), `reports/phase5_4_2_batch2_model_comparison.csv` (`96` rows), `reports/phase5_4_2_batch3_ml_vs_baseline_comparison.csv` (`8` matched rows), `reports/phase5_4_2_batch3_heldout_test_results.csv`, `reports/phase5_4_2_batch3_geography_error_analysis.csv` (`942.62 KB`, per-geography error metrics), `reports/phase5_4_2_batch3_test_manifest.json`.
- `experiments/phase5/baselines/plots/*.png` (`5` static plots).

### 4.3 Frozen Models & Decision Policy (Metadata Verified Only — Never Retrained)
- `experiments/phase5/ml/artifacts/` (`20` `.joblib` models + `20` `.metadata.json` sidecars covering `11-09`, `11-16`, `11-23` cutoffs). Dashboard reads `.metadata.json` + manifests only (unless live decision simulation is added later via `src/decision_layer` read-only inference).
- `configs/phase5_4_ml.yaml` (`5.89 KB`) and `configs/phase5_5_decision_policy.yaml` (`16.77 KB`, `production_active = false`, `8`-combo routing policy + SHA-256 locks).
- `reports/phase5_5_1_routing_matrix.csv` (`5.56 KB`) — routing table source for `/api/v1/forecast/metadata` & `/api/v1/forecast/summary`.

---

## 5. Anomaly Detection Artifacts (`configs/phase6/` & `experiments/phase6/`)

### 5.1 Isolation Forest Models & Policy
- `configs/phase6/phase6_5_anomaly_calibration.yaml` (`2.59 KB`, `calibration_locked: true`, `config_sha256` tracked).
- `experiments/phase6/anomaly_models/district__dual_update_core__iforest_c0p02_s42_v1.joblib` (`215.06 KB`) + `.metadata.json`.
- `experiments/phase6/anomaly_models/state__state_dual_update__iforest_c0p02_s42_v1.joblib` (`291.71 KB`) + `.metadata.json`.
- `experiments/phase6/anomaly_models/anomaly_model_experiment_manifest.json` (`3.48 KB`) and `isolation_forest_candidate_comparison.csv` (`9 rows`, `30 cols` — synthetic sensitivity & model selection table).

### 5.2 Calibration, Validation, December Evaluation & Post-Evaluation Outputs
- **Phase 6.5 (`experiments/phase6/calibration/`):**
  - `phase6_5_calibration_reference.json` (`147.99 KB`: `105`-knot CDFs, `windows`, `statistical_cdfs`, `iforest_cdfs`).
  - `phase6_5_detector_evaluation_summary.csv` (`26 rows`, `22 cols`), `phase6_5_validation_severity_summary.csv` (`6 rows`), `phase6_5_validation_state_geo_rollup.csv` (`1,620 rows`, `19 cols`), `phase6_5_district_bio_detector_spearman.csv` (`5 rows`), `phase6_5_district_demo_detector_spearman.csv` (`5 rows`), `phase6_5_state_iforest_investigation.json`.
- **Phase 6.6 (`experiments/phase6/december_evaluation/`):**
  - `phase6_6_integrity_manifest.json` (`2.86 KB`: `production_active: false`, `no_refit_verified`, `artifact_checksums`).
  - `phase6_6_severity_summary.csv` (`12 rows`), `phase6_6_detector_summary.csv` (`100 rows`), `phase6_6_source_coverage.csv` (`16 rows`), `phase6_6_december_daily_pattern.csv` (`29 rows`).
  - `phase6_6_geographic_rollup.csv` (`3,132 rows`: `observation_date`, `state`, `target_name`, district counts/shares, `multi_district_state_event`, `state_direct_severity_tier`, `state_direct_combined_score`, `state_iforest_binary_flag`, `persistent_regional_shift_flag`).
  - `phase6_6_district_geographic_rollup.csv` (`2,277 rows`: `759 districts × 3 targets` summary metrics, `max_combined_score`, `high_or_critical_count`, `low_volume_district`).
  - `phase6_6_special_investigations.json` (`16.37 KB`).
- **Phase 6.7 (`experiments/phase6/post_evaluation/`):**
  - `phase6_7_integrity_audit.json` (`4.04 KB`, `16` verified SHA-256 hashes).
  - `phase6_7_december_23_alert_breakdown.csv` (`56 rows`, `34 cols`, `POST_HOC` alert investigation table).
  - `phase6_7_reporting_breadth_analysis.csv` (`44 rows`, `35 cols`), `phase6_7_reporting_breadth_state_gaps.csv` (`36 rows`), `phase6_7_detector_reliability_summary.csv` (`6 rows`), `phase6_7_source_quality_robustness.csv` (`7 rows`).

---

## 6. Geographic Lookups & Analytical Reports

- **Geographic Aliases (`configs/geography/`):**
  - `state_aliases.csv` (`52` raw-to-canonical rules → `36` States/UTs)
  - `district_aliases.csv` (`245` rules → `807` canonical state–districts)
  - `geography_mapping_metadata.md`
- **Analytical Reports (`reports/`):**
  - Phase 1–3 audits (`15` files), Phase 4 EDA & audit reports (`12` `.md` + `11` `.png` figures), Phase 5 reports (`30+` files incl. consolidated [PHASE_5_CONSOLIDATED_FORECASTING_RESEARCH_REPORT.md](../reports/PHASE_5_CONSOLIDATED_FORECASTING_RESEARCH_REPORT.md)), Phase 5.5 (`4` files), Phase 6 (`11` files incl. [phase6_final_anomaly_detection_research_report.md](../reports/phase6_final_anomaly_detection_research_report.md)).
