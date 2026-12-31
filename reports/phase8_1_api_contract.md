# Phase 8.1 — REST API Contract Specification (`/api/v1`)

**Base URL (Local Dev):** `http://127.0.0.1:8000`  
**OpenAPI Docs:** `/docs` (Swagger UI), `/redoc` (ReDoc), `/openapi.json`  
**Status Legend:** `[IMPLEMENTED 8.1]` = Active in Phase 8.1; `[PLANNED 8.2/8.3]` = Contract locked for Phases 8.2–8.3.

---

## 1. Global Conventions, Pagination & Error Schema

- **Missing-vs-Zero Semantics:** Unobserved operational values, purged `h=7` targets, and masked `NOT_SCORABLE` anomaly days serialize strictly as JSON `null` (never coerced to `0`).
- **Standard Pagination Envelope (`limit` / `offset`):** List/table endpoints accept `limit: int = 50` (`1 <= limit <= 500`) and `offset: int = 0` (`offset >= 0`), returning `pagination: { total, limit, offset, has_more }`.
- **Standard Error Schema (`ApiErrorResponse`):**
  ```json
  {
    "status": "error",
    "error": {
      "code": "ARTIFACT_NOT_FOUND | ARTIFACT_ACCESS_DENIED | VALIDATION_ERROR | RESOURCE_NOT_FOUND | INTERNAL_ERROR",
      "message": "Human-readable safe description",
      "details": {}
    },
    "timestamp_utc": "2026-12-31T01:35:00Z",
    "request_id": "req_..."
  }
  ```
  HTTP status mappings: `400/422` validation failure, `403` policy path violation, `404` unknown geography/artifact, `503` missing critical read-only artifact, `500` unexpected error (no stack trace leaked).

---

## 2. System Endpoints `[IMPLEMENTED 8.1]`

### `GET /health`
- **Purpose:** Liveness probe and read-only approved directory accessibility check.
- **Response (`200 OK`):**
  ```json
  {
    "status": "ok",
    "service": "uidai-intelligence-dashboard-api",
    "version": "0.1.0",
    "environment": "local-dev",
    "production_active": false,
    "read_only_mode": true,
    "timestamp_utc": "2026-12-31T01:35:00Z",
    "approved_directories_accessible": 5,
    "approved_directories_total": 5
  }
  ```

### `GET /api/v1/system/info`
- **Purpose:** Exposes safe platform metadata, governance disclaimers, approved read-only roots (relative paths only — no local OS usernames/env vars), and artifact availability / SHA-256 verification status across core manifests (`ml_validation_selection_manifest`, `phase6_6_integrity_manifest`, `phase6_7_integrity_audit`, `phase5_5_decision_policy`, `phase6_5_anomaly_calibration`, etc.).
- **Response (`200 OK`):** `SystemInfoResponse` containing `platform_name`, `api_version`, `governance` (`production_active`, `ground_truth_anomaly_labels`, `causal_integrity_enforced`), `dataset_scope` (`2025-03-01..2025-12-31`, `36` states, `807` districts, `759` Tier-1 forecasting districts), `artifacts_checked[]` (relative path, category, `exists`, `size_bytes`, `sha256_prefix`), and `capabilities` noting implemented vs planned API groups.

---

## 3. Overview Endpoint `[PLANNED 8.2]`

### `GET /api/v1/overview`
- **Query Params:** `start_date` (`YYYY-MM-DD`, default `2025-03-01`), `end_date` (`YYYY-MM-DD`, default `2025-12-31`).
- **Data Sources:** `national_daily_features.parquet`, `reporting_coverage_statistics.csv`, `phase6_6_severity_summary.csv`, `reports/phase5_4_2_batch3_ml_vs_baseline_comparison.csv`.
- **Response Schema:**
  - `kpis`: `total_reconciled_events` (`110189952`), `total_bio`, `total_demo`, `total_enroll`, `canonical_states` (`36`), `canonical_districts` (`807`), `tier1_forecast_districts` (`759`), `quarantined_rows` (`89`).
  - `coverage_regimes[]`: monthly series from `reporting_coverage_statistics.csv` (`year_month`, `cadence_regime`, `reporting_coverage_pct`, `total_operations`).
  - `national_daily_series[]`: `{ date, total_bio, total_demo, total_enroll, total_operations, observed_source_count }`.
  - `subsystem_highlights`: forecasting Dec `4/8` ML win summary, anomaly Dec `HIGH+CRITICAL` counts, `production_active: false`.

---

## 4. Forecasting Endpoints `[PLANNED 8.3]`

### `GET /api/v1/forecast/metadata`
- **Data Sources:** `forecast_eligibility_summary.csv`, `forecast_split_summary.csv`, `configs/phase5_5_decision_policy.yaml`, `reports/phase5_5_1_routing_matrix.csv`, `ml_validation_selection_manifest.json`, `baseline_validation_selection_manifest.json`.
- **Response:** Supported `targets` (`total_bio`, `total_demo`), `horizons` (`1`, `7`), `geography_levels` (`district`, `state`, `national`), eligible entity IDs per level, routing policy matrix (`ML_CANDIDATE`, `CONDITIONAL_CANDIDATE`, `BASELINE_PREFERRED`, `BASELINE_ONLY`), `16` abstention codes, and `9,552`-row `h=7` purge audit stats.

### `GET /api/v1/forecast/summary`
- **Query Params:** `target_name` (optional), `forecast_horizon` (`1|7`), `geography_level` (`district|state|national`), `split` (`validation|heldout_december`, default `heldout_december`).
- **Data Sources:** `reports/phase5_4_2_batch3_ml_vs_baseline_comparison.csv`, `baseline_test_metrics.csv`, `baseline_validation_metrics.csv`, `reports/phase5_4_2_batch2_model_comparison.csv`.
- **Response:** Matched ML vs frozen baseline metrics (`micro_wape`, `micro_mae`, `micro_rmse`, `mean_bias`, `wape_delta_pp`, `prediction_coverage_pct`, `active_policy_route`).

### `GET /api/v1/forecast/series`
- **Query Params (Required):** `geography_level`, `geography_id`, `target_name`, `forecast_horizon`; **Optional:** `split` (`validation|heldout_december|all`), `include_all_baselines: bool = false`.
- **Data Sources:** `ml_heldout_december_predictions.parquet`, `ml_validation_predictions.parquet`, `baseline_test_predictions.parquet`, `baseline_validation_predictions.parquet` (PyArrow filtered scan).
- **Response:** `entity` metadata (incl. `cohort_tier`), `active_policy_route`, `uncertainty_status` (`UNAVAILABLE_NOT_CALIBRATED`), and chronological points: `{ forecast_origin_date, target_date, actual_value, ml_predicted, baseline_predicted, ml_config_id, baseline_name, target_observed }`.

### `GET /api/v1/forecast/comparison`
- **Query Params:** `target_name`, `forecast_horizon`, `geography_level`, `metric` (`wape|mae|rmse`), `parent_state` (optional), `limit`, `offset`.
- **Data Sources:** `reports/phase5_4_2_batch3_geography_error_analysis.csv` (`district`/`state` error breakdowns) & `reports/phase5_4_2_batch2_model_comparison.csv`.
- **Response:** Paginated per-geography or per-candidate-model comparison rows highlighting `low_volume_flag` sensitivity.

---

## 5. Anomaly Detection Endpoints `[PLANNED 8.3]`

### `GET /api/v1/anomalies/metadata`
- **Data Sources:** `configs/phase6/phase6_5_anomaly_calibration.yaml`, `anomaly_model_experiment_manifest.json`, `phase6_5_calibration_reference.json`, `phase6_6_integrity_manifest.json`.
- **Response:** Six detector specs (`rolling_median_mad`, `weekday_stratified_mad`, `cusum_persistent_shift`, `two_window_median_shift`, `district_iforest`, `state_iforest`), calibration/validation/holdout date windows, pillar weights (`0.40/0.30/0.30`), `5` severity tiers (`NOT_SCORABLE..CRITICAL`), `missing_enrolment_dec_days = 20`, and non-fraud caveat.

### `GET /api/v1/anomalies/summary`
- **Query Params:** `period` (`validation|december_holdout|all`), `geography_level` (`district|state|all`), `target_name` (`total_bio|total_demo|total_enroll|all`).
- **Data Sources:** `phase6_5_validation_severity_summary.csv`, `phase6_6_severity_summary.csv`, `phase6_6_detector_summary.csv`, `phase6_6_source_coverage.csv`, `phase6_6_december_daily_pattern.csv`.
- **Response:** Scorable vs `NOT_SCORABLE` counts, severity tier breakdown, detector comparison stats, and daily Dec alert timeline.

### `GET /api/v1/anomalies/alerts`
- **Query Params:** `source_view` (`state_daily|district_rollup|dec23_posthoc`, default `state_daily`), `state` (optional), `target_name` (optional), `min_severity` (`WATCH|HIGH|CRITICAL`), `multi_district_only: bool`, `start_date`, `end_date`, `limit`, `offset`.
- **Data Sources:** `phase6_6_geographic_rollup.csv`, `phase6_5_validation_state_geo_rollup.csv`, `phase6_6_district_geographic_rollup.csv`, `phase6_7_december_23_alert_breakdown.csv` (explicitly tagged `analysis_status: POST_HOC`).
- **Response:** Paginated alert rows with `interpretation_caveat`, `low_volume_flag`, and corroboration counts.

### `GET /api/v1/anomalies/series`
- **Query Params (Required):** `geography_level` (`state|district`), `geography_id`, `target_name`; **Optional:** `start_date`, `end_date`.
- **Data Sources & Computation Note:**
  - `state`: Served directly from `state_daily_features.parquet` joined with `phase6_5_validation_state_geo_rollup.csv` & `phase6_6_geographic_rollup.csv`.
  - `district`: Because raw row-level district-day anomaly scores were not persisted on disk, `/api/v1/anomalies/series` projects that **single requested district** lazily from `district_daily_features.parquet` and evaluates the frozen Phase 6 scorers + calibration CDFs in memory (`source_mode: "lazy_single_entity_eval"`), preserving `NOT_SCORABLE` (`null`) on unobserved source days.

---

## 6. Geography Endpoints `[PLANNED 8.3]`

### `GET /api/v1/geography/summary`
- **Data Sources:** `state_descriptive_statistics.csv`, `district_summary_features.parquet`, `forecast_eligibility_summary.csv`, `phase6_6_district_geographic_rollup.csv`.
- **Response:** Canonical counts (`36` states, `807` districts, `759` Tier-1 eligible, `48` excluded), map asset availability notice (`geojson_available: false`), and top-level national aggregate totals.

### `GET /api/v1/geography/states`
- **Query Params:** `sort_by` (`total_operations|total_bio|total_demo|reporting_days`), `order` (`desc|asc`), `limit`, `offset`.
- **Data Sources:** `state_descriptive_statistics.csv` + `phase6_6_geographic_rollup.csv` aggregated alert rates.
- **Response:** State-level operational metrics, shares, rankings, and Phase 6 alert summaries.

### `GET /api/v1/geography/districts`
- **Query Params:** `state` (optional), `cohort_tier` (`sufficiently_observed|excluded_insufficient_history`), `search` (optional substring match on district name), `sort_by`, `limit`, `offset`.
- **Data Sources:** `district_descriptive_statistics.csv`, `forecast_eligibility_summary.csv`, `phase6_6_district_geographic_rollup.csv`.
- **Response:** Paginated canonical districts with operational volume, coverage %, Tier-1 eligibility, and December anomaly rollups.

---

## 7. Evaluation & Robustness Endpoints `[PLANNED 8.3]`

### `GET /api/v1/evaluation/forecasting`
- **Data Sources:** `reports/phase5_4_2_batch3_ml_vs_baseline_comparison.csv`, `reports/phase5_4_2_batch2_model_comparison.csv`, `forecast_split_summary.csv`, `reports/phase5_windows_colab_reproducibility_final_closure.md` (structured summary).
- **Response:** Validation vs held-out December 8-combo matrix, `ridge_log1p` exclusion findings, positive December ML bias diagnostics, and cross-OS Windows/Colab parity results (`XGBoost hist` variance vs `HistGBR` parity).

### `GET /api/v1/evaluation/anomaly-detection`
- **Data Sources:** `isolation_forest_candidate_comparison.csv`, `phase6_5_detector_evaluation_summary.csv`, `phase6_6_severity_summary.csv`, `phase6_6_special_investigations.json`.
- **Response:** Synthetic benchmark sensitivity metrics (explicitly labeled synthetic-only), Nov validation vs Dec holdout severity rates, Sunday negative control (`0.00%` `H+C`), and `20`-day missing Dec enrolment masking audit.

### `GET /api/v1/evaluation/robustness`
- **Data Sources:** `phase6_7_reporting_breadth_analysis.csv`, `phase6_7_reporting_breadth_state_gaps.csv`, `phase6_7_december_23_alert_breakdown.csv`, `phase6_7_detector_reliability_summary.csv`, `phase6_7_source_quality_robustness.csv`, `phase6_7_integrity_audit.json`.
- **Response:** `POST_HOC` Investigation A–E results (`Dec 21–24` biometric contraction, `Dec 23` `40 bio + 16 demo` spillover breakdown, `two_window` `83.12%` solo rate, `7/7` controlled source-quality invariants, `16/16` hash integrity status).
