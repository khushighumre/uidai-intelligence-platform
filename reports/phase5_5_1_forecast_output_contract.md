# Phase 5.5.1 — Unified Forecast Output Contract Specification

- **Document Status:** `PROPOSED_CONTRACT_SPECIFICATION` (Schema & Validation Specification Only; Not Active Production API)
- **Contract Version:** `1.0.0-phase5.5.1`
- **Applies Uniformly To:** Frozen Supervised ML Forecasts (`ml`), Frozen Statistical Baseline Forecasts (`baseline`), and Deterministic Abstention Records (`ABSTAINED`).

---

## 1. Design Principles

1. **Single Unified Record Contract:** Upstream analytics, evaluation harnesses, and future decision-support consumers read **one identical schema** regardless of whether a row originated from `RandomForest`, `XGBoost`, `ExpandingMeanBaseline`, `DayOfWeekMedianBaseline`, or an eligibility gate abstention.
2. **Zero Fabricated Uncertainty:** Neither Phase 5.3.2 nor Phase 5.4.2 calibrated prediction intervals. Accordingly, `uncertainty_status` is locked to `UNAVAILABLE_NOT_CALIBRATED`, and `prediction_interval_lower` / `prediction_interval_upper` are strictly nullable and `null` in all v1.0.0 records.
3. **Strict Semantic Separation:** Observed zeroes (`0.0`), missing calendar observations (`NaN`), unavailable lag predictions, and ineligible geographies remain cleanly distinguishable across dedicated indicator fields.

---

## 2. Canonical Field Schema Specification

| # | Field Name | Data Type | Nullable? | Allowed Enum / Format Rule | Description |
|---:|---|---|---:|---|---|
| 1 | `forecast_id` | `string` | `False` | Deterministic key: `"{geography_level}__{geography_id}__{target_name}__h{forecast_horizon}__{forecast_origin_date}__{prediction_method}"` | Unique deterministic identifier per forecast attempt. |
| 2 | `forecast_origin_date` | `string (ISO-8601 date)` | `False` | `YYYY-MM-DD` | Last causal calendar date `t` whose observed information is permitted for forecasting. |
| 3 | `target_date` | `string (ISO-8601 date)` | `False` | `YYYY-MM-DD`; invariant `target_date == forecast_origin_date + forecast_horizon calendar days` | Exact future calendar date being forecast (`t + h`). |
| 4 | `geography_level` | `string (enum)` | `False` | `district`, `state`, `national` | Spatial aggregation level (`national` is baseline-only). |
| 5 | `geography_id` | `string` | `False` | Canonical Phase 2/3 identifier (`"<State> \| <District>"`, `"<State>"`, or `"ALL_INDIA"`) | Unique geographic entity name matching `forecast_eligibility_summary.csv`. |
| 6 | `target_name` | `string (enum)` | `False` | `total_bio`, `total_demo` | Approved operational forecast target variable. |
| 7 | `forecast_horizon` | `int64 (enum)` | `False` | `1`, `7` | Forecast step ahead in calendar days (`h`). |
| 8 | `predicted_value` | `float64` | **`True`** | Must be finite and `>= 0.0` when `forecast_status != 'ABSTAINED'`; **must be `null`** when `forecast_status == 'ABSTAINED'` | Clipped non-negative point forecast of operational event volume (`NaN` if abstained). |
| 9 | `prediction_method` | `string (enum)` | `False` | `ml`, `baseline`, `none` (`none` allowed only when abstained prior to routing) | Method family used to generate the forecast. |
| 10 | `selected_model_or_baseline` | `string` | **`True`** | Frozen Batch 2 `config_id` (e.g., `random_forest__d10`, `xgb_hist__l2_d4`) or Phase 5.3.2 `baseline_name` (`expanding_mean`, `dow_median`, `expanding_median`, `last_observation`); `null` if abstained pre-routing | Exact frozen identifier from `ml_validation_selection_manifest.json` or `baseline_validation_selection_manifest.json`. |
| 11 | `routing_status` | `string (enum)` | `False` | `ML_CANDIDATE`, `BASELINE_PREFERRED`, `CONDITIONAL_CANDIDATE`, `INSUFFICIENT_EVIDENCE` | Policy classification for `(geography_level, target_name, forecast_horizon)` from [phase5_5_1_routing_matrix.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_5_1_routing_matrix.csv). |
| 12 | `model_artifact_version` | `string` | **`True`** | Artifact filename or version tag (e.g., `total_demo__h1__district__random_forest__d10__cutoff_2025-11-23.joblib`); `null` for stateless `baseline` or `ABSTAINED` | Frozen serialized ML model filename under `experiments/phase5/ml/artifacts/`. |
| 13 | `artifact_sha256` | `string` | **`True`** | 64-char lowercase hex SHA-256 when `prediction_method == 'ml'`; `null` for stateless `baseline` or `ABSTAINED` | Cryptographic digest verified before inference against `ml_validation_selection_manifest.json`. |
| 14 | `training_cutoff_date` | `string (ISO-8601 date)` | **`True`** | `YYYY-MM-DD` (`2025-11-23` for `h=1`, `2025-11-16` for `h=7` frozen ML; `forecast_origin_date` for causal stateless baselines; `null` if `ABSTAINED`) | Latest target date permitted during training or baseline fitting (`target_date <= training_cutoff_date`). |
| 15 | `forecast_status` | `string (enum)` | `False` | `GENERATED_ML`, `GENERATED_BASELINE`, `ABSTAINED` | Execution outcome indicator. |
| 16 | `eligibility_status` | `string (enum)` | `False` | `ELIGIBLE`, `INELIGIBLE_UNSUPPORTED_SCOPE`, `INELIGIBLE_GEOGRAPHY_COHORT`, `INELIGIBLE_INSUFFICIENT_HISTORY`, `INELIGIBLE_MISSING_OR_INVALID_FEATURES`, `INELIGIBLE_UNAVAILABLE_TARGET_OR_PREDICTION`, `INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE` | Outcome of deterministic gate pipeline. |
| 17 | `abstention_reason_code` | `string (enum)` | **`True`** | `null` iff `forecast_status != 'ABSTAINED'`; otherwise one of the `16` documented codes in `configs/phase5_5_decision_policy.yaml` | Standardized machine-readable reason when a forecast is withheld. |
| 18 | `uncertainty_status` | `string (enum)` | `False` | `UNAVAILABLE_NOT_CALIBRATED` | Explicit honesty flag declaring intervals are uncalibrated in v1.0.0. |
| 19 | `prediction_interval_lower` | `float64` | **`True`** | Must be `null` whenever `uncertainty_status == 'UNAVAILABLE_NOT_CALIBRATED'` | Reserved lower bound (not populated in Phase 5.5.1). |
| 20 | `prediction_interval_upper` | `float64` | **`True`** | Must be `null` whenever `uncertainty_status == 'UNAVAILABLE_NOT_CALIBRATED'` | Reserved upper bound (not populated in Phase 5.5.1). |
| 21 | `coverage_indicators` | `object / flat struct` | `False` | Subfields: `origin_obs_count_trailing_30d` (`int >= 0`), `eligible_origin` (`bool`), `combo_dec_prediction_coverage_pct` (`float [0, 100]`), `is_low_volume_geography_flag` (`bool`) | Captures local history sufficiency and benchmark coverage context. |
| 22 | `input_data_quality_indicators` | `object / flat struct` | `False` | Subfields: `hist_at_t_is_observed` (`bool`), `hist_at_t_minus_7_is_observed` (`bool`), `days_since_last_obs` (`int >= 0`), `input_has_missing_lags` (`bool`), `input_has_nonfinite_values` (`bool`), `zero_history_values_count_30d` (`int >= 0`) | Preserves gap vs. genuine observed zero distinction without coercion. |
| 23 | `known_limitations` | `list[string]` | `False` | Non-empty standardized warning tags (e.g., `["event_volume_not_unique_individuals", "frozen_pre_december_cutoff", "positive_ml_bias_risk", "no_calibrated_uncertainty"]`) | Mandatory interpretive guardrails attached to every output record. |
| 24 | `policy_version` | `string` | `False` | `"phase5_5_1_proposed_v1"` | Contract & decision policy version tag. |

---

## 3. Cross-Field Validation Rules (Hard Schema Assertions)

1. **`ABSTAINED` Integrity:** `forecast_status == 'ABSTAINED'` implies `predicted_value is null`, `abstention_reason_code is not null`, and `eligibility_status != 'ELIGIBLE'`.
2. **`GENERATED_ML` Integrity:** `forecast_status == 'GENERATED_ML'` implies `prediction_method == 'ml'`, `geography_level in {'district', 'state'}`, `predicted_value >= 0.0` (finite), `model_artifact_version is not null`, `len(artifact_sha256) == 64`, `training_cutoff_date in {'2025-11-23', '2025-11-16'}` (for Batch 2 frozen models), `abstention_reason_code is null`, and `eligibility_status == 'ELIGIBLE'`.
3. **`GENERATED_BASELINE` Integrity:** `forecast_status == 'GENERATED_BASELINE'` implies `prediction_method == 'baseline'`, `predicted_value >= 0.0` (finite), `model_artifact_version is null`, `artifact_sha256 is null`, `abstention_reason_code is null`, and `eligibility_status == 'ELIGIBLE'`.
4. **Calendar Identity Integrity:** `pd.Timestamp(target_date) == pd.Timestamp(forecast_origin_date) + pd.Timedelta(days=int(forecast_horizon))`.
5. **Uncertainty Non-Fabrication:** `uncertainty_status == 'UNAVAILABLE_NOT_CALIBRATED'` implies both `prediction_interval_lower is null` and `prediction_interval_upper is null`.
6. **National ML Block:** If `geography_level == 'national'`, `forecast_status` MUST NEVER equal `'GENERATED_ML'` and `prediction_method` MUST NEVER equal `'ml'`.

---

## 4. Reference Record Examples

### Example A — Valid ML Forecast (`GENERATED_ML`)

```json
{
  "forecast_id": "district__Bihar | Patna__total_demo__h1__2025-12-15__ml",
  "forecast_origin_date": "2025-12-15",
  "target_date": "2025-12-16",
  "geography_level": "district",
  "geography_id": "Bihar | Patna",
  "target_name": "total_demo",
  "forecast_horizon": 1,
  "predicted_value": 1842.37,
  "prediction_method": "ml",
  "selected_model_or_baseline": "random_forest__d10",
  "routing_status": "ML_CANDIDATE",
  "model_artifact_version": "total_demo__h1__district__random_forest__d10__cutoff_2025-11-23.joblib",
  "artifact_sha256": "35205ff9842eeb724929f886ce2f1771a71a7f197a6aad5cf54d4df9c873867e",
  "training_cutoff_date": "2025-11-23",
  "forecast_status": "GENERATED_ML",
  "eligibility_status": "ELIGIBLE",
  "abstention_reason_code": null,
  "uncertainty_status": "UNAVAILABLE_NOT_CALIBRATED",
  "prediction_interval_lower": null,
  "prediction_interval_upper": null,
  "coverage_indicators": {
    "origin_obs_count_trailing_30d": 26,
    "eligible_origin": true,
    "combo_dec_prediction_coverage_pct": 100.0,
    "is_low_volume_geography_flag": false
  },
  "input_data_quality_indicators": {
    "hist_at_t_is_observed": true,
    "hist_at_t_minus_7_is_observed": true,
    "days_since_last_obs": 0,
    "input_has_missing_lags": false,
    "input_has_nonfinite_values": false,
    "zero_history_values_count_30d": 0
  },
  "known_limitations": [
    "event_volume_not_unique_individuals",
    "frozen_pre_december_cutoff_2025_11_23",
    "no_calibrated_uncertainty"
  ],
  "policy_version": "phase5_5_1_proposed_v1"
}
```

### Example B — Valid Baseline Forecast (`GENERATED_BASELINE`, Conditional Fallback / Baseline Preferred)

```json
{
  "forecast_id": "state__Maharashtra__total_bio__h1__2025-12-15__baseline",
  "forecast_origin_date": "2025-12-15",
  "target_date": "2025-12-16",
  "geography_level": "state",
  "geography_id": "Maharashtra",
  "target_name": "total_bio",
  "forecast_horizon": 1,
  "predicted_value": 24810.0,
  "prediction_method": "baseline",
  "selected_model_or_baseline": "dow_median",
  "routing_status": "BASELINE_PREFERRED",
  "model_artifact_version": null,
  "artifact_sha256": null,
  "training_cutoff_date": "2025-12-15",
  "forecast_status": "GENERATED_BASELINE",
  "eligibility_status": "ELIGIBLE",
  "abstention_reason_code": null,
  "uncertainty_status": "UNAVAILABLE_NOT_CALIBRATED",
  "prediction_interval_lower": null,
  "prediction_interval_upper": null,
  "coverage_indicators": {
    "origin_obs_count_trailing_30d": 24,
    "eligible_origin": true,
    "combo_dec_prediction_coverage_pct": 100.0,
    "is_low_volume_geography_flag": false
  },
  "input_data_quality_indicators": {
    "hist_at_t_is_observed": true,
    "hist_at_t_minus_7_is_observed": false,
    "days_since_last_obs": 0,
    "input_has_missing_lags": true,
    "input_has_nonfinite_values": false,
    "zero_history_values_count_30d": 0
  },
  "known_limitations": [
    "event_volume_not_unique_individuals",
    "stateless_causal_baseline_preferred_over_frozen_ml",
    "no_calibrated_uncertainty"
  ],
  "policy_version": "phase5_5_1_proposed_v1"
}
```

### Example C — Explicit Abstention Record (`ABSTAINED`, Excluded District Cohort)

```json
{
  "forecast_id": "district__ExcludedExample__total_bio__h1__2025-12-15__none",
  "forecast_origin_date": "2025-12-15",
  "target_date": "2025-12-16",
  "geography_level": "district",
  "geography_id": "ExcludedExample",
  "target_name": "total_bio",
  "forecast_horizon": 1,
  "predicted_value": null,
  "prediction_method": "none",
  "selected_model_or_baseline": null,
  "routing_status": "INSUFFICIENT_EVIDENCE",
  "model_artifact_version": null,
  "artifact_sha256": null,
  "training_cutoff_date": null,
  "forecast_status": "ABSTAINED",
  "eligibility_status": "INELIGIBLE_GEOGRAPHY_COHORT",
  "abstention_reason_code": "EXCLUDED_DISTRICT_COHORT",
  "uncertainty_status": "UNAVAILABLE_NOT_CALIBRATED",
  "prediction_interval_lower": null,
  "prediction_interval_upper": null,
  "coverage_indicators": {
    "origin_obs_count_trailing_30d": 5,
    "eligible_origin": false,
    "combo_dec_prediction_coverage_pct": 0.0,
    "is_low_volume_geography_flag": true
  },
  "input_data_quality_indicators": {
    "hist_at_t_is_observed": false,
    "hist_at_t_minus_7_is_observed": false,
    "days_since_last_obs": 11,
    "input_has_missing_lags": true,
    "input_has_nonfinite_values": false,
    "zero_history_values_count_30d": 0
  },
  "known_limitations": [
    "district_outside_759_sufficiently_observed_cohort",
    "missing_reporting_not_zero_filled"
  ],
  "policy_version": "phase5_5_1_proposed_v1"
}
```
