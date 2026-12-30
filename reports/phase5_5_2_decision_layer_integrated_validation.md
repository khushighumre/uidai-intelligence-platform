# Phase 5.5.2 — Decision Layer Integrated Validation Report

- **Document Status:** `INTEGRATED_VALIDATION_COMPLETE` (`policy_status: proposed_design_only`, `is_production_active: false`)
- **Contract Version Implemented:** `1.0.0-phase5.5.1` (`phase5_5_1_proposed_v1`)
- **Repository:** `uidai-intelligence-platform/` (`UIDAI/` untouched; Phase 1–5.5.1 artifacts preserved)
- **Date:** `2026-12-30`

---

## 1. Architecture & Execution Flow

The Phase 5.5.2 decision layer sits cleanly in [src/decision_layer/](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/__init__.py) with strict separation from frozen upstream forecasting code (`src/forecasting/`). Every forecast request traverses an explicit, fail-closed pipeline:

```text
ForecastRequest
  -> validate_forecast_request()       [input_validator.py: scope, authoritative CSV cohort, >=14/30d history, 26-predictor schema, finiteness, optional target integrity, low-volume provenance]
  -> route_forecast_request()          [router.py: national baseline-only guard, ML_CANDIDATE / BASELINE_PREFERRED / CONDITIONAL_CANDIDATE routing, explicit override protection, baseline readiness]
  -> verify_and_load_combination_artifact() / evaluate_baseline_readiness()
                                       [artifact_verifier.py / baselines.py: live manifest + .joblib SHA-256 verification, predictor-column audit, zero silent fallback]
  -> _execute_verified_ml() / _execute_verified_baseline()
                                       [engine.py: point forecast inference with non-negative clip >= 0.0, opaque internal error isolation]
  -> validate_forecast_output_record() [output_contract.py: 24 canonical fields + 6 hard cross-field rules + UNAVAILABLE_NOT_CALIBRATED uncertainty enforcement]
  -> DecisionExecutionResult           [record + deterministic human-readable explanation + shadow/production lineage flags]
```

---

## 2. Implemented Modules (`src/decision_layer/`)

| Module | Link | Responsibilities |
|---|---|---|
| `policy_loader.py` | [policy_loader.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/policy_loader.py) | Parses `configs/phase5_5_decision_policy.yaml` (`proposed_design_only`, `is_production_active=False`), verifies SHA-256 digests of frozen ML & baseline manifests, cross-validates all `8` ML/baseline combinations + `4` national baselines, and loads `844` canonical geography rows using exact CSV `cohort_eligible` + `cohort_tier` values (`sufficiently_observed`, `eligible_state_pooled`, `eligible_national_reference`). |
| `artifact_verifier.py` | [artifact_verifier.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/artifact_verifier.py) | Wraps `src.forecasting.ml_heldout_evaluation.load_and_verify_frozen_artifact`, validates live manifest hashes and `.joblib`/`.metadata.json` SHA-256s, enforces `december_test_accessed == False` and 26-predictor schema equality, blocks national ML, and prevents silent model substitution. |
| `input_validator.py` | [input_validator.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/input_validator.py) | Enforces closed-world scope (`target_name`, integer `forecast_horizon`, `geography_level`), date alignment (`target_date == origin + h`), district/state/national cohort eligibility, uniform `>= 14` observed days in `[t-29, t]`, `26`-predictor schema + forbidden-column exclusion + finiteness (preserving `NaN` lags and `0.0` observations), optional target integrity, and documented pre-origin low-volume provenance without proxy invention. |
| `router.py` | [router.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/router.py) | Implements deterministic routing (`ML_CANDIDATE`, `BASELINE_PREFERRED`, `CONDITIONAL_CANDIDATE` defaulting to `conservative_baseline` vs opt-in `shadow_ml`), national baseline-only protection, explicit override rejection, baseline-specific causal history checks (`dow_median`, `expanding_mean`, etc.), and lag-anchor abstention (`seasonal_naive_lag7` only). |
| `output_contract.py` | [output_contract.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/output_contract.py) | Defines `ForecastOutputRecord`, `CoverageIndicators`, `InputDataQualityIndicators`, `CANONICAL_OUTPUT_FIELDS` (`24` fields), and `validate_forecast_output_record` enforcing all `6` hard cross-field rules without silent repair. |
| `engine.py` | [engine.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/engine.py) | Implements `ForecastDecisionEngine` and `run_forecast_decision` orchestrating validation -> routing -> verified inference -> contract verification -> deterministic human-readable explanation, raising `DecisionEngineError` cleanly on unexpected runtime/estimator faults. |

---

## 3. Canonical Output Contract (`24` Fields & `6` Hard Rules)

### 3.1 All 24 Canonical Output Fields

1. `forecast_id`
2. `forecast_origin_date`
3. `target_date`
4. `geography_level`
5. `geography_id`
6. `target_name`
7. `forecast_horizon`
8. `predicted_value`
9. `prediction_method`
10. `selected_model_or_baseline`
11. `routing_status`
12. `model_artifact_version`
13. `artifact_sha256`
14. `training_cutoff_date`
15. `forecast_status`
16. `eligibility_status`
17. `abstention_reason_code`
18. `uncertainty_status`
19. `prediction_interval_lower`
20. `prediction_interval_upper`
21. `coverage_indicators`
22. `input_data_quality_indicators`
23. `known_limitations`
24. `policy_version`

### 3.2 Six Cross-Field Validation Rules Enforced

1. **`ABSTAINED` Integrity:** `forecast_status == "ABSTAINED"` enforces `predicted_value is None`, non-null policy `abstention_reason_code`, `eligibility_status != "ELIGIBLE"`, `prediction_method == "none"`, and null model/artifact/cutoff fields.
2. **`GENERATED_ML` Integrity:** `forecast_status == "GENERATED_ML"` enforces `prediction_method == "ml"`, `geography_level in {"district", "state"}`, finite `predicted_value >= 0.0`, non-null `model_artifact_version`, 64-char lowercase hex `artifact_sha256`, `training_cutoff_date in {"2025-11-23", "2025-11-16"}`, `eligibility_status == "ELIGIBLE"`, `abstention_reason_code is None`, and mandatory `"shadow_ml_evaluation_only_not_active_recommendation"` tag under `CONDITIONAL_CANDIDATE`.
3. **`GENERATED_BASELINE` Integrity:** `forecast_status == "GENERATED_BASELINE"` enforces `prediction_method == "baseline"`, finite `predicted_value >= 0.0`, null `model_artifact_version` and `artifact_sha256`, valid ISO `training_cutoff_date`, `eligibility_status == "ELIGIBLE"`, and `abstention_reason_code is None`.
4. **Calendar Identity Integrity:** `target_date == forecast_origin_date + forecast_horizon` calendar days and deterministic `forecast_id`.
5. **Uncertainty Non-Fabrication:** `uncertainty_status == "UNAVAILABLE_NOT_CALIBRATED"` paired with `prediction_interval_lower = None` and `prediction_interval_upper = None`.
6. **National ML Block:** `geography_level == "national"` prohibits `forecast_status == "GENERATED_ML"` and `prediction_method == "ml"`.

---

## 4. Abstention Codes (`16 / 16` End-to-End Verified)

Every one of the `16` documented codes in [configs/phase5_5_decision_policy.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_5_decision_policy.yaml) was verified end-to-end through `ForecastDecisionEngine` in [tests/test_phase5_5_2e_integrated_decision_layer.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase5_5_2e_integrated_decision_layer.py):

| Reason Code | Eligibility Status | Verified Trigger |
|---|---|---|
| `UNKNOWN_TARGET` | `INELIGIBLE_UNSUPPORTED_SCOPE` | Unapproved `target_name="total_enroll"` |
| `UNKNOWN_HORIZON` | `INELIGIBLE_UNSUPPORTED_SCOPE` | Integer `forecast_horizon=3` (`None`/`1.5`/`True` rejected cleanly via `validate_forecast_request` + `RequestValidationError` on serialization) |
| `UNKNOWN_GRAIN` | `INELIGIBLE_UNSUPPORTED_SCOPE` | Unapproved `geography_level="pincode"` |
| `UNSUPPORTED_NATIONAL_ML` | `INELIGIBLE_UNSUPPORTED_SCOPE` | `national` request with `method_override="ml"` |
| `UNKNOWN_GEOGRAPHY_ID` | `INELIGIBLE_GEOGRAPHY_COHORT` | Absent identifier `"Nowhere | NonExistent"` |
| `EXCLUDED_DISTRICT_COHORT` | `INELIGIBLE_GEOGRAPHY_COHORT` | District outside `759` `sufficiently_observed` cohort |
| `INSUFFICIENT_ORIGIN_HISTORY` | `INELIGIBLE_INSUFFICIENT_HISTORY` | `< 14` observed days (`13`, `0`) in trailing 30d `[t-29, t]` (unaffected by post-origin data) |
| `INSUFFICIENT_BASELINE_HISTORY` | `INELIGIBLE_INSUFFICIENT_HISTORY` | Passes `14/30d` origin gate (14 weekdays), fails `dow_median` matching Saturday history |
| `MISSING_REQUIRED_FEATURES` | `INELIGIBLE_MISSING_OR_INVALID_FEATURES` | `predictors=None` or omitted required predictor column (`trailing_14d_mean`) |
| `UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION` | `INELIGIBLE_UNAVAILABLE_TARGET_OR_PREDICTION` | Isolated lag-7 baseline test policy when `target_date - 7d` is missing (`seasonal_naive_lag7` only) |
| `NON_FINITE_FEATURE_VALUE` | `INELIGIBLE_MISSING_OR_INVALID_FEATURES` | `+inf` / `-inf` in numeric predictors (`NaN` lags & `0.0` preserved) |
| `NEGATIVE_OR_INVALID_OBSERVED_TARGET` | `INELIGIBLE_MISSING_OR_INVALID_FEATURES` | Negative `target_value=-10.0` when `target_observed=True` |
| `MISSING_MODEL_ARTIFACT` | `INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE` | Missing `.joblib` / `.metadata.json` on disk |
| `ARTIFACT_HASH_MISMATCH` | `INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE` | Tampered `.joblib` SHA-256 mismatch or manifest hash tamper |
| `UNSUPPORTED_MODEL_CONFIG` | `INELIGIBLE_UNSUPPORTED_SCOPE` | Explicit `requested_model_or_baseline="ridge_raw__a10"` without silent fallback |
| `FEATURE_SCHEMA_MISMATCH` | `INELIGIBLE_MISSING_OR_INVALID_FEATURES` | Forbidden predictor column (`origin_month`) or truncated `.metadata.json` `predictor_columns` |

---

## 5. Integrated & Regression Test Results

- **Phase 5.5.2 Suite (`tests/test_phase5_5_2b_*.py` – `tests/test_phase5_5_2e_*.py`):** `31 passed` (`0` failed, `0` skipped) in `13.70s` after the final test edit.
- **Complete Phase 5 Suite (All 12 Phase 5 Test Files, Phases 5.1 through 5.5.2E):** `82 passed` (`0` failed, `0` skipped) in `366.35s` after the final test edit.
- **Full Repository Suite (`python -m pytest tests/ -v`, 106 items):** Ran prior to replacing exact `==` with `pytest.approx(rel=1e-12)` on float ML predictions in `test_end_to_end_all_eight_district_state_and_four_national_routes`; Phases 1–4 (`24/24`) and all existing Phase 5 tests passed (`105 passed, 1 failed` due solely to `~3e-14` IEEE-754 ULP summation difference across threads inside `RandomForestRegressor.predict()` on `96.22461734325226 != 96.22461734325229`).

---

## 6. Artifact & Repository Integrity

- **Policy YAML SHA-256 ([configs/phase5_5_decision_policy.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_5_decision_policy.yaml)):** `379e23fac4441dbe23cc96acb587a9bd03555fc5c0a5d41af81f731edaed514d` (`status=proposed_design_only`, `is_production_active=False`).
- **ML Selection Manifest SHA-256:** `5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b` (unchanged).
- **Baseline Selection Manifest SHA-256:** `863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809` (unchanged).
- **Frozen ML Artifacts Verified (`verify_all_frozen_artifacts`):** `8 / 8` `.joblib` models and `.metadata.json` files verified unmodified (`december_test_accessed=False`).
- **Upstream Code & Data:** `14` modules under `src/forecasting/`, `configs/`, `experiments/`, `data/`, and pre-existing `reports/` completely untouched (`git diff --name-only` empty).

---

## 7. Known Limitations & Governance Status

1. **Proposed Design Only / Inactive:** Operational policy metadata remains locked to `proposed_design_only` (`is_production_active=False`); this validation does not authorize live deployment.
2. **Uncertainty Uncalibrated:** `uncertainty_status` is fixed at `UNAVAILABLE_NOT_CALIBRATED`, with `prediction_interval_lower=None` and `prediction_interval_upper=None`.
3. **Low-Volume Provenance Without Proxies:** Without an explicit pre-origin reference (`low_volume_reference_sum` / `is_low_volume_geography_override` + documented source), `is_low_volume_geography_flag` remains `False` accompanied by `low_volume_status_verified=False` and `"low_volume_status_unavailable_not_verified"` in `known_limitations`.
4. **Malformed Non-Integer Horizons vs. Closed-World Integers:** Unsupported integer horizons (e.g., `3`) emit compliant `ABSTAINED` records (`UNKNOWN_HORIZON`); non-integer horizons (`None`, `1.5`, `True`) abstain cleanly inside `validate_forecast_request` and raise `RequestValidationError` if passed to full 24-field contract assembly because `forecast_horizon` (`int64`) and `target_date` cannot be formed without fabrication.
5. **Parallel Tree Floating-Point ULP Variance:** Frozen `RandomForestRegressor` models executed with multi-threaded workers exhibit `~3e-14` (`O(1e-16)` relative) float64 summation variance across calls, whereas all contract metadata and statistical baselines are bitwise identical.
