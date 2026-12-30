"""Focused unit and integration tests for Phase 5.5.2 Batch D (output contract & decision engine)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.decision_layer import (
    CANONICAL_OUTPUT_FIELDS,
    CONSERVATIVE_BASELINE_MODE,
    SHADOW_EVAL_LIMITATION_TAG,
    SHADOW_ML_MODE,
    UNCERTAINTY_UNAVAILABLE_ENUM,
    ContractValidationError,
    DecisionEngineError,
    ForecastDecisionEngine,
    ForecastRequest,
    PolicyIntegrityError,
    load_decision_policy,
    run_forecast_decision,
    validate_forecast_output_record,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def real_policy():
    return load_decision_policy(project_root=PROJECT_ROOT)


def _pick_geographies(policy) -> tuple[str, str, str]:
    elig_dist = next(e.geography_id for e in policy.eligibility_registry.values() if e.geography_level == "district" and e.cohort_eligible)
    excl_dist = next(e.geography_id for e in policy.eligibility_registry.values() if e.geography_level == "district" and not e.cohort_eligible)
    elig_state = next(e.geography_id for e in policy.eligibility_registry.values() if e.geography_level == "state" and e.cohort_eligible)
    return elig_dist, excl_dist, elig_state


def _make_predictors(
    *,
    geography_level: str,
    geography_id: str,
    origin_obs_30d: int = 20,
    lag7_value: float | None = 120.0,
) -> dict[str, Any]:
    parent_state = "ALL_INDIA" if geography_level == "national" else geography_id.split(" | ")[0]
    lag7 = np.nan if lag7_value is None else float(lag7_value)
    return {
        "hist_at_t": 150.0,
        "hist_at_t_minus_1": 140.0,
        "hist_at_t_minus_7": lag7,
        "hist_at_t_minus_14": 110.0,
        "trailing_7d_mean": 135.0,
        "trailing_7d_median": 132.0,
        "trailing_7d_std": 12.0,
        "trailing_7d_obs_count": 7,
        "trailing_14d_mean": 130.0,
        "trailing_14d_median": 128.0,
        "trailing_14d_obs_count": 14,
        "trailing_30d_obs_count": int(origin_obs_30d),
        "last_obs_value": 150.0,
        "days_since_last_obs": 0,
        "origin_day_of_week": 1,
        "origin_is_weekend": 0,
        "target_day_of_week": 2,
        "target_is_weekend": 0,
        "hist_at_t_is_observed": 1,
        "hist_at_t_minus_7_is_observed": 0 if lag7_value is None else 1,
        "trailing_7d_vs_14d_ratio": 1.038,
        "target_day_of_month": 26,
        "target_is_month_start": 0,
        "target_is_month_end": 0,
        "parent_state": parent_state,
        "geography_id": geography_id,
    }


def _make_causal_history(origin_date: str = "2025-11-25", n_obs: int = 20, value: float = 200.0) -> pd.Series:
    dates = pd.date_range(end=pd.Timestamp(origin_date), periods=n_obs, freq="D")
    return pd.Series([float(value)] * len(dates), index=dates, dtype=float)


def _sample_valid_ml_dict(policy) -> dict[str, Any]:
    rule = policy.combination_rules["total_demo__h1__district"]
    return {
        "forecast_id": "district__Bihar | Patna__total_demo__h1__2025-11-25__ml",
        "forecast_origin_date": "2025-11-25",
        "target_date": "2025-11-26",
        "geography_level": "district",
        "geography_id": "Bihar | Patna",
        "target_name": "total_demo",
        "forecast_horizon": 1,
        "predicted_value": 1842.37,
        "prediction_method": "ml",
        "selected_model_or_baseline": rule.frozen_ml.config_id,
        "routing_status": "ML_CANDIDATE",
        "model_artifact_version": rule.frozen_ml.artifact_filename,
        "artifact_sha256": rule.frozen_ml.artifact_sha256,
        "training_cutoff_date": rule.frozen_ml.cutoff_date,
        "forecast_status": "GENERATED_ML",
        "eligibility_status": "ELIGIBLE",
        "abstention_reason_code": None,
        "uncertainty_status": UNCERTAINTY_UNAVAILABLE_ENUM,
        "prediction_interval_lower": None,
        "prediction_interval_upper": None,
        "coverage_indicators": {
            "origin_obs_count_trailing_30d": 20,
            "eligible_origin": True,
            "combo_dec_prediction_coverage_pct": 100.0,
            "is_low_volume_geography_flag": False,
        },
        "input_data_quality_indicators": {
            "hist_at_t_is_observed": True,
            "hist_at_t_minus_7_is_observed": True,
            "days_since_last_obs": 0,
            "input_has_missing_lags": False,
            "input_has_nonfinite_values": False,
            "zero_history_values_count_30d": 0,
            "low_volume_status_verified": False,
            "low_volume_evaluation_status": "unavailable_not_verified",
        },
        "known_limitations": [
            "event_volume_not_unique_individuals",
            "low_volume_status_unavailable_not_verified",
            "no_calibrated_uncertainty",
        ],
        "policy_version": policy.policy_version,
    }


def _sample_valid_abstained_dict(policy) -> dict[str, Any]:
    return {
        "forecast_id": "district__ExcludedExample__total_bio__h1__2025-11-25__none",
        "forecast_origin_date": "2025-11-25",
        "target_date": "2025-11-26",
        "geography_level": "district",
        "geography_id": "ExcludedExample",
        "target_name": "total_bio",
        "forecast_horizon": 1,
        "predicted_value": None,
        "prediction_method": "none",
        "selected_model_or_baseline": None,
        "routing_status": "INSUFFICIENT_EVIDENCE",
        "model_artifact_version": None,
        "artifact_sha256": None,
        "training_cutoff_date": None,
        "forecast_status": "ABSTAINED",
        "eligibility_status": "INELIGIBLE_GEOGRAPHY_COHORT",
        "abstention_reason_code": "EXCLUDED_DISTRICT_COHORT",
        "uncertainty_status": UNCERTAINTY_UNAVAILABLE_ENUM,
        "prediction_interval_lower": None,
        "prediction_interval_upper": None,
        "coverage_indicators": {
            "origin_obs_count_trailing_30d": 5,
            "eligible_origin": False,
            "combo_dec_prediction_coverage_pct": 0.0,
            "is_low_volume_geography_flag": False,
        },
        "input_data_quality_indicators": {
            "hist_at_t_is_observed": False,
            "hist_at_t_minus_7_is_observed": False,
            "days_since_last_obs": 11,
            "input_has_missing_lags": True,
            "input_has_nonfinite_values": False,
            "zero_history_values_count_30d": 0,
            "low_volume_status_verified": False,
            "low_volume_evaluation_status": "unavailable_not_verified",
        },
        "known_limitations": [
            "district_outside_759_sufficiently_observed_cohort",
            "low_volume_status_unavailable_not_verified",
        ],
        "policy_version": policy.policy_version,
    }


def test_canonical_24_fields_and_valid_contract_validation(real_policy) -> None:
    assert len(CANONICAL_OUTPUT_FIELDS) == 24
    ml_payload = _sample_valid_ml_dict(real_policy)
    assert tuple(ml_payload.keys()) == CANONICAL_OUTPUT_FIELDS

    validated_ml = validate_forecast_output_record(ml_payload, policy=real_policy)
    assert tuple(validated_ml.to_dict().keys()) == CANONICAL_OUTPUT_FIELDS
    assert validated_ml.uncertainty_status == UNCERTAINTY_UNAVAILABLE_ENUM
    assert validated_ml.prediction_interval_lower is None
    assert validated_ml.prediction_interval_upper is None

    validated_abst = validate_forecast_output_record(_sample_valid_abstained_dict(real_policy), policy=real_policy)
    assert validated_abst.is_abstained is True
    assert validated_abst.predicted_value is None


def test_all_six_hard_cross_field_rules_and_schema_rejections(real_policy) -> None:
    # Missing/extra field rejected without silent repair
    missing_key = _sample_valid_ml_dict(real_policy)
    missing_key.pop("policy_version")
    with pytest.raises(ContractValidationError, match="24 canonical fields"):
        validate_forecast_output_record(missing_key, policy=real_policy)

    # Rule 1: ABSTAINED integrity
    bad_abst = _sample_valid_abstained_dict(real_policy)
    bad_abst["predicted_value"] = 0.0
    with pytest.raises(ContractValidationError, match="Rule 1"):
        validate_forecast_output_record(bad_abst, policy=real_policy)

    bad_abst2 = _sample_valid_abstained_dict(real_policy)
    bad_abst2["eligibility_status"] = "ELIGIBLE"
    with pytest.raises(ContractValidationError, match="Rule 1"):
        validate_forecast_output_record(bad_abst2, policy=real_policy)

    # Rule 2: GENERATED_ML integrity (cutoff date, sha256, negative prediction)
    bad_ml_cutoff = _sample_valid_ml_dict(real_policy)
    bad_ml_cutoff["training_cutoff_date"] = "2025-12-10"
    with pytest.raises(ContractValidationError, match="Rule 2"):
        validate_forecast_output_record(bad_ml_cutoff, policy=real_policy)

    bad_ml_neg = _sample_valid_ml_dict(real_policy)
    bad_ml_neg["predicted_value"] = -1.0
    with pytest.raises(ContractValidationError, match=">= 0.0"):
        validate_forecast_output_record(bad_ml_neg, policy=real_policy)

    # Rule 3: GENERATED_BASELINE integrity (must keep artifact fields null)
    bad_bl = _sample_valid_ml_dict(real_policy)
    bad_bl["forecast_status"] = "GENERATED_BASELINE"
    bad_bl["prediction_method"] = "baseline"
    bad_bl["forecast_id"] = "district__Bihar | Patna__total_demo__h1__2025-11-25__baseline"
    bad_bl["routing_status"] = "BASELINE_PREFERRED"
    bad_bl["selected_model_or_baseline"] = "expanding_mean"
    with pytest.raises(ContractValidationError, match="Rule 3"):
        validate_forecast_output_record(bad_bl, policy=real_policy)

    # Rule 4: Calendar Identity Integrity
    bad_cal = _sample_valid_ml_dict(real_policy)
    bad_cal["target_date"] = "2025-11-28"
    with pytest.raises(ContractValidationError, match="Rule 4"):
        validate_forecast_output_record(bad_cal, policy=real_policy)

    # Rule 5: Uncertainty Non-Fabrication
    bad_unc = _sample_valid_ml_dict(real_policy)
    bad_unc["prediction_interval_lower"] = 1000.0
    bad_unc["prediction_interval_upper"] = 2500.0
    with pytest.raises(ContractValidationError, match="Rule 5"):
        validate_forecast_output_record(bad_unc, policy=real_policy)

    bad_unc_status = _sample_valid_ml_dict(real_policy)
    bad_unc_status["uncertainty_status"] = "CONFORMAL_90"
    with pytest.raises(ContractValidationError, match="Rule 5"):
        validate_forecast_output_record(bad_unc_status, policy=real_policy)

    # Rule 6: National ML Block
    bad_nat_ml = _sample_valid_ml_dict(real_policy)
    bad_nat_ml["geography_level"] = "national"
    bad_nat_ml["geography_id"] = "ALL_INDIA"
    bad_nat_ml["forecast_id"] = "national__ALL_INDIA__total_demo__h1__2025-11-25__ml"
    with pytest.raises(ContractValidationError, match="Rule 6"):
        validate_forecast_output_record(bad_nat_ml, policy=real_policy)

    # Shadow ML without explicit shadow limitation tag must be rejected
    bad_shadow = _sample_valid_ml_dict(real_policy)
    bad_shadow["routing_status"] = "CONDITIONAL_CANDIDATE"
    with pytest.raises(ContractValidationError, match="shadow_ml_evaluation_only"):
        validate_forecast_output_record(bad_shadow, policy=real_policy)


def test_engine_executes_verified_frozen_ml_and_is_deterministic(real_policy) -> None:
    elig_dist, _, _ = _pick_geographies(real_policy)
    engine = ForecastDecisionEngine(policy=real_policy)
    req = ForecastRequest(
        geography_level="district",
        geography_id=elig_dist,
        target_name="total_demo",
        forecast_horizon=1,
        forecast_origin_date="2025-11-25",
        predictors=_make_predictors(geography_level="district", geography_id=elig_dist, lag7_value=None),
        history_series=_make_causal_history("2025-11-25", n_obs=20),
    )

    res1 = engine.decide(req)
    res2 = engine.decide(req)

    assert res1.record == res2.record
    assert res1.explanation == res2.explanation
    assert res1.policy_is_production_active is False
    assert res1.is_shadow_evaluation is False

    rec = res1.record
    assert rec.forecast_status == "GENERATED_ML"
    assert rec.prediction_method == "ml"
    assert rec.selected_model_or_baseline == "random_forest__d10"
    assert rec.routing_status == "ML_CANDIDATE"
    assert rec.training_cutoff_date == "2025-11-23"
    assert rec.predicted_value is not None and rec.predicted_value >= 0.0
    assert rec.uncertainty_status == UNCERTAINTY_UNAVAILABLE_ENUM
    assert rec.prediction_interval_lower is None and rec.prediction_interval_upper is None
    assert rec.input_data_quality_indicators.input_has_missing_lags is True
    assert rec.input_data_quality_indicators.low_volume_status_verified is False
    assert "low_volume_status_unavailable_not_verified" in rec.known_limitations


def test_engine_executes_baseline_conditional_and_shadow_modes(real_policy) -> None:
    elig_dist, _, elig_state = _pick_geographies(real_policy)
    hist = _make_causal_history("2025-11-25", n_obs=20, value=310.0)
    engine = ForecastDecisionEngine(policy=real_policy)

    # 1. BASELINE_PREFERRED state
    res_state = engine.decide(
        ForecastRequest(
            "state",
            elig_state,
            "total_bio",
            1,
            "2025-11-25",
            predictors=_make_predictors(geography_level="state", geography_id=elig_state),
            history_series=hist,
        )
    )
    assert res_state.record.forecast_status == "GENERATED_BASELINE"
    assert res_state.record.selected_model_or_baseline == "dow_median"
    assert res_state.record.predicted_value == pytest.approx(310.0)
    assert res_state.record.model_artifact_version is None and res_state.record.artifact_sha256 is None

    # 2. National baseline + national ML override abstention
    res_nat = engine.decide(
        ForecastRequest(
            "national",
            "ALL_INDIA",
            "total_demo",
            1,
            "2025-11-25",
            predictors=_make_predictors(geography_level="national", geography_id="ALL_INDIA"),
            history_series=hist,
        )
    )
    assert res_nat.record.forecast_status == "GENERATED_BASELINE"
    assert res_nat.record.routing_status == "BASELINE_PREFERRED"
    assert res_nat.record.selected_model_or_baseline == "dow_median"

    res_nat_ml = engine.decide(
        ForecastRequest(
            "national",
            "ALL_INDIA",
            "total_demo",
            1,
            "2025-11-25",
            predictors=_make_predictors(geography_level="national", geography_id="ALL_INDIA"),
            history_series=hist,
            method_override="ml",
        )
    )
    assert res_nat_ml.record.forecast_status == "ABSTAINED"
    assert res_nat_ml.record.abstention_reason_code == "UNSUPPORTED_NATIONAL_ML"
    assert res_nat_ml.record.predicted_value is None

    # 3. CONDITIONAL_CANDIDATE -> conservative baseline default vs explicit shadow_ml
    req_cond = ForecastRequest(
        "district",
        elig_dist,
        "total_bio",
        1,
        "2025-11-25",
        predictors=_make_predictors(geography_level="district", geography_id=elig_dist),
        history_series=hist,
    )
    res_cons = engine.decide(req_cond, conditional_mode=CONSERVATIVE_BASELINE_MODE)
    assert res_cons.record.forecast_status == "GENERATED_BASELINE"
    assert res_cons.record.routing_status == "CONDITIONAL_CANDIDATE"
    assert res_cons.record.selected_model_or_baseline == "expanding_mean"
    assert res_cons.is_shadow_evaluation is False

    res_shadow = engine.decide(req_cond, conditional_mode=SHADOW_ML_MODE)
    assert res_shadow.record.forecast_status == "GENERATED_ML"
    assert res_shadow.record.routing_status == "CONDITIONAL_CANDIDATE"
    assert res_shadow.record.selected_model_or_baseline == "xgb_hist__l2_d4"
    assert res_shadow.is_shadow_evaluation is True
    assert SHADOW_EVAL_LIMITATION_TAG in res_shadow.record.known_limitations
    assert "SHADOW EVALUATION ONLY" in res_shadow.explanation


def test_engine_propagates_validation_override_and_artifact_abstentions(real_policy, tmp_path: Path) -> None:
    elig_dist, excl_dist, _ = _pick_geographies(real_policy)
    hist = _make_causal_history("2025-11-25", n_obs=20)
    preds = _make_predictors(geography_level="district", geography_id=elig_dist)

    # Excluded district abstention
    res_excl = run_forecast_decision(
        ForecastRequest("district", excl_dist, "total_bio", 1, "2025-11-25", predictors=_make_predictors(geography_level="district", geography_id=excl_dist), history_series=hist),
        policy=real_policy,
    )
    assert (res_excl.record.forecast_status, res_excl.record.abstention_reason_code, res_excl.record.predicted_value) == (
        "ABSTAINED",
        "EXCLUDED_DISTRICT_COHORT",
        None,
    )

    # Unsupported model override never silently swaps
    res_override = run_forecast_decision(
        ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist, requested_model_or_baseline="xgb_hist__l2_d4"),
        policy=real_policy,
    )
    assert (res_override.record.forecast_status, res_override.record.abstention_reason_code) == (
        "ABSTAINED",
        "UNSUPPORTED_MODEL_CONFIG",
    )

    # Corrupt artifact on disk -> ARTIFACT_HASH_MISMATCH (no silent fallback)
    corrupt_dir = tmp_path / "corrupt_arts"
    corrupt_dir.mkdir()
    art_name = real_policy.combination_rules["total_demo__h1__district"].frozen_ml.artifact_filename
    meta_name = f"{Path(art_name).stem}.metadata.json"
    (corrupt_dir / art_name).write_bytes(b"tampered")
    (corrupt_dir / meta_name).write_text(
        (PROJECT_ROOT / "experiments/phase5/ml/artifacts" / meta_name).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    tampered_policy = replace(
        real_policy,
        evidence_sources=replace(real_policy.evidence_sources, ml_artifacts_dir=corrupt_dir),
    )
    res_corrupt = run_forecast_decision(
        ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist),
        policy=tampered_policy,
        verify_manifest_hash=False,
    )
    assert (res_corrupt.record.forecast_status, res_corrupt.record.abstention_reason_code, res_corrupt.record.predicted_value) == (
        "ABSTAINED",
        "ARTIFACT_HASH_MISMATCH",
        None,
    )


def test_engine_blocks_accidental_production_activation_and_surfaces_internal_errors(real_policy) -> None:
    elig_dist, _, _ = _pick_geographies(real_policy)
    hist = _make_causal_history("2025-11-25", n_obs=20)
    preds = _make_predictors(geography_level="district", geography_id=elig_dist)

    active_policy = replace(
        real_policy,
        metadata=replace(real_policy.metadata, is_production_active=True),
    )
    with pytest.raises(PolicyIntegrityError, match="is_production_active=False"):
        run_forecast_decision(
            ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist),
            policy=active_policy,
        )

    # Unexpected internal model failure must raise DecisionEngineError cleanly instead of masking as policy abstention
    class _BrokenPipeline:
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.array([np.nan], dtype=np.float64)

    from src.decision_layer import verify_and_load_combination_artifact

    real_art = verify_and_load_combination_artifact(
        real_policy,
        target_name="total_demo",
        forecast_horizon=1,
        geography_level="district",
    )
    broken_art = replace(real_art, pipeline=_BrokenPipeline())
    with pytest.raises(DecisionEngineError, match="non-finite prediction"):
        run_forecast_decision(
            ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist),
            policy=real_policy,
            preloaded_artifact=broken_art,
        )
