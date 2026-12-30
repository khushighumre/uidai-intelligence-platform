"""Focused unit tests for Phase 5.5.2 Batch C (input validation, eligibility gates & routing)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.decision_layer import (
    CONSERVATIVE_BASELINE_MODE,
    SHADOW_ML_MODE,
    ForecastRequest,
    RequestValidationError,
    VerifiedFrozenArtifact,
    evaluate_baseline_readiness,
    load_decision_policy,
    make_combination_key,
    route_forecast_request,
    validate_forecast_request,
)
from src.forecasting.ml_features import ML_ALL_PREDICTOR_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def real_policy():
    """Load real frozen Phase 5.5.1 policy bundle without modifying any official artifacts."""
    return load_decision_policy(project_root=PROJECT_ROOT)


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
        "origin_day_of_week": 0,
        "origin_is_weekend": 0,
        "target_day_of_week": 1,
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


def _make_causal_history(origin_date: str = "2025-11-25", n_obs: int = 20, *, value: float = 125.0) -> pd.Series:
    dates = pd.date_range(end=pd.Timestamp(origin_date), periods=n_obs, freq="D")
    return pd.Series([float(value)] * len(dates), index=dates, dtype=float)


def _dummy_verified_artifact(policy, *, target_name: str, horizon: int, geography_level: str) -> VerifiedFrozenArtifact:
    key = make_combination_key(target_name, horizon, geography_level)
    rule = policy.combination_rules[key]

    class _DummyModel:
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.full(len(X), 100.0, dtype=np.float64)

    return VerifiedFrozenArtifact(
        combination_key=key,
        config_id=rule.frozen_ml.config_id,
        model_family=rule.frozen_ml.model_family,
        training_cutoff_date=rule.frozen_ml.cutoff_date,
        artifact_filename=rule.frozen_ml.artifact_filename,
        artifact_sha256=rule.frozen_ml.artifact_sha256,
        metadata_sha256="0" * 64,
        predictor_columns=tuple(ML_ALL_PREDICTOR_COLUMNS),
        pipeline=_DummyModel(),
        metadata={"december_test_accessed": False},
        cutoff_ref={"validation_cutoff": rule.frozen_ml.cutoff_date},
    )


def _pick_geographies(policy) -> tuple[str, str, str]:
    elig_dist = next(e.geography_id for e in policy.eligibility_registry.values() if e.geography_level == "district" and e.cohort_eligible)
    excl_dist = next(e.geography_id for e in policy.eligibility_registry.values() if e.geography_level == "district" and not e.cohort_eligible)
    elig_state = next(e.geography_id for e in policy.eligibility_registry.values() if e.geography_level == "state" and e.cohort_eligible)
    return elig_dist, excl_dist, elig_state


def test_valid_requests_and_low_volume_provenance_without_proxies(real_policy) -> None:
    elig_dist, _, elig_state = _pick_geographies(real_policy)
    hist = _make_causal_history("2025-11-25", n_obs=18)

    # Without low-volume reference -> unavailable_not_verified, never invents proxy
    req_dist = ForecastRequest(
        geography_level="district",
        geography_id=elig_dist,
        target_name="total_demo",
        forecast_horizon=1,
        forecast_origin_date="2025-11-25",
        target_date="2025-11-26",
        predictors=_make_predictors(geography_level="district", geography_id=elig_dist),
        history_series=hist,
    )
    val = validate_forecast_request(req_dist, real_policy)
    assert val.eligible is True
    assert val.eligibility_status == "ELIGIBLE"
    assert val.abstention_reason_code is None
    assert val.predictors_validated is True
    assert val.target_fields_supplied is False
    assert val.low_volume_assessment.is_low_volume_geography_flag is False
    assert val.low_volume_assessment.low_volume_status_verified is False
    assert val.low_volume_assessment.provenance == "unavailable_not_evaluated"
    assert "low_volume_status_unavailable_not_verified" in val.limitations

    # Explicit pre-origin reference with provenance marks verified low-volume status cleanly
    req_state_low = ForecastRequest(
        geography_level="state",
        geography_id=elig_state,
        target_name="total_demo",
        forecast_horizon=1,
        forecast_origin_date="2025-11-25",
        predictors=_make_predictors(geography_level="state", geography_id=elig_state),
        history_series=hist,
        low_volume_reference_sum=250.0,
        low_volume_reference_source="pre_origin_trailing_28d_actual_sum",
    )
    val_low = validate_forecast_request(req_state_low, real_policy)
    assert val_low.eligible is True
    assert val_low.low_volume_assessment.is_low_volume_geography_flag is True
    assert val_low.low_volume_assessment.low_volume_status_verified is True
    assert "low_volume_status_unavailable_not_verified" not in val_low.limitations

    # Supplying reference sum without documented provenance must fail cleanly
    req_no_prov = ForecastRequest(
        geography_level="state",
        geography_id=elig_state,
        target_name="total_demo",
        forecast_horizon=1,
        forecast_origin_date="2025-11-25",
        predictors=_make_predictors(geography_level="state", geography_id=elig_state),
        history_series=hist,
        low_volume_reference_sum=250.0,
        low_volume_reference_source="",
    )
    with pytest.raises(RequestValidationError, match="provenance"):
        validate_forecast_request(req_no_prov, real_policy)


def test_request_context_date_alignment_and_malformed_dates(real_policy) -> None:
    elig_dist, _, _ = _pick_geographies(real_policy)
    preds = _make_predictors(geography_level="district", geography_id=elig_dist)

    with pytest.raises(RequestValidationError, match="forecast_origin_date"):
        validate_forecast_request(
            ForecastRequest("district", elig_dist, "total_demo", 1, "not-a-date", predictors=preds),
            real_policy,
        )

    with pytest.raises(RequestValidationError, match="alignment violation"):
        validate_forecast_request(
            ForecastRequest("district", elig_dist, "total_demo", 7, "2025-11-25", target_date="2025-11-26", predictors=preds),
            real_policy,
        )


def test_unsupported_scope_and_geography_cohort_gates(real_policy) -> None:
    elig_dist, excl_dist, _ = _pick_geographies(real_policy)
    preds = _make_predictors(geography_level="district", geography_id=elig_dist)
    hist = _make_causal_history()

    v_t = validate_forecast_request(
        ForecastRequest("district", elig_dist, "total_enroll", 1, "2025-11-25", predictors=preds, history_series=hist),
        real_policy,
    )
    assert (v_t.eligible, v_t.abstention_reason_code) == (False, "UNKNOWN_TARGET")

    for bad_h in (3, 1.5, True):
        v_h = validate_forecast_request(
            ForecastRequest("district", elig_dist, "total_demo", bad_h, "2025-11-25", predictors=preds, history_series=hist),
            real_policy,
        )
        assert (v_h.eligible, v_h.abstention_reason_code) == (False, "UNKNOWN_HORIZON")

    v_g = validate_forecast_request(
        ForecastRequest("pincode", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist),
        real_policy,
    )
    assert (v_g.eligible, v_g.abstention_reason_code) == (False, "UNKNOWN_GRAIN")

    v_unk = validate_forecast_request(
        ForecastRequest("district", "Nowhere | GhostDistrict", "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist),
        real_policy,
    )
    assert (v_unk.eligible, v_unk.abstention_reason_code) == (False, "UNKNOWN_GEOGRAPHY_ID")

    v_excl = validate_forecast_request(
        ForecastRequest("district", excl_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist),
        real_policy,
    )
    assert (v_excl.eligible, v_excl.eligibility_status, v_excl.abstention_reason_code) == (
        False,
        "INELIGIBLE_GEOGRAPHY_COHORT",
        "EXCLUDED_DISTRICT_COHORT",
    )


@pytest.mark.parametrize(
    ("obs_days", "expected_eligible", "expected_code"),
    [
        (13, False, "INSUFFICIENT_ORIGIN_HISTORY"),
        (14, True, None),
        (15, True, None),
    ],
)
def test_trailing_30d_history_boundary_13_14_15_days_uniform_including_national(
    real_policy,
    obs_days: int,
    expected_eligible: bool,
    expected_code: str | None,
) -> None:
    elig_dist, _, _ = _pick_geographies(real_policy)
    hist_with_future = pd.concat(
        [
            _make_causal_history("2025-11-25", n_obs=obs_days, value=0.0),
            # Future December points must NEVER count toward origin history gate
            pd.Series([500.0, 600.0], index=pd.to_datetime(["2025-12-01", "2025-12-02"])),
        ]
    )
    # Include an explicit NaN gap inside the 30d window so only observed zeros count
    hist_with_future.loc[pd.Timestamp("2025-10-28")] = np.nan

    for grain, gid in (("district", elig_dist), ("national", "ALL_INDIA")):
        preds = _make_predictors(geography_level=grain, geography_id=gid, origin_obs_30d=obs_days)
        val = validate_forecast_request(
            ForecastRequest(
                geography_level=grain,
                geography_id=gid,
                target_name="total_demo",
                forecast_horizon=1,
                forecast_origin_date="2025-11-25",
                predictors=preds,
                history_series=hist_with_future,
            ),
            real_policy,
        )
        assert val.eligible is expected_eligible
        assert val.abstention_reason_code == expected_code
        assert val.quality_summary.origin_obs_count_trailing_30d == obs_days
        assert val.quality_summary.zero_history_values_count_30d == obs_days


def test_predictor_schema_missing_forbidden_nan_vs_zero_and_infinity(real_policy) -> None:
    elig_dist, _, _ = _pick_geographies(real_policy)
    hist = _make_causal_history("2025-11-25", n_obs=16)

    # 1. Missing predictor column
    missing_preds = _make_predictors(geography_level="district", geography_id=elig_dist)
    missing_preds.pop("hist_at_t_minus_7")
    v_miss = validate_forecast_request(
        ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=missing_preds, history_series=hist),
        real_policy,
    )
    assert (v_miss.eligible, v_miss.abstention_reason_code) == (False, "MISSING_REQUIRED_FEATURES")

    # 2. Forbidden column rejected
    forb_preds = _make_predictors(geography_level="district", geography_id=elig_dist)
    forb_preds["origin_month"] = 11
    v_forb = validate_forecast_request(
        ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=forb_preds, history_series=hist),
        real_policy,
    )
    assert (v_forb.eligible, v_forb.abstention_reason_code) == (False, "FEATURE_SCHEMA_MISMATCH")

    # 3. Positive and negative infinity rejected
    for inf_val in (np.inf, -np.inf):
        inf_preds = _make_predictors(geography_level="district", geography_id=elig_dist)
        inf_preds["trailing_7d_mean"] = inf_val
        v_inf = validate_forecast_request(
            ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=inf_preds, history_series=hist),
            real_policy,
        )
        assert (v_inf.eligible, v_inf.abstention_reason_code) == (False, "NON_FINITE_FEATURE_VALUE")
        assert v_inf.quality_summary.input_has_nonfinite_values is True

    # 4. NaN lags preserved alongside genuine zero observations without coercion
    nan_preds = _make_predictors(geography_level="district", geography_id=elig_dist, lag7_value=None)
    nan_preds["hist_at_t"] = 0.0
    v_nan = validate_forecast_request(
        ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=nan_preds, history_series=hist),
        real_policy,
    )
    assert v_nan.eligible is True
    assert v_nan.predictor_frame is not None
    assert np.isnan(v_nan.predictor_frame["hist_at_t_minus_7"].iloc[0])
    assert float(v_nan.predictor_frame["hist_at_t"].iloc[0]) == 0.0
    assert v_nan.quality_summary.input_has_missing_lags is True

    # 5. Optional target integrity only enforced when target fields are supplied
    v_bad_target = validate_forecast_request(
        ForecastRequest(
            "district",
            elig_dist,
            "total_demo",
            1,
            "2025-11-25",
            predictors=_make_predictors(geography_level="district", geography_id=elig_dist),
            history_series=hist,
            target_observed=True,
            target_value=-5.0,
        ),
        real_policy,
    )
    assert (v_bad_target.eligible, v_bad_target.abstention_reason_code) == (
        False,
        "NEGATIVE_OR_INVALID_OBSERVED_TARGET",
    )


def test_deterministic_routing_across_ml_baseline_conditional_and_national(real_policy) -> None:
    elig_dist, _, elig_state = _pick_geographies(real_policy)
    hist = _make_causal_history("2025-11-25", n_obs=21)

    # A. ML_CANDIDATE -> verified frozen ML
    req_ml = ForecastRequest(
        "district",
        elig_dist,
        "total_demo",
        1,
        "2025-11-25",
        predictors=_make_predictors(geography_level="district", geography_id=elig_dist),
        history_series=hist,
    )
    val_ml = validate_forecast_request(req_ml, real_policy)
    dummy_ml = _dummy_verified_artifact(real_policy, target_name="total_demo", horizon=1, geography_level="district")
    dec_ml = route_forecast_request(req_ml, val_ml, real_policy, preloaded_artifact=dummy_ml)
    assert (dec_ml.forecast_status, dec_ml.routing_status, dec_ml.prediction_method) == (
        "GENERATED_ML",
        "ML_CANDIDATE",
        "ml",
    )
    assert dec_ml.selected_model_or_baseline == "random_forest__d10"
    assert dec_ml.is_shadow_evaluation is False

    # Determinism check
    assert dec_ml == route_forecast_request(req_ml, val_ml, real_policy, preloaded_artifact=dummy_ml)

    # B. BASELINE_PREFERRED -> frozen Phase 5.3.2 baseline
    req_bp = ForecastRequest(
        "state",
        elig_state,
        "total_bio",
        1,
        "2025-11-25",
        predictors=_make_predictors(geography_level="state", geography_id=elig_state),
        history_series=hist,
    )
    val_bp = validate_forecast_request(req_bp, real_policy)
    dec_bp = route_forecast_request(req_bp, val_bp, real_policy)
    assert (dec_bp.forecast_status, dec_bp.routing_status, dec_bp.prediction_method) == (
        "GENERATED_BASELINE",
        "BASELINE_PREFERRED",
        "baseline",
    )
    assert dec_bp.selected_model_or_baseline == "dow_median"

    # C. CONDITIONAL_CANDIDATE -> conservative baseline default vs explicit shadow_ml opt-in
    req_cond = ForecastRequest(
        "district",
        elig_dist,
        "total_bio",
        1,
        "2025-11-25",
        predictors=_make_predictors(geography_level="district", geography_id=elig_dist),
        history_series=hist,
    )
    val_cond = validate_forecast_request(req_cond, real_policy)
    dec_cons = route_forecast_request(req_cond, val_cond, real_policy, conditional_mode=CONSERVATIVE_BASELINE_MODE)
    assert (dec_cons.forecast_status, dec_cons.routing_status, dec_cons.prediction_method) == (
        "GENERATED_BASELINE",
        "CONDITIONAL_CANDIDATE",
        "baseline",
    )
    assert dec_cons.selected_model_or_baseline == "expanding_mean"
    assert dec_cons.is_shadow_evaluation is False

    dummy_cond = _dummy_verified_artifact(real_policy, target_name="total_bio", horizon=1, geography_level="district")
    dec_shadow = route_forecast_request(
        req_cond,
        val_cond,
        real_policy,
        conditional_mode=SHADOW_ML_MODE,
        preloaded_artifact=dummy_cond,
    )
    assert (dec_shadow.forecast_status, dec_shadow.routing_status, dec_shadow.prediction_method) == (
        "GENERATED_ML",
        "CONDITIONAL_CANDIDATE",
        "ml",
    )
    assert dec_shadow.selected_model_or_baseline == "xgb_hist__l2_d4"
    assert dec_shadow.is_shadow_evaluation is True
    assert "shadow_ml_evaluation_only_not_active_recommendation" in dec_shadow.known_limitations

    # D. National normal request -> BASELINE_PREFERRED; national ML override -> UNSUPPORTED_NATIONAL_ML
    req_nat = ForecastRequest(
        "national",
        "ALL_INDIA",
        "total_demo",
        1,
        "2025-11-25",
        predictors=_make_predictors(geography_level="national", geography_id="ALL_INDIA"),
        history_series=hist,
    )
    val_nat = validate_forecast_request(req_nat, real_policy)
    dec_nat = route_forecast_request(req_nat, val_nat, real_policy)
    assert (dec_nat.forecast_status, dec_nat.routing_status, dec_nat.prediction_method, dec_nat.selected_model_or_baseline) == (
        "GENERATED_BASELINE",
        "BASELINE_PREFERRED",
        "baseline",
        "dow_median",
    )

    req_nat_ml = ForecastRequest(
        "national",
        "ALL_INDIA",
        "total_demo",
        1,
        "2025-11-25",
        predictors=_make_predictors(geography_level="national", geography_id="ALL_INDIA"),
        history_series=hist,
        method_override="ml",
    )
    dec_nat_ml = route_forecast_request(req_nat_ml, validate_forecast_request(req_nat_ml, real_policy), real_policy)
    assert (dec_nat_ml.forecast_status, dec_nat_ml.abstention_reason_code) == ("ABSTAINED", "UNSUPPORTED_NATIONAL_ML")


def test_unsupported_overrides_and_baseline_specific_history_and_lag_gates(real_policy) -> None:
    elig_dist, _, elig_state = _pick_geographies(real_policy)
    hist = _make_causal_history("2025-11-25", n_obs=20)

    # Unsupported model override never silently swaps model
    req_bad_override = ForecastRequest(
        "district",
        elig_dist,
        "total_demo",
        1,
        "2025-11-25",
        predictors=_make_predictors(geography_level="district", geography_id=elig_dist),
        history_series=hist,
        requested_model_or_baseline="random_forest__d14",
    )
    dec_bad = route_forecast_request(req_bad_override, validate_forecast_request(req_bad_override, real_policy), real_policy)
    assert (dec_bad.forecast_status, dec_bad.abstention_reason_code) == ("ABSTAINED", "UNSUPPORTED_MODEL_CONFIG")

    # Passes 14/30d origin gate (14 weekday obs), but fails dow_median same-weekday requirement (target_date=2025-11-22 Saturday)
    weekday_dates = [d for d in pd.date_range("2025-10-25", "2025-11-21", freq="D") if d.dayofweek < 5][:14]
    weekday_hist = pd.Series([100.0] * len(weekday_dates), index=weekday_dates)
    req_dow_miss = ForecastRequest(
        "state",
        elig_state,
        "total_bio",
        1,
        "2025-11-21",
        target_date="2025-11-22",
        predictors=_make_predictors(geography_level="state", geography_id=elig_state, origin_obs_30d=14),
        history_series=weekday_hist,
    )
    val_dow = validate_forecast_request(req_dow_miss, real_policy)
    assert val_dow.eligible is True
    dec_dow = route_forecast_request(req_dow_miss, val_dow, real_policy)
    assert (dec_dow.forecast_status, dec_dow.eligibility_status, dec_dow.abstention_reason_code) == (
        "ABSTAINED",
        "INELIGIBLE_INSUFFICIENT_HISTORY",
        "INSUFFICIENT_BASELINE_HISTORY",
    )

    # Seasonal lag-7 abstention triggers ONLY for seasonal_naive_lag7, never for expanding_mean
    lag_gap_dates = [pd.Timestamp("2025-11-18")]  # Missing 2025-11-19 for target_date=2025-11-26
    hist_missing_lag7 = pd.Series([150.0], index=lag_gap_dates)
    pred_lag7, st_lag7, code_lag7, _ = evaluate_baseline_readiness(
        baseline_name="seasonal_naive_lag7",
        history_series=hist_missing_lag7,
        forecast_origin_date=pd.Timestamp("2025-11-25"),
        forecast_horizon=1,
        target_name="total_demo",
        geography_id=elig_dist,
    )
    assert (pred_lag7, st_lag7, code_lag7) == (
        None,
        "INELIGIBLE_UNAVAILABLE_TARGET_OR_PREDICTION",
        "UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION",
    )

    pred_exp, st_exp, code_exp, _ = evaluate_baseline_readiness(
        baseline_name="expanding_mean",
        history_series=hist_missing_lag7,
        forecast_origin_date=pd.Timestamp("2025-11-25"),
        forecast_horizon=1,
        target_name="total_demo",
        geography_id=elig_dist,
    )
    assert pred_exp is not None and pred_exp.status == "ok"
    assert (st_exp, code_exp) == (None, None)


def test_all_sixteen_policy_abstention_codes_reachable(real_policy, tmp_path: Path) -> None:
    """Verify every one of the 16 approved abstention codes is emitted without gaps."""
    elig_dist, excl_dist, elig_state = _pick_geographies(real_policy)
    hist_ok = _make_causal_history("2025-11-25", n_obs=20)
    preds_dist = _make_predictors(geography_level="district", geography_id=elig_dist)

    observed_codes: set[str] = set()

    # 1-3: scope codes
    for req in (
        ForecastRequest("district", elig_dist, "bad_target", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok),
        ForecastRequest("district", elig_dist, "total_demo", 5, "2025-11-25", predictors=preds_dist, history_series=hist_ok),
        ForecastRequest("region", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok),
    ):
        observed_codes.add(validate_forecast_request(req, real_policy).abstention_reason_code or "")

    # 4: UNSUPPORTED_NATIONAL_ML
    req_nat_ml = ForecastRequest(
        "national",
        "ALL_INDIA",
        "total_demo",
        1,
        "2025-11-25",
        predictors=_make_predictors(geography_level="national", geography_id="ALL_INDIA"),
        history_series=hist_ok,
        method_override="ml",
    )
    observed_codes.add(
        route_forecast_request(req_nat_ml, validate_forecast_request(req_nat_ml, real_policy), real_policy).abstention_reason_code or ""
    )

    # 5-6: geography codes
    for req in (
        ForecastRequest("district", "NoSuch | Geo", "total_demo", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok),
        ForecastRequest("district", excl_dist, "total_demo", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok),
    ):
        observed_codes.add(validate_forecast_request(req, real_policy).abstention_reason_code or "")

    # 7: INSUFFICIENT_ORIGIN_HISTORY
    observed_codes.add(
        validate_forecast_request(
            ForecastRequest(
                "district",
                elig_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=_make_predictors(geography_level="district", geography_id=elig_dist, origin_obs_30d=10),
                history_series=_make_causal_history("2025-11-25", n_obs=10),
            ),
            real_policy,
        ).abstention_reason_code
        or ""
    )

    # 8: INSUFFICIENT_BASELINE_HISTORY
    observed_codes.add(evaluate_baseline_readiness(
        baseline_name="expanding_mean",
        history_series=pd.Series(dtype=float),
        forecast_origin_date=pd.Timestamp("2025-11-25"),
        forecast_horizon=1,
        target_name="total_bio",
        geography_id=elig_state,
    )[2] or "")

    # 9: MISSING_REQUIRED_FEATURES
    observed_codes.add(
        validate_forecast_request(
            ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=None, history_series=hist_ok),
            real_policy,
        ).abstention_reason_code
        or ""
    )

    # 10: UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION
    observed_codes.add(evaluate_baseline_readiness(
        baseline_name="seasonal_naive_lag7",
        history_series=pd.Series([10.0], index=pd.to_datetime(["2025-11-25"])),
        forecast_origin_date=pd.Timestamp("2025-11-25"),
        forecast_horizon=1,
        target_name="total_demo",
        geography_id=elig_dist,
    )[2] or "")

    # 11-12: NON_FINITE_FEATURE_VALUE & NEGATIVE_OR_INVALID_OBSERVED_TARGET
    inf_p = dict(preds_dist, hist_at_t=np.inf)
    observed_codes.add(
        validate_forecast_request(
            ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=inf_p, history_series=hist_ok),
            real_policy,
        ).abstention_reason_code
        or ""
    )
    observed_codes.add(
        validate_forecast_request(
            ForecastRequest(
                "district",
                elig_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=preds_dist,
                history_series=hist_ok,
                target_observed=True,
                target_value=-1.0,
            ),
            real_policy,
        ).abstention_reason_code
        or ""
    )

    # 13-14: MISSING_MODEL_ARTIFACT & ARTIFACT_HASH_MISMATCH via missing/tampered artifact directory copy
    missing_dir = tmp_path / "empty_artifacts"
    missing_dir.mkdir(parents=True, exist_ok=True)
    policy_missing_art = replace(
        real_policy,
        evidence_sources=replace(real_policy.evidence_sources, ml_artifacts_dir=missing_dir),
    )
    req_ok_ml = ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok)
    val_ok_ml = validate_forecast_request(req_ok_ml, policy_missing_art)
    observed_codes.add(
        route_forecast_request(req_ok_ml, val_ok_ml, policy_missing_art, verify_manifest_hash=False).abstention_reason_code or ""
    )

    corrupt_dir = tmp_path / "corrupt_artifacts"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    art_name = real_policy.combination_rules["total_demo__h1__district"].frozen_ml.artifact_filename
    meta_name = f"{Path(art_name).stem}.metadata.json"
    (corrupt_dir / art_name).write_bytes(b"corrupted-model-bytes")
    (corrupt_dir / meta_name).write_text(
        (PROJECT_ROOT / "experiments/phase5/ml/artifacts" / meta_name).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    policy_corrupt_art = replace(
        real_policy,
        evidence_sources=replace(real_policy.evidence_sources, ml_artifacts_dir=corrupt_dir),
    )
    observed_codes.add(
        route_forecast_request(req_ok_ml, val_ok_ml, policy_corrupt_art, verify_manifest_hash=False).abstention_reason_code or ""
    )

    # 15: UNSUPPORTED_MODEL_CONFIG
    req_bad_cfg = ForecastRequest(
        "district",
        elig_dist,
        "total_demo",
        1,
        "2025-11-25",
        predictors=preds_dist,
        history_series=hist_ok,
        requested_model_or_baseline="ridge_raw__a10",
    )
    observed_codes.add(
        route_forecast_request(req_bad_cfg, validate_forecast_request(req_bad_cfg, real_policy), real_policy).abstention_reason_code or ""
    )

    # 16: FEATURE_SCHEMA_MISMATCH
    bad_schema_preds = dict(preds_dist, total_operations=999.0)
    observed_codes.add(
        validate_forecast_request(
            ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=bad_schema_preds, history_series=hist_ok),
            real_policy,
        ).abstention_reason_code
        or ""
    )

    assert observed_codes == set(real_policy.abstention_reason_codes.keys())
