"""End-to-end integrated validation tests for Phase 5.5.2 Decision Layer (Batch E).

Exercises the complete pipeline:
Request -> Input Validation -> Eligibility -> Routing -> Artifact Verification -> Execution -> Output Contract
using only approved non-December synthetic fixtures while verifying real frozen manifests and artifacts.
"""

from __future__ import annotations

import hashlib
import json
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
    ForecastDecisionEngine,
    ForecastRequest,
    FrozenBaselineReference,
    PolicyIntegrityError,
    RequestValidationError,
    load_decision_policy,
    run_forecast_decision,
    validate_forecast_output_record,
    validate_forecast_request,
    verify_all_frozen_artifacts,
)
from src.forecasting.ml_features import ML_ALL_PREDICTOR_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def policy():
    return load_decision_policy(project_root=PROJECT_ROOT)


def _pick_geographies(policy_bundle) -> tuple[str, str, str]:
    elig_dist = next(e.geography_id for e in policy_bundle.eligibility_registry.values() if e.geography_level == "district" and e.cohort_eligible)
    excl_dist = next(e.geography_id for e in policy_bundle.eligibility_registry.values() if e.geography_level == "district" and not e.cohort_eligible)
    elig_state = next(e.geography_id for e in policy_bundle.eligibility_registry.values() if e.geography_level == "state" and e.cohort_eligible)
    return elig_dist, excl_dist, elig_state


def _make_predictors(
    *,
    geography_level: str,
    geography_id: str,
    origin_obs_30d: int = 20,
    lag7_value: float | None = 120.0,
    hist_t_value: float | None = 150.0,
) -> dict[str, Any]:
    parent_state = "ALL_INDIA" if geography_level == "national" else geography_id.split(" | ")[0]
    return {
        "hist_at_t": np.nan if hist_t_value is None else float(hist_t_value),
        "hist_at_t_minus_1": 140.0,
        "hist_at_t_minus_7": np.nan if lag7_value is None else float(lag7_value),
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
        "hist_at_t_is_observed": 0 if hist_t_value is None else 1,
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


# ==============================================================================
# A. End-to-End Forecasting Across All 12 Official Routing Matrix Combinations
# ==============================================================================


def test_end_to_end_all_eight_district_state_and_four_national_routes(policy) -> None:
    elig_dist, _, elig_state = _pick_geographies(policy)
    hist = _make_causal_history("2025-11-25", n_obs=22, value=250.0)
    engine = ForecastDecisionEngine(policy=policy)

    expected_active = {
        ("district", "total_demo", 1): ("GENERATED_ML", "ML_CANDIDATE", "ml", "random_forest__d10", "2025-11-23"),
        ("state", "total_demo", 1): ("GENERATED_ML", "ML_CANDIDATE", "ml", "xgb_hist__l2_d4", "2025-11-23"),
        ("district", "total_bio", 1): ("GENERATED_BASELINE", "CONDITIONAL_CANDIDATE", "baseline", "expanding_mean", "2025-11-25"),
        ("state", "total_demo", 7): ("GENERATED_BASELINE", "CONDITIONAL_CANDIDATE", "baseline", "expanding_mean", "2025-11-25"),
        ("state", "total_bio", 1): ("GENERATED_BASELINE", "BASELINE_PREFERRED", "baseline", "dow_median", "2025-11-25"),
        ("district", "total_bio", 7): ("GENERATED_BASELINE", "BASELINE_PREFERRED", "baseline", "dow_median", "2025-11-25"),
        ("state", "total_bio", 7): ("GENERATED_BASELINE", "BASELINE_PREFERRED", "baseline", "dow_median", "2025-11-25"),
        ("district", "total_demo", 7): ("GENERATED_BASELINE", "BASELINE_PREFERRED", "baseline", "expanding_mean", "2025-11-25"),
        ("national", "total_bio", 1): ("GENERATED_BASELINE", "BASELINE_PREFERRED", "baseline", "expanding_mean", "2025-11-25"),
        ("national", "total_bio", 7): ("GENERATED_BASELINE", "BASELINE_PREFERRED", "baseline", "last_observation", "2025-11-25"),
        ("national", "total_demo", 1): ("GENERATED_BASELINE", "BASELINE_PREFERRED", "baseline", "dow_median", "2025-11-25"),
        ("national", "total_demo", 7): ("GENERATED_BASELINE", "BASELINE_PREFERRED", "baseline", "expanding_median", "2025-11-25"),
    }

    for (grain, target, horizon), (exp_status, exp_route, exp_method, exp_model, exp_cutoff) in expected_active.items():
        gid = elig_dist if grain == "district" else (elig_state if grain == "state" else "ALL_INDIA")
        req = ForecastRequest(
            geography_level=grain,
            geography_id=gid,
            target_name=target,
            forecast_horizon=horizon,
            forecast_origin_date="2025-11-25",
            predictors=_make_predictors(geography_level=grain, geography_id=gid),
            history_series=hist,
        )
        res1 = engine.decide(req)
        res2 = engine.decide(req)

        # Deterministic repeated execution & contract fields (all fields exact; float ML sum within IEEE-754 ULP tolerance)
        d1 = res1.record.to_dict()
        d2 = res2.record.to_dict()
        p1 = d1.pop("predicted_value")
        p2 = d2.pop("predicted_value")
        assert d1 == d2
        assert p1 == pytest.approx(p2, rel=1e-12, abs=1e-12)
        if exp_method == "baseline":
            assert res1.record == res2.record
            assert res1.explanation == res2.explanation
        assert tuple(res1.record.to_dict().keys()) == CANONICAL_OUTPUT_FIELDS
        assert res1.policy_is_production_active is False
        assert res1.is_shadow_evaluation is False

        rec = res1.record
        assert (rec.forecast_status, rec.routing_status, rec.prediction_method, rec.selected_model_or_baseline, rec.training_cutoff_date) == (
            exp_status,
            exp_route,
            exp_method,
            exp_model,
            exp_cutoff,
        )
        assert rec.predicted_value is not None and rec.predicted_value >= 0.0
        assert rec.uncertainty_status == UNCERTAINTY_UNAVAILABLE_ENUM
        assert rec.prediction_interval_lower is None and rec.prediction_interval_upper is None


def test_end_to_end_conditional_conservative_vs_shadow_ml(policy) -> None:
    elig_dist, _, elig_state = _pick_geographies(policy)
    hist = _make_causal_history("2025-11-25", n_obs=22, value=300.0)
    engine = ForecastDecisionEngine(policy=policy)

    for grain, gid, target, horizon, shadow_model in (
        ("district", elig_dist, "total_bio", 1, "xgb_hist__l2_d4"),
        ("state", elig_state, "total_demo", 7, "random_forest__d14"),
    ):
        req = ForecastRequest(
            geography_level=grain,
            geography_id=gid,
            target_name=target,
            forecast_horizon=horizon,
            forecast_origin_date="2025-11-25",
            predictors=_make_predictors(geography_level=grain, geography_id=gid),
            history_series=hist,
        )
        cons = engine.decide(req, conditional_mode=CONSERVATIVE_BASELINE_MODE)
        assert cons.record.forecast_status == "GENERATED_BASELINE"
        assert cons.record.routing_status == "CONDITIONAL_CANDIDATE"
        assert cons.record.selected_model_or_baseline == "expanding_mean"
        assert cons.is_shadow_evaluation is False

        shadow = engine.decide(req, conditional_mode=SHADOW_ML_MODE)
        assert shadow.record.forecast_status == "GENERATED_ML"
        assert shadow.record.routing_status == "CONDITIONAL_CANDIDATE"
        assert shadow.record.selected_model_or_baseline == shadow_model
        assert shadow.is_shadow_evaluation is True
        assert shadow.record.is_shadow_evaluation is True
        assert SHADOW_EVAL_LIMITATION_TAG in shadow.record.known_limitations
        assert "SHADOW EVALUATION ONLY" in shadow.explanation


# ==============================================================================
# B. All 16 Abstention Reason Codes Verified End-to-End Through Decision Engine
# ==============================================================================


def test_end_to_end_all_sixteen_abstention_codes_through_engine(policy, tmp_path: Path) -> None:
    elig_dist, excl_dist, elig_state = _pick_geographies(policy)
    hist_ok = _make_causal_history("2025-11-25", n_obs=20)
    preds_dist = _make_predictors(geography_level="district", geography_id=elig_dist)
    engine = ForecastDecisionEngine(policy=policy)

    emitted_codes: set[str] = set()

    def _expect_abstain(res, expected_code: str) -> None:
        validated = validate_forecast_output_record(res.record, policy=policy)
        assert validated.forecast_status == "ABSTAINED"
        assert validated.predicted_value is None
        assert validated.eligibility_status != "ELIGIBLE"
        assert validated.abstention_reason_code == expected_code
        assert validated.prediction_method == "none"
        assert validated.selected_model_or_baseline is None
        assert validated.model_artifact_version is None
        assert validated.artifact_sha256 is None
        assert validated.uncertainty_status == UNCERTAINTY_UNAVAILABLE_ENUM
        assert validated.prediction_interval_lower is None and validated.prediction_interval_upper is None
        emitted_codes.add(expected_code)

    # 1. UNKNOWN_TARGET
    _expect_abstain(
        engine.decide(ForecastRequest("district", elig_dist, "total_enroll", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok)),
        "UNKNOWN_TARGET",
    )
    # 2. UNKNOWN_HORIZON (integer outside {1, 7})
    _expect_abstain(
        engine.decide(ForecastRequest("district", elig_dist, "total_demo", 3, "2025-11-25", predictors=preds_dist, history_series=hist_ok)),
        "UNKNOWN_HORIZON",
    )
    # 3. UNKNOWN_GRAIN
    _expect_abstain(
        engine.decide(ForecastRequest("pincode", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok)),
        "UNKNOWN_GRAIN",
    )
    # 4. UNSUPPORTED_NATIONAL_ML
    _expect_abstain(
        engine.decide(
            ForecastRequest(
                "national",
                "ALL_INDIA",
                "total_demo",
                1,
                "2025-11-25",
                predictors=_make_predictors(geography_level="national", geography_id="ALL_INDIA"),
                history_series=hist_ok,
                method_override="ml",
            )
        ),
        "UNSUPPORTED_NATIONAL_ML",
    )
    # 5. UNKNOWN_GEOGRAPHY_ID
    _expect_abstain(
        engine.decide(ForecastRequest("district", "Nowhere | NonExistent", "total_demo", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok)),
        "UNKNOWN_GEOGRAPHY_ID",
    )
    # 6. EXCLUDED_DISTRICT_COHORT
    _expect_abstain(
        engine.decide(
            ForecastRequest(
                "district",
                excl_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=_make_predictors(geography_level="district", geography_id=excl_dist),
                history_series=hist_ok,
            )
        ),
        "EXCLUDED_DISTRICT_COHORT",
    )
    # 7. INSUFFICIENT_ORIGIN_HISTORY
    _expect_abstain(
        engine.decide(
            ForecastRequest(
                "district",
                elig_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=_make_predictors(geography_level="district", geography_id=elig_dist, origin_obs_30d=13),
                history_series=_make_causal_history("2025-11-25", n_obs=13),
            )
        ),
        "INSUFFICIENT_ORIGIN_HISTORY",
    )
    # 8. INSUFFICIENT_BASELINE_HISTORY (14 weekday obs passes 14/30d gate, lacks Saturday match for dow_median)
    weekday_dates = [d for d in pd.date_range("2025-10-25", "2025-11-21", freq="D") if d.dayofweek < 5][:14]
    weekday_hist = pd.Series([120.0] * len(weekday_dates), index=weekday_dates)
    _expect_abstain(
        engine.decide(
            ForecastRequest(
                "state",
                elig_state,
                "total_bio",
                1,
                "2025-11-21",
                target_date="2025-11-22",
                predictors=_make_predictors(geography_level="state", geography_id=elig_state, origin_obs_30d=14),
                history_series=weekday_hist,
            )
        ),
        "INSUFFICIENT_BASELINE_HISTORY",
    )
    # 9. MISSING_REQUIRED_FEATURES
    _expect_abstain(
        engine.decide(ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=None, history_series=hist_ok)),
        "MISSING_REQUIRED_FEATURES",
    )
    # 10. UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION (in-memory test policy copy routing to lag-7 baseline)
    lag_rules = dict(policy.combination_rules)
    lag_rules["total_bio__h1__state"] = replace(
        lag_rules["total_bio__h1__state"],
        frozen_baseline=FrozenBaselineReference("seasonal_naive_lag7"),
    )
    lag_policy = replace(policy, combination_rules=lag_rules)
    # 14 observed days inside trailing 30d window ending 2025-11-25, but 2025-11-19 (= target 2025-11-26 - 7d) is missing!
    dates_without_nov19 = [d for d in pd.date_range("2025-11-05", "2025-11-25", freq="D") if d != pd.Timestamp("2025-11-19")][-14:]
    hist_missing_lag7 = pd.Series([180.0] * len(dates_without_nov19), index=dates_without_nov19)
    _expect_abstain(
        run_forecast_decision(
            ForecastRequest(
                "state",
                elig_state,
                "total_bio",
                1,
                "2025-11-25",
                predictors=_make_predictors(geography_level="state", geography_id=elig_state, origin_obs_30d=14, lag7_value=None),
                history_series=hist_missing_lag7,
            ),
            policy=lag_policy,
        ),
        "UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION",
    )
    # 11. NON_FINITE_FEATURE_VALUE
    _expect_abstain(
        engine.decide(
            ForecastRequest(
                "district",
                elig_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=dict(preds_dist, trailing_7d_mean=np.inf),
                history_series=hist_ok,
            )
        ),
        "NON_FINITE_FEATURE_VALUE",
    )
    # 12. NEGATIVE_OR_INVALID_OBSERVED_TARGET
    _expect_abstain(
        engine.decide(
            ForecastRequest(
                "district",
                elig_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=preds_dist,
                history_series=hist_ok,
                target_observed=True,
                target_value=-10.0,
            )
        ),
        "NEGATIVE_OR_INVALID_OBSERVED_TARGET",
    )
    # 13. MISSING_MODEL_ARTIFACT
    empty_dir = tmp_path / "empty_arts"
    empty_dir.mkdir(exist_ok=True)
    missing_art_policy = replace(policy, evidence_sources=replace(policy.evidence_sources, ml_artifacts_dir=empty_dir))
    _expect_abstain(
        run_forecast_decision(
            ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok),
            policy=missing_art_policy,
            verify_manifest_hash=False,
        ),
        "MISSING_MODEL_ARTIFACT",
    )
    # 14. ARTIFACT_HASH_MISMATCH
    corrupt_dir = tmp_path / "corrupt_arts"
    corrupt_dir.mkdir(exist_ok=True)
    art_name = policy.combination_rules["total_demo__h1__district"].frozen_ml.artifact_filename
    meta_name = f"{Path(art_name).stem}.metadata.json"
    (corrupt_dir / art_name).write_bytes(b"corrupted-artifact")
    (corrupt_dir / meta_name).write_text(
        (PROJECT_ROOT / "experiments/phase5/ml/artifacts" / meta_name).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    corrupt_art_policy = replace(policy, evidence_sources=replace(policy.evidence_sources, ml_artifacts_dir=corrupt_dir))
    _expect_abstain(
        run_forecast_decision(
            ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds_dist, history_series=hist_ok),
            policy=corrupt_art_policy,
            verify_manifest_hash=False,
        ),
        "ARTIFACT_HASH_MISMATCH",
    )
    # 15. UNSUPPORTED_MODEL_CONFIG
    _expect_abstain(
        engine.decide(
            ForecastRequest(
                "district",
                elig_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=preds_dist,
                history_series=hist_ok,
                requested_model_or_baseline="ridge_raw__a10",
            )
        ),
        "UNSUPPORTED_MODEL_CONFIG",
    )
    # 16. FEATURE_SCHEMA_MISMATCH
    _expect_abstain(
        engine.decide(
            ForecastRequest(
                "district",
                elig_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=dict(preds_dist, origin_month=11),
                history_series=hist_ok,
            )
        ),
        "FEATURE_SCHEMA_MISMATCH",
    )

    assert emitted_codes == set(policy.abstention_reason_codes.keys())


# ==============================================================================
# C & D. Integrity, Security & Zero Future/December Influence
# ==============================================================================


def test_future_observations_never_influence_causal_decisions(policy) -> None:
    elig_dist, _, _ = _pick_geographies(policy)
    engine = ForecastDecisionEngine(policy=policy)

    # 13 pre-origin observations ending 2025-11-25 -> must abstain with INSUFFICIENT_ORIGIN_HISTORY
    hist_only_past = _make_causal_history("2025-11-25", n_obs=13, value=180.0)
    # Add post-origin November + December values that would push count >= 14 if leaked
    future_dates = pd.date_range("2025-11-26", "2025-12-10", freq="D")
    hist_with_future = pd.concat([hist_only_past, pd.Series([9999.0] * len(future_dates), index=future_dates)])

    preds = _make_predictors(geography_level="district", geography_id=elig_dist, origin_obs_30d=13)
    res_past = engine.decide(ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist_only_past))
    res_future = engine.decide(ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist_with_future))

    assert res_past.record == res_future.record
    assert res_future.record.forecast_status == "ABSTAINED"
    assert res_future.record.abstention_reason_code == "INSUFFICIENT_ORIGIN_HISTORY"

    # Also for an eligible baseline request, future observations cannot change predicted_value
    hist14 = _make_causal_history("2025-11-25", n_obs=14, value=250.0)
    hist14_with_dec = pd.concat([hist14, pd.Series([999999.0] * len(future_dates), index=future_dates)])
    req_base = ForecastRequest("district", elig_dist, "total_demo", 7, "2025-11-25", predictors=_make_predictors(geography_level="district", geography_id=elig_dist, origin_obs_30d=14), history_series=hist14)
    req_dec = replace(req_base, history_series=hist14_with_dec)
    assert engine.decide(req_base).record == engine.decide(req_dec).record


def test_no_silent_substitution_no_production_activation_and_frozen_artifacts_intact(policy) -> None:
    elig_dist, _, _ = _pick_geographies(policy)
    assert policy.metadata.status == "proposed_design_only"
    assert policy.metadata.is_production_active is False

    # All 8 artifacts verify cleanly
    verified = verify_all_frozen_artifacts(policy)
    assert len(verified) == 8
    assert all(len(a.predictor_columns) == 26 and a.predictor_columns == tuple(ML_ALL_PREDICTOR_COLUMNS) for a in verified.values())

    # Attempting to pass a production-activated policy copy is rejected cleanly
    active_copy = replace(policy, metadata=replace(policy.metadata, is_production_active=True))
    with pytest.raises(PolicyIntegrityError, match="is_production_active=False"):
        run_forecast_decision(
            ForecastRequest(
                "district",
                elig_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=_make_predictors(geography_level="district", geography_id=elig_dist),
                history_series=_make_causal_history(),
            ),
            policy=active_copy,
        )


# ==============================================================================
# E. Explicit Boundary & Malformed Edge Cases
# ==============================================================================


def test_edge_cases_malformed_horizons_dates_zeros_nans_infinity_and_provenance(policy) -> None:
    elig_dist, _, elig_state = _pick_geographies(policy)
    hist_ok = _make_causal_history("2025-11-25", n_obs=16, value=0.0)
    preds = _make_predictors(geography_level="district", geography_id=elig_dist, lag7_value=None, hist_t_value=0.0)
    engine = ForecastDecisionEngine(policy=policy)

    # 1. Non-integer / missing / boolean horizons: validator reports UNKNOWN_HORIZON; engine rejects non-fabricable contract schema
    for bad_h in (None, 1.5, True):
        req_bad_h = ForecastRequest("district", elig_dist, "total_demo", bad_h, "2025-11-25", predictors=preds, history_series=hist_ok)
        val = validate_forecast_request(req_bad_h, policy)
        assert (val.eligible, val.abstention_reason_code) == (False, "UNKNOWN_HORIZON")
        with pytest.raises(RequestValidationError, match="integer forecast_horizon"):
            engine.decide(req_bad_h)

    # 2. Invalid origin date and misaligned target date raise RequestValidationError cleanly
    with pytest.raises(RequestValidationError, match="forecast_origin_date"):
        engine.decide(ForecastRequest("district", elig_dist, "total_demo", 1, "2025-99-99", predictors=preds, history_series=hist_ok))

    with pytest.raises(RequestValidationError, match="alignment violation"):
        engine.decide(
            ForecastRequest("district", elig_dist, "total_demo", 7, "2025-11-25", target_date="2025-11-26", predictors=preds, history_series=hist_ok)
        )

    # 3. Genuine zeros + NaN lags remain valid and distinct without coercion
    res_zero_nan = engine.decide(
        ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist_ok)
    )
    assert res_zero_nan.record.forecast_status == "GENERATED_ML"
    assert res_zero_nan.record.input_data_quality_indicators.zero_history_values_count_30d == 16
    assert res_zero_nan.record.input_data_quality_indicators.input_has_missing_lags is True

    # 4. Negative & positive infinity fail cleanly with NON_FINITE_FEATURE_VALUE
    for bad_val in (np.inf, -np.inf):
        res_inf = engine.decide(
            ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=dict(preds, hist_at_t=bad_val), history_series=hist_ok)
        )
        assert (res_inf.record.forecast_status, res_inf.record.abstention_reason_code) == (
            "ABSTAINED",
            "NON_FINITE_FEATURE_VALUE",
        )

    # 5. Missing single predictor column -> MISSING_REQUIRED_FEATURES
    miss_preds = dict(preds)
    miss_preds.pop("trailing_14d_mean")
    res_miss = engine.decide(
        ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=miss_preds, history_series=hist_ok)
    )
    assert (res_miss.record.forecast_status, res_miss.record.abstention_reason_code) == (
        "ABSTAINED",
        "MISSING_REQUIRED_FEATURES",
    )

    # 6. Missing low-volume provenance -> unavailable_not_verified; reference without provenance -> RequestValidationError
    res_unver = engine.decide(
        ForecastRequest("district", elig_dist, "total_demo", 1, "2025-11-25", predictors=preds, history_series=hist_ok)
    )
    assert res_unver.record.input_data_quality_indicators.low_volume_status_verified is False
    assert "low_volume_status_unavailable_not_verified" in res_unver.record.known_limitations

    with pytest.raises(RequestValidationError, match="provenance"):
        engine.decide(
            ForecastRequest(
                "district",
                elig_dist,
                "total_demo",
                1,
                "2025-11-25",
                predictors=preds,
                history_series=hist_ok,
                low_volume_reference_sum=100.0,
            )
        )

    # 7. Empty baseline history triggers INSUFFICIENT_ORIGIN_HISTORY upfront via engine
    res_empty_hist = engine.decide(
        ForecastRequest(
            "state",
            elig_state,
            "total_bio",
            1,
            "2025-11-25",
            predictors=_make_predictors(geography_level="state", geography_id=elig_state, origin_obs_30d=0),
            history_series=pd.Series(dtype=float),
        )
    )
    assert (res_empty_hist.record.forecast_status, res_empty_hist.record.abstention_reason_code) == (
        "ABSTAINED",
        "INSUFFICIENT_ORIGIN_HISTORY",
    )
