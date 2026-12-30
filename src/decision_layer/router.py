"""Deterministic policy routing, baseline readiness, and abstention resolution (Phase 5.5.2 Batch C).

Implements Phase 5.5.1 routing across `ML_CANDIDATE`, `BASELINE_PREFERRED`,
`CONDITIONAL_CANDIDATE` (conservative baseline default vs explicit `shadow_ml` opt-in),
`national` baseline-only guardrails, and explicit-override protection without silent substitution.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.decision_layer.artifact_verifier import VerifiedFrozenArtifact, try_verify_combination_artifact
from src.decision_layer.input_validator import ForecastRequest, InputValidationResult
from src.decision_layer.policy_loader import (
    ALLOWED_CONDITIONAL_MODES,
    BASELINE_ONLY_GRAIN,
    CONSERVATIVE_BASELINE_MODE,
    SHADOW_ML_MODE,
    DecisionPolicyBundle,
    make_combination_key,
)
from src.forecasting.baselines import (
    BaseBaseline,
    BaselinePrediction,
    DayOfWeekMedianBaseline,
    ExpandingMeanBaseline,
    ExpandingMedianBaseline,
    LastObservationBaseline,
    SeasonalNaiveLag7Baseline,
)

_BASELINE_CONSTRUCTORS: dict[str, type[BaseBaseline]] = {
    "last_observation": LastObservationBaseline,
    "expanding_mean": ExpandingMeanBaseline,
    "expanding_median": ExpandingMedianBaseline,
    "dow_median": DayOfWeekMedianBaseline,
    "seasonal_naive_lag7": SeasonalNaiveLag7Baseline,
}

# Only lag-dependent baselines may trigger UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION
_LAG_REQUIRED_BASELINES: frozenset[str] = frozenset({"seasonal_naive_lag7"})


@dataclass(frozen=True)
class RoutingDecision:
    """Complete deterministic routing decision (ready for Batch 5.5.2D contract assembly)."""

    forecast_status: str  # GENERATED_ML | GENERATED_BASELINE | ABSTAINED
    eligibility_status: str
    abstention_reason_code: str | None
    routing_status: str  # ML_CANDIDATE | BASELINE_PREFERRED | CONDITIONAL_CANDIDATE | INSUFFICIENT_EVIDENCE
    prediction_method: str  # ml | baseline | none
    selected_model_or_baseline: str | None
    is_shadow_evaluation: bool
    conditional_mode: str
    training_cutoff_date: str | None
    verified_artifact: VerifiedFrozenArtifact | None
    baseline_prediction: BaselinePrediction | None
    detail: str
    known_limitations: tuple[str, ...]


def get_baseline_instance(baseline_name: str) -> BaseBaseline | None:
    """Instantiate an approved stateless Phase 5.2 baseline without altering `src/forecasting/`."""
    cls = _BASELINE_CONSTRUCTORS.get(str(baseline_name))
    return None if cls is None else cls()


def evaluate_baseline_readiness(
    *,
    baseline_name: str,
    history_series: pd.Series | None,
    forecast_origin_date: pd.Timestamp,
    forecast_horizon: int,
    target_name: str,
    geography_id: str,
) -> tuple[BaselinePrediction | None, str | None, str | None, str]:
    """Check causal baseline-specific history/lag readiness without silent fallback or zero-fill.

    Returns `(BaselinePrediction_or_None, eligibility_status_on_fail, reason_code_on_fail, detail)`.
    `UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION` is triggered strictly for baselines that require an
    unavailable lag anchor (`seasonal_naive_lag7`), never manufactured for other baselines.
    """
    baseline = get_baseline_instance(baseline_name)
    if baseline is None:
        return (
            None,
            "INELIGIBLE_UNSUPPORTED_SCOPE",
            "UNSUPPORTED_MODEL_CONFIG",
            f"Unknown statistical baseline {baseline_name!r}.",
        )

    if history_series is None:
        return (
            None,
            "INELIGIBLE_INSUFFICIENT_HISTORY",
            "INSUFFICIENT_BASELINE_HISTORY",
            f"Causal history_series is required to evaluate baseline {baseline_name!r}.",
        )

    pred = baseline.predict_one(
        history_series=history_series,
        forecast_origin_date=forecast_origin_date,
        forecast_horizon=int(forecast_horizon),
        target_name=target_name,
        geography_id=geography_id,
    )
    if pred.status == "ok":
        return pred, None, None, "ok"

    if baseline_name in _LAG_REQUIRED_BASELINES and pred.status in {
        "missing_lag_7_anchor",
        "anchor_date_after_origin_unavailable",
    }:
        return (
            None,
            "INELIGIBLE_UNAVAILABLE_TARGET_OR_PREDICTION",
            "UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION",
            f"Baseline {baseline_name!r} requires observed lag-7 anchor ({pred.status}) with no silent substitution.",
        )

    return (
        None,
        "INELIGIBLE_INSUFFICIENT_HISTORY",
        "INSUFFICIENT_BASELINE_HISTORY",
        f"Baseline {baseline_name!r} lacked minimum required pre-origin history ({pred.status}).",
    )


def _abstain_decision(
    *,
    eligibility_status: str,
    reason_code: str,
    routing_status: str,
    detail: str,
    conditional_mode: str,
    known_limitations: tuple[str, ...],
) -> RoutingDecision:
    return RoutingDecision(
        forecast_status="ABSTAINED",
        eligibility_status=eligibility_status,
        abstention_reason_code=reason_code,
        routing_status=routing_status,
        prediction_method="none",
        selected_model_or_baseline=None,
        is_shadow_evaluation=False,
        conditional_mode=conditional_mode,
        training_cutoff_date=None,
        verified_artifact=None,
        baseline_prediction=None,
        detail=detail,
        known_limitations=known_limitations,
    )


def _resolve_pre_gate_routing_status(
    validation: InputValidationResult,
    policy: DecisionPolicyBundle,
) -> str:
    if (
        validation.geography_level == BASELINE_ONLY_GRAIN
        and validation.target_name is not None
        and validation.forecast_horizon is not None
    ):
        nat_rule = policy.get_national_rule(
            target_name=validation.target_name,
            forecast_horizon=validation.forecast_horizon,
        )
        if nat_rule is not None:
            return nat_rule.routing_status
    if (
        validation.geography_level is not None
        and validation.target_name is not None
        and validation.forecast_horizon is not None
        and validation.eligibility_status not in {"INELIGIBLE_UNSUPPORTED_SCOPE", "INELIGIBLE_GEOGRAPHY_COHORT"}
    ):
        rule = policy.get_combination_rule(
            target_name=validation.target_name,
            forecast_horizon=validation.forecast_horizon,
            geography_level=validation.geography_level,
        )
        if rule is not None:
            return rule.routing_status
    return "INSUFFICIENT_EVIDENCE"


def _requested_model_looks_like_ml(requested_name: str | None) -> bool:
    if not requested_name:
        return False
    return requested_name not in _BASELINE_CONSTRUCTORS


def route_forecast_request(
    request: ForecastRequest,
    validation: InputValidationResult,
    policy: DecisionPolicyBundle,
    *,
    conditional_mode: str = CONSERVATIVE_BASELINE_MODE,
    verify_manifest_hash: bool = True,
    preloaded_artifact: VerifiedFrozenArtifact | None = None,
) -> RoutingDecision:
    """Deterministically route an inspected request using frozen Phase 5.5.1 policy rules."""
    if conditional_mode not in ALLOWED_CONDITIONAL_MODES:
        raise ValueError(
            f"Unsupported conditional_mode {conditional_mode!r}; expected one of {ALLOWED_CONDITIONAL_MODES}."
        )

    base_lims = list(validation.limitations)

    # 1. Fail fast on scope/geography cohort errors before override inspection;
    #    for national scope that passes basic identity checks, explicit ML override fails with UNSUPPORTED_NATIONAL_ML.
    pre_override_scope_failure = validation.abstention_reason_code in {
        "UNKNOWN_TARGET",
        "UNKNOWN_HORIZON",
        "UNKNOWN_GRAIN",
        "UNKNOWN_GEOGRAPHY_ID",
    }
    if (
        not pre_override_scope_failure
        and validation.geography_level == BASELINE_ONLY_GRAIN
        and (
            request.method_override == "ml"
            or (
                request.requested_model_or_baseline is not None
                and _requested_model_looks_like_ml(request.requested_model_or_baseline)
            )
        )
    ):
        return _abstain_decision(
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
            reason_code="UNSUPPORTED_NATIONAL_ML",
            routing_status="INSUFFICIENT_EVIDENCE",
            detail="Explicit ML routing or ML model requested for baseline-only national geography.",
            conditional_mode=conditional_mode,
            known_limitations=tuple(base_lims),
        )

    if not validation.eligible:
        assert validation.abstention_reason_code is not None
        return _abstain_decision(
            eligibility_status=validation.eligibility_status,
            reason_code=validation.abstention_reason_code,
            routing_status=_resolve_pre_gate_routing_status(validation, policy),
            detail=validation.detail,
            conditional_mode=conditional_mode,
            known_limitations=tuple(base_lims),
        )

    assert validation.geography_level is not None
    assert validation.geography_id is not None
    assert validation.target_name is not None
    assert validation.forecast_horizon is not None

    # 2. National routing (baseline-only)
    if validation.geography_level == BASELINE_ONLY_GRAIN:
        nat_rule = policy.get_national_rule(
            target_name=validation.target_name,
            forecast_horizon=validation.forecast_horizon,
        )
        if nat_rule is None:
            return _abstain_decision(
                eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
                reason_code="UNSUPPORTED_MODEL_CONFIG",
                routing_status="INSUFFICIENT_EVIDENCE",
                detail=(
                    f"No frozen national baseline rule for "
                    f"{make_combination_key(validation.target_name, validation.forecast_horizon, BASELINE_ONLY_GRAIN)}."
                ),
                conditional_mode=conditional_mode,
                known_limitations=tuple(base_lims),
            )

        if request.method_override is not None and request.method_override != "baseline":
            code = "UNSUPPORTED_NATIONAL_ML" if request.method_override == "ml" else "UNSUPPORTED_MODEL_CONFIG"
            return _abstain_decision(
                eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
                reason_code=code,
                routing_status="INSUFFICIENT_EVIDENCE",
                detail=f"Unsupported method_override {request.method_override!r} for national baseline-only scope.",
                conditional_mode=conditional_mode,
                known_limitations=tuple(base_lims),
            )

        if (
            request.requested_model_or_baseline is not None
            and request.requested_model_or_baseline != nat_rule.baseline_name
        ):
            return _abstain_decision(
                eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
                reason_code="UNSUPPORTED_MODEL_CONFIG",
                routing_status=nat_rule.routing_status,
                detail=(
                    f"Requested baseline {request.requested_model_or_baseline!r} differs from frozen national selection "
                    f"{nat_rule.baseline_name!r}; silent substitution is prohibited."
                ),
                conditional_mode=conditional_mode,
                known_limitations=tuple(base_lims),
            )

        b_pred, err_status, err_code, err_detail = evaluate_baseline_readiness(
            baseline_name=nat_rule.baseline_name,
            history_series=request.history_series,
            forecast_origin_date=validation.forecast_origin_date,
            forecast_horizon=validation.forecast_horizon,
            target_name=validation.target_name,
            geography_id=validation.geography_id,
        )
        if b_pred is None:
            assert err_status is not None and err_code is not None
            return _abstain_decision(
                eligibility_status=err_status,
                reason_code=err_code,
                routing_status=nat_rule.routing_status,
                detail=err_detail,
                conditional_mode=conditional_mode,
                known_limitations=tuple(base_lims),
            )

        base_lims.append("national_standalone_ml_prohibited_baseline_only")
        return RoutingDecision(
            forecast_status="GENERATED_BASELINE",
            eligibility_status="ELIGIBLE",
            abstention_reason_code=None,
            routing_status=nat_rule.routing_status,
            prediction_method="baseline",
            selected_model_or_baseline=nat_rule.baseline_name,
            is_shadow_evaluation=False,
            conditional_mode=conditional_mode,
            training_cutoff_date=validation.forecast_origin_date_str,
            verified_artifact=None,
            baseline_prediction=b_pred,
            detail=f"Routed national request to frozen Phase 5.3.2 baseline {nat_rule.baseline_name!r}.",
            known_limitations=tuple(base_lims),
        )

    # 3. District and State combination routing
    rule = policy.get_combination_rule(
        target_name=validation.target_name,
        forecast_horizon=validation.forecast_horizon,
        geography_level=validation.geography_level,
    )
    if rule is None:
        return _abstain_decision(
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
            reason_code="UNSUPPORTED_MODEL_CONFIG",
            routing_status="INSUFFICIENT_EVIDENCE",
            detail="Combination rule not defined in frozen Phase 5.5.1 policy.",
            conditional_mode=conditional_mode,
            known_limitations=tuple(base_lims),
        )

    if rule.routing_status == "ML_CANDIDATE":
        target_method = "ml"
        selected_name = rule.frozen_ml.config_id
        is_shadow = False
    elif rule.routing_status == "BASELINE_PREFERRED":
        target_method = "baseline"
        selected_name = rule.frozen_baseline.baseline_name
        is_shadow = False
        base_lims.append("stateless_causal_baseline_preferred_over_frozen_ml")
    elif rule.routing_status == "CONDITIONAL_CANDIDATE":
        if conditional_mode == SHADOW_ML_MODE:
            target_method = "ml"
            selected_name = rule.shadow_candidate_ml_model or rule.frozen_ml.config_id
            is_shadow = True
            base_lims.append("shadow_ml_evaluation_only_not_active_recommendation")
        else:
            target_method = "baseline"
            selected_name = rule.frozen_baseline.baseline_name
            is_shadow = False
            base_lims.append("conditional_candidate_conservative_baseline_default")
    else:
        return _abstain_decision(
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
            reason_code="UNSUPPORTED_MODEL_CONFIG",
            routing_status=rule.routing_status,
            detail=f"Combination has routing_status={rule.routing_status!r} with insufficient evidence for execution.",
            conditional_mode=conditional_mode,
            known_limitations=tuple(base_lims),
        )

    # 4. Enforce explicit overrides without silent substitution
    if request.method_override is not None and request.method_override != target_method:
        return _abstain_decision(
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
            reason_code="UNSUPPORTED_MODEL_CONFIG",
            routing_status=rule.routing_status,
            detail=(
                f"Requested method_override {request.method_override!r} conflicts with policy-selected method "
                f"{target_method!r} for {rule.combination_key!r} (conditional_mode={conditional_mode!r}); "
                "silent fallback is prohibited."
            ),
            conditional_mode=conditional_mode,
            known_limitations=tuple(base_lims),
        )

    if request.requested_model_or_baseline is not None and request.requested_model_or_baseline != selected_name:
        return _abstain_decision(
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
            reason_code="UNSUPPORTED_MODEL_CONFIG",
            routing_status=rule.routing_status,
            detail=(
                f"Requested model/baseline {request.requested_model_or_baseline!r} does not match policy selection "
                f"{selected_name!r} for {rule.combination_key!r}; silent substitution is prohibited."
            ),
            conditional_mode=conditional_mode,
            known_limitations=tuple(base_lims),
        )

    # 5. Execute verified ML or baseline readiness checks
    if target_method == "ml":
        if not validation.predictors_validated or validation.predictor_frame is None:
            return _abstain_decision(
                eligibility_status="INELIGIBLE_MISSING_OR_INVALID_FEATURES",
                reason_code="MISSING_REQUIRED_FEATURES",
                routing_status=rule.routing_status,
                detail="Verified 26-column predictor matrix is required for ML routing.",
                conditional_mode=conditional_mode,
                known_limitations=tuple(base_lims),
            )

        if preloaded_artifact is not None:
            if (
                preloaded_artifact.combination_key != rule.combination_key
                or preloaded_artifact.config_id != selected_name
                or preloaded_artifact.artifact_sha256 != rule.frozen_ml.artifact_sha256
            ):
                return _abstain_decision(
                    eligibility_status="INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
                    reason_code="UNSUPPORTED_MODEL_CONFIG",
                    routing_status=rule.routing_status,
                    detail="Preloaded artifact does not match pinned policy combination configuration.",
                    conditional_mode=conditional_mode,
                    known_limitations=tuple(base_lims),
                )
            verified_art = preloaded_artifact
        else:
            verified_art, art_err = try_verify_combination_artifact(
                policy,
                target_name=validation.target_name,
                forecast_horizon=validation.forecast_horizon,
                geography_level=validation.geography_level,
                requested_config_id=selected_name,
                verify_manifest_hash=verify_manifest_hash,
            )
            if art_err is not None or verified_art is None:
                assert art_err is not None
                return _abstain_decision(
                    eligibility_status=art_err.eligibility_status,
                    reason_code=art_err.reason_code,
                    routing_status=rule.routing_status,
                    detail=str(art_err),
                    conditional_mode=conditional_mode,
                    known_limitations=tuple(base_lims),
                )

        base_lims.append(f"frozen_pre_december_cutoff_{verified_art.training_cutoff_date.replace('-', '_')}")
        return RoutingDecision(
            forecast_status="GENERATED_ML",
            eligibility_status="ELIGIBLE",
            abstention_reason_code=None,
            routing_status=rule.routing_status,
            prediction_method="ml",
            selected_model_or_baseline=verified_art.config_id,
            is_shadow_evaluation=is_shadow,
            conditional_mode=conditional_mode,
            training_cutoff_date=verified_art.training_cutoff_date,
            verified_artifact=verified_art,
            baseline_prediction=None,
            detail=(
                f"Routed {rule.combination_key!r} to verified frozen ML model {verified_art.config_id!r}"
                + (" (shadow evaluation mode only)." if is_shadow else ".")
            ),
            known_limitations=tuple(base_lims),
        )

    b_pred, err_status, err_code, err_detail = evaluate_baseline_readiness(
        baseline_name=selected_name,
        history_series=request.history_series,
        forecast_origin_date=validation.forecast_origin_date,
        forecast_horizon=validation.forecast_horizon,
        target_name=validation.target_name,
        geography_id=validation.geography_id,
    )
    if b_pred is None:
        assert err_status is not None and err_code is not None
        return _abstain_decision(
            eligibility_status=err_status,
            reason_code=err_code,
            routing_status=rule.routing_status,
            detail=err_detail,
            conditional_mode=conditional_mode,
            known_limitations=tuple(base_lims),
        )

    return RoutingDecision(
        forecast_status="GENERATED_BASELINE",
        eligibility_status="ELIGIBLE",
        abstention_reason_code=None,
        routing_status=rule.routing_status,
        prediction_method="baseline",
        selected_model_or_baseline=selected_name,
        is_shadow_evaluation=False,
        conditional_mode=conditional_mode,
        training_cutoff_date=validation.forecast_origin_date_str,
        verified_artifact=None,
        baseline_prediction=b_pred,
        detail=f"Routed {rule.combination_key!r} to frozen statistical baseline {selected_name!r}.",
        known_limitations=tuple(base_lims),
    )
