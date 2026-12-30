"""End-to-end Phase 5.5.2 decision engine orchestrating validation, routing, execution, and contract checks."""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.decision_layer.artifact_verifier import VerifiedFrozenArtifact
from src.decision_layer.input_validator import (
    ForecastRequest,
    InputValidationResult,
    RequestValidationError,
    validate_forecast_request,
)
from src.decision_layer.output_contract import (
    UNCERTAINTY_UNAVAILABLE_ENUM,
    CoverageIndicators,
    ForecastOutputRecord,
    InputDataQualityIndicators,
    build_forecast_id,
    validate_forecast_output_record,
)
from src.decision_layer.policy_loader import (
    CONSERVATIVE_BASELINE_MODE,
    DecisionPolicyBundle,
    PolicyIntegrityError,
    load_decision_policy,
)
from src.decision_layer.router import RoutingDecision, route_forecast_request
from src.forecasting.ml_features import ML_ALL_PREDICTOR_COLUMNS


class DecisionEngineError(RuntimeError):
    """Raised on unexpected internal model/execution errors rather than masking them as policy abstentions."""


@dataclass(frozen=True)
class DecisionExecutionResult:
    """Validated decision output paired with deterministic explanation and lineage flags."""

    record: ForecastOutputRecord
    explanation: str
    is_shadow_evaluation: bool
    policy_is_production_active: bool
    routing_decision: RoutingDecision


def _resolve_combo_coverage_pct(
    policy: DecisionPolicyBundle,
    validation: InputValidationResult,
    routing: RoutingDecision,
) -> float:
    if routing.forecast_status == "ABSTAINED":
        return 0.0
    if (
        validation.geography_level in {"district", "state"}
        and validation.target_name is not None
        and validation.forecast_horizon is not None
    ):
        rule = policy.get_combination_rule(
            target_name=validation.target_name,
            forecast_horizon=validation.forecast_horizon,
            geography_level=validation.geography_level,
        )
        if rule is not None and "coverage_pct" in rule.metrics_summary:
            return float(rule.metrics_summary["coverage_pct"])
    return 100.0


def _build_explanation(
    *,
    record: ForecastOutputRecord,
    routing: RoutingDecision,
    validation: InputValidationResult,
    policy: DecisionPolicyBundle,
) -> str:
    lv = validation.low_volume_assessment
    lv_note = (
        f"low_volume_flag={lv.is_low_volume_geography_flag} (verified via {lv.provenance})"
        if lv.low_volume_status_verified
        else "low_volume_flag=False (unavailable_not_verified)"
    )
    policy_tag = f"policy_status={policy.metadata.status} (is_production_active={policy.metadata.is_production_active})"

    if record.forecast_status == "ABSTAINED":
        return (
            f"ABSTAINED for {record.geography_level} {record.geography_id!r} ({record.target_name}, h={record.forecast_horizon}) "
            f"at origin {record.forecast_origin_date}: reason={record.abstention_reason_code}, "
            f"eligibility={record.eligibility_status}, detail={routing.detail} "
            f"Uncertainty={record.uncertainty_status}; {lv_note}; {policy_tag}."
        )

    if record.forecast_status == "GENERATED_ML":
        mode_desc = (
            "SHADOW EVALUATION ONLY (not an active operational recommendation)"
            if routing.is_shadow_evaluation
            else "ACTIVE POLICY ML CANDIDATE"
        )
        return (
            f"GENERATED_ML [{mode_desc}] for {record.geography_level} {record.geography_id!r} "
            f"({record.target_name}, h={record.forecast_horizon}, origin={record.forecast_origin_date} -> target={record.target_date}): "
            f"predicted_value={record.predicted_value:.4f}, model={record.selected_model_or_baseline}, "
            f"routing_status={record.routing_status}, cutoff={record.training_cutoff_date}, "
            f"artifact={record.model_artifact_version}, sha256={record.artifact_sha256[:12]}...; "
            f"uncertainty={record.uncertainty_status}; {lv_note}; {policy_tag}."
        )

    mode_desc = (
        "CONSERVATIVE BASELINE DEFAULT (conditional candidate)"
        if record.routing_status == "CONDITIONAL_CANDIDATE"
        else "FROZEN BASELINE ROUTE"
    )
    return (
        f"GENERATED_BASELINE [{mode_desc}] for {record.geography_level} {record.geography_id!r} "
        f"({record.target_name}, h={record.forecast_horizon}, origin={record.forecast_origin_date} -> target={record.target_date}): "
        f"predicted_value={record.predicted_value:.4f}, baseline={record.selected_model_or_baseline}, "
        f"routing_status={record.routing_status}, causal_cutoff={record.training_cutoff_date}; "
        f"uncertainty={record.uncertainty_status}; {lv_note}; {policy_tag}."
    )


def _execute_verified_ml(
    verified_artifact: VerifiedFrozenArtifact,
    validation: InputValidationResult,
) -> float:
    if validation.predictor_frame is None or not validation.predictors_validated:
        raise DecisionEngineError("Internal invariant failure: ML route invoked without validated predictor_frame.")

    expected_cols = list(ML_ALL_PREDICTOR_COLUMNS)
    if tuple(verified_artifact.predictor_columns) != tuple(expected_cols):
        raise DecisionEngineError("Internal invariant failure: verified artifact predictor_columns mismatch.")

    X = validation.predictor_frame.loc[:, expected_cols]
    try:
        preds = verified_artifact.pipeline.predict(X)
    except Exception as exc:
        raise DecisionEngineError(
            f"Frozen ML model {verified_artifact.config_id!r} raised unexpected execution error: {exc}"
        ) from exc

    if len(preds) != 1:
        raise DecisionEngineError(
            f"Frozen ML model {verified_artifact.config_id!r} returned {len(preds)} predictions for single row."
        )
    raw_val = float(preds[0])
    if not math.isfinite(raw_val):
        raise DecisionEngineError(
            f"Frozen ML model {verified_artifact.config_id!r} produced non-finite prediction {raw_val!r}."
        )
    # Operational event volume forecasts are clipped non-negative per Phase 5.5.1 Section 4.4
    return float(max(0.0, raw_val))


def _execute_verified_baseline(routing: RoutingDecision) -> float:
    b_pred = routing.baseline_prediction
    if b_pred is None or b_pred.status != "ok":
        raise DecisionEngineError("Internal invariant failure: baseline route lacks valid BaselinePrediction.")
    raw_val = float(b_pred.y_pred)
    if not math.isfinite(raw_val):
        raise DecisionEngineError(f"Baseline {b_pred.model_name!r} returned non-finite prediction {raw_val!r}.")
    if raw_val < 0.0:
        raise DecisionEngineError(f"Baseline {b_pred.model_name!r} returned negative prediction {raw_val!r}.")
    return raw_val


def run_forecast_decision(
    request: ForecastRequest,
    *,
    policy: DecisionPolicyBundle,
    conditional_mode: str = CONSERVATIVE_BASELINE_MODE,
    verify_manifest_hash: bool = True,
    preloaded_artifact: VerifiedFrozenArtifact | None = None,
    require_predictors: bool = True,
) -> DecisionExecutionResult:
    """Validate, deterministically route, execute, contract-verify, and explain one forecast request."""
    if policy.metadata.status != "proposed_design_only" or policy.metadata.is_production_active is not False:
        raise PolicyIntegrityError(
            "Decision engine refused execution: policy must remain proposed_design_only with is_production_active=False."
        )

    validation = validate_forecast_request(request, policy, require_predictors=require_predictors)

    if validation.forecast_horizon is None or validation.target_date_str is None:
        raise RequestValidationError(
            "Cannot assemble canonical 24-field output record without an integer forecast_horizon and target_date "
            f"(received forecast_horizon={request.forecast_horizon!r})."
        )

    routing = route_forecast_request(
        request,
        validation,
        policy,
        conditional_mode=conditional_mode,
        verify_manifest_hash=verify_manifest_hash,
        preloaded_artifact=preloaded_artifact,
    )

    # Extra safety belt: never allow ML execution at national grain
    if validation.geography_level == "national" and (
        routing.forecast_status == "GENERATED_ML" or routing.prediction_method == "ml"
    ):
        raise DecisionEngineError("Critical invariant violation: national grain routed to ML.")

    if routing.forecast_status == "GENERATED_ML":
        if routing.verified_artifact is None:
            raise DecisionEngineError("Internal invariant failure: GENERATED_ML missing verified_artifact.")
        predicted_value: float | None = _execute_verified_ml(routing.verified_artifact, validation)
        artifact_version: str | None = routing.verified_artifact.artifact_filename
        artifact_sha256: str | None = routing.verified_artifact.artifact_sha256
    elif routing.forecast_status == "GENERATED_BASELINE":
        predicted_value = _execute_verified_baseline(routing)
        artifact_version = None
        artifact_sha256 = None
    else:
        predicted_value = None
        artifact_version = None
        artifact_sha256 = None

    qs = validation.quality_summary
    lv = validation.low_volume_assessment
    obs_30d = 0 if qs.origin_obs_count_trailing_30d is None else int(qs.origin_obs_count_trailing_30d)
    cov_pct = _resolve_combo_coverage_pct(policy, validation, routing)

    coverage_indicators = CoverageIndicators(
        origin_obs_count_trailing_30d=obs_30d,
        eligible_origin=bool(validation.eligible and routing.forecast_status != "ABSTAINED"),
        combo_dec_prediction_coverage_pct=cov_pct,
        is_low_volume_geography_flag=bool(lv.is_low_volume_geography_flag),
    )
    quality_indicators = InputDataQualityIndicators(
        hist_at_t_is_observed=qs.hist_at_t_is_observed,
        hist_at_t_minus_7_is_observed=qs.hist_at_t_minus_7_is_observed,
        days_since_last_obs=qs.days_since_last_obs,
        input_has_missing_lags=qs.input_has_missing_lags,
        input_has_nonfinite_values=qs.input_has_nonfinite_values,
        zero_history_values_count_30d=qs.zero_history_values_count_30d,
        low_volume_status_verified=lv.low_volume_status_verified,
        low_volume_evaluation_status=(
            f"verified:{lv.provenance}" if lv.low_volume_status_verified else "unavailable_not_verified"
        ),
    )

    origin_str = validation.forecast_origin_date_str
    target_str = validation.target_date_str
    geo_level_out = "" if validation.geography_level is None else validation.geography_level
    geo_id_out = "" if validation.geography_id is None else validation.geography_id
    target_out = "" if validation.target_name is None else validation.target_name

    forecast_id = build_forecast_id(
        geography_level=geo_level_out,
        geography_id=geo_id_out,
        target_name=target_out,
        forecast_horizon=validation.forecast_horizon,
        forecast_origin_date=origin_str,
        prediction_method=routing.prediction_method,
    )

    candidate_record = ForecastOutputRecord(
        forecast_id=forecast_id,
        forecast_origin_date=origin_str,
        target_date=target_str,
        geography_level=geo_level_out,
        geography_id=geo_id_out,
        target_name=target_out,
        forecast_horizon=validation.forecast_horizon,
        predicted_value=predicted_value,
        prediction_method=routing.prediction_method,
        selected_model_or_baseline=routing.selected_model_or_baseline,
        routing_status=routing.routing_status,
        model_artifact_version=artifact_version,
        artifact_sha256=artifact_sha256,
        training_cutoff_date=routing.training_cutoff_date,
        forecast_status=routing.forecast_status,
        eligibility_status=routing.eligibility_status,
        abstention_reason_code=routing.abstention_reason_code,
        uncertainty_status=UNCERTAINTY_UNAVAILABLE_ENUM,
        prediction_interval_lower=None,
        prediction_interval_upper=None,
        coverage_indicators=coverage_indicators,
        input_data_quality_indicators=quality_indicators,
        known_limitations=routing.known_limitations,
        policy_version=policy.policy_version,
    )
    validated_record = validate_forecast_output_record(candidate_record, policy=policy)
    explanation = _build_explanation(
        record=validated_record,
        routing=routing,
        validation=validation,
        policy=policy,
    )

    return DecisionExecutionResult(
        record=validated_record,
        explanation=explanation,
        is_shadow_evaluation=routing.is_shadow_evaluation,
        policy_is_production_active=policy.metadata.is_production_active,
        routing_decision=routing,
    )


class ForecastDecisionEngine:
    """Stateful orchestrator holding an immutable verified `DecisionPolicyBundle`."""

    def __init__(
        self,
        policy: DecisionPolicyBundle | None = None,
        *,
        conditional_mode: str = CONSERVATIVE_BASELINE_MODE,
        verify_manifest_hash: bool = True,
    ) -> None:
        self.policy = policy if policy is not None else load_decision_policy()
        self.conditional_mode = conditional_mode
        self.verify_manifest_hash = verify_manifest_hash

    def decide(
        self,
        request: ForecastRequest,
        *,
        conditional_mode: str | None = None,
        preloaded_artifact: VerifiedFrozenArtifact | None = None,
        require_predictors: bool = True,
    ) -> DecisionExecutionResult:
        """Execute decision pipeline for a single `ForecastRequest`."""
        return run_forecast_decision(
            request,
            policy=self.policy,
            conditional_mode=self.conditional_mode if conditional_mode is None else conditional_mode,
            verify_manifest_hash=self.verify_manifest_hash,
            preloaded_artifact=preloaded_artifact,
            require_predictors=require_predictors,
        )
