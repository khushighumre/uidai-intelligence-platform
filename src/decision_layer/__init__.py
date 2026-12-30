"""UIDAI Intelligence Platform — Phase 5.5.2 Decision Layer package (Batch 5.5.2B).

Currently exposes frozen policy loading, manifest/cohort verification, and
SHA-256-verified frozen ML artifact loading while preserving the approved
`proposed_design_only` (`is_production_active=False`) status.
"""

from __future__ import annotations

from src.decision_layer.artifact_verifier import (
    ArtifactVerificationError,
    VerifiedFrozenArtifact,
    try_verify_combination_artifact,
    verify_all_frozen_artifacts,
    verify_and_load_combination_artifact,
)
from src.decision_layer.engine import (
    DecisionEngineError,
    DecisionExecutionResult,
    ForecastDecisionEngine,
    run_forecast_decision,
)
from src.decision_layer.input_validator import (
    ForecastRequest,
    InputDataQualitySummary,
    InputValidationResult,
    LowVolumeAssessment,
    RequestValidationError,
    validate_forecast_request,
)
from src.decision_layer.output_contract import (
    CANONICAL_OUTPUT_FIELDS,
    SHADOW_EVAL_LIMITATION_TAG,
    UNCERTAINTY_UNAVAILABLE_ENUM,
    ContractValidationError,
    CoverageIndicators,
    ForecastOutputRecord,
    InputDataQualityIndicators,
    build_forecast_id,
    validate_forecast_output_record,
)
from src.decision_layer.policy_loader import (
    ALLOWED_CONDITIONAL_MODES,
    AUTHORITATIVE_COHORT_TIERS,
    BASELINE_ONLY_GRAIN,
    CONSERVATIVE_BASELINE_MODE,
    DEFAULT_POLICY_PATH,
    DEFAULT_POLICY_VERSION,
    SHADOW_ML_MODE,
    CombinationPolicyRule,
    DecisionPolicyBundle,
    DistrictCohortRule,
    EvidenceSources,
    FrozenBaselineReference,
    FrozenMLReference,
    GeographyEligibilityEntry,
    ManifestVerificationError,
    NationalReferenceRule,
    OriginHistoryGate,
    PolicyIntegrityError,
    PolicyMetadata,
    SupportedScope,
    load_decision_policy,
    make_combination_key,
)
from src.decision_layer.router import (
    RoutingDecision,
    evaluate_baseline_readiness,
    get_baseline_instance,
    route_forecast_request,
)

__all__ = [
    "ALLOWED_CONDITIONAL_MODES",
    "AUTHORITATIVE_COHORT_TIERS",
    "ArtifactVerificationError",
    "BASELINE_ONLY_GRAIN",
    "CANONICAL_OUTPUT_FIELDS",
    "CONSERVATIVE_BASELINE_MODE",
    "CombinationPolicyRule",
    "ContractValidationError",
    "CoverageIndicators",
    "DEFAULT_POLICY_PATH",
    "DEFAULT_POLICY_VERSION",
    "DecisionEngineError",
    "DecisionExecutionResult",
    "DecisionPolicyBundle",
    "DistrictCohortRule",
    "EvidenceSources",
    "ForecastDecisionEngine",
    "ForecastOutputRecord",
    "ForecastRequest",
    "FrozenBaselineReference",
    "FrozenMLReference",
    "GeographyEligibilityEntry",
    "InputDataQualityIndicators",
    "InputDataQualitySummary",
    "InputValidationResult",
    "LowVolumeAssessment",
    "ManifestVerificationError",
    "NationalReferenceRule",
    "OriginHistoryGate",
    "PolicyIntegrityError",
    "PolicyMetadata",
    "RequestValidationError",
    "RoutingDecision",
    "SHADOW_EVAL_LIMITATION_TAG",
    "SHADOW_ML_MODE",
    "SupportedScope",
    "UNCERTAINTY_UNAVAILABLE_ENUM",
    "VerifiedFrozenArtifact",
    "build_forecast_id",
    "evaluate_baseline_readiness",
    "get_baseline_instance",
    "load_decision_policy",
    "make_combination_key",
    "route_forecast_request",
    "run_forecast_decision",
    "try_verify_combination_artifact",
    "validate_forecast_output_record",
    "validate_forecast_request",
    "verify_all_frozen_artifacts",
    "verify_and_load_combination_artifact",
]
