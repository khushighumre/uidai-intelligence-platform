"""Canonical 24-field output contract and six hard cross-field validators (Phase 5.5.2 Batch D).

Implements `reports/phase5_5_1_forecast_output_contract.md` verbatim (`1.0.0-phase5.5.1`).
Validates both generated forecasts and abstentions, enforces `UNAVAILABLE_NOT_CALIBRATED`
uncertainty non-fabrication, preserves shadow-mode boundaries, and rejects invalid field
combinations rather than silently repairing them.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import pandas as pd

from src.decision_layer.policy_loader import DEFAULT_POLICY_VERSION, DecisionPolicyBundle

CANONICAL_OUTPUT_FIELDS: tuple[str, ...] = (
    "forecast_id",
    "forecast_origin_date",
    "target_date",
    "geography_level",
    "geography_id",
    "target_name",
    "forecast_horizon",
    "predicted_value",
    "prediction_method",
    "selected_model_or_baseline",
    "routing_status",
    "model_artifact_version",
    "artifact_sha256",
    "training_cutoff_date",
    "forecast_status",
    "eligibility_status",
    "abstention_reason_code",
    "uncertainty_status",
    "prediction_interval_lower",
    "prediction_interval_upper",
    "coverage_indicators",
    "input_data_quality_indicators",
    "known_limitations",
    "policy_version",
)

APPROVED_TARGETS: frozenset[str] = frozenset({"total_bio", "total_demo"})
APPROVED_HORIZONS: frozenset[int] = frozenset({1, 7})
APPROVED_GRAINS: frozenset[str] = frozenset({"district", "state", "national"})
ALLOWED_PREDICTION_METHODS: frozenset[str] = frozenset({"ml", "baseline", "none"})
ALLOWED_FORECAST_STATUSES: frozenset[str] = frozenset({"GENERATED_ML", "GENERATED_BASELINE", "ABSTAINED"})
ALLOWED_ROUTING_STATUSES: frozenset[str] = frozenset(
    {"ML_CANDIDATE", "BASELINE_PREFERRED", "CONDITIONAL_CANDIDATE", "INSUFFICIENT_EVIDENCE"}
)
ALLOWED_ELIGIBILITY_STATUSES: frozenset[str] = frozenset(
    {
        "ELIGIBLE",
        "INELIGIBLE_UNSUPPORTED_SCOPE",
        "INELIGIBLE_GEOGRAPHY_COHORT",
        "INELIGIBLE_INSUFFICIENT_HISTORY",
        "INELIGIBLE_MISSING_OR_INVALID_FEATURES",
        "INELIGIBLE_UNAVAILABLE_TARGET_OR_PREDICTION",
        "INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
    }
)
FROZEN_BATCH2_CUTOFF_DATES: frozenset[str] = frozenset({"2025-11-23", "2025-11-16"})
UNCERTAINTY_UNAVAILABLE_ENUM = "UNAVAILABLE_NOT_CALIBRATED"
SHADOW_EVAL_LIMITATION_TAG = "shadow_ml_evaluation_only_not_active_recommendation"

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_LOWER_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class ContractValidationError(ValueError):
    """Raised when a forecast output payload violates the Phase 5.5.1 output contract."""


@dataclass(frozen=True)
class CoverageIndicators:
    """Nested coverage and pre-origin low-volume context (`coverage_indicators`)."""

    origin_obs_count_trailing_30d: int
    eligible_origin: bool
    combo_dec_prediction_coverage_pct: float
    is_low_volume_geography_flag: bool


@dataclass(frozen=True)
class InputDataQualityIndicators:
    """Nested causal quality indicators (`input_data_quality_indicators`)."""

    hist_at_t_is_observed: bool
    hist_at_t_minus_7_is_observed: bool
    days_since_last_obs: int | None
    input_has_missing_lags: bool
    input_has_nonfinite_values: bool
    zero_history_values_count_30d: int | None
    low_volume_status_verified: bool
    low_volume_evaluation_status: str


@dataclass(frozen=True)
class ForecastOutputRecord:
    """Immutable 24-field canonical output record conforming to `1.0.0-phase5.5.1`."""

    forecast_id: str
    forecast_origin_date: str
    target_date: str
    geography_level: str
    geography_id: str
    target_name: str
    forecast_horizon: int
    predicted_value: float | None
    prediction_method: str
    selected_model_or_baseline: str | None
    routing_status: str
    model_artifact_version: str | None
    artifact_sha256: str | None
    training_cutoff_date: str | None
    forecast_status: str
    eligibility_status: str
    abstention_reason_code: str | None
    uncertainty_status: str
    prediction_interval_lower: float | None
    prediction_interval_upper: float | None
    coverage_indicators: CoverageIndicators
    input_data_quality_indicators: InputDataQualityIndicators
    known_limitations: tuple[str, ...]
    policy_version: str = DEFAULT_POLICY_VERSION

    @property
    def is_abstained(self) -> bool:
        return self.forecast_status == "ABSTAINED"

    @property
    def is_shadow_evaluation(self) -> bool:
        return self.forecast_status == "GENERATED_ML" and self.routing_status == "CONDITIONAL_CANDIDATE"

    def to_dict(self) -> dict[str, Any]:
        """Serialize cleanly to a deterministic JSON-compatible 24-key dictionary."""
        payload = asdict(self)
        payload["known_limitations"] = list(self.known_limitations)
        return payload

    def to_json(self) -> str:
        """Serialize deterministically to canonical JSON."""
        return json.dumps(self.to_dict(), sort_keys=False)


def build_forecast_id(
    *,
    geography_level: str,
    geography_id: str,
    target_name: str,
    forecast_horizon: int,
    forecast_origin_date: str,
    prediction_method: str,
) -> str:
    """Build exact deterministic contract key from components."""
    return (
        f"{geography_level}__{geography_id}__{target_name}"
        f"__h{int(forecast_horizon)}__{forecast_origin_date}__{prediction_method}"
    )


def _require_iso_date(value: Any, *, field_name: str) -> pd.Timestamp:
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        raise ContractValidationError(f"Field {field_name!r} must be ISO-8601 YYYY-MM-DD; got {value!r}.")
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(f"Field {field_name!r} is not a valid calendar date ({value!r}): {exc}") from exc
    if pd.isna(ts) or ts.strftime("%Y-%m-%d") != value:
        raise ContractValidationError(f"Field {field_name!r} is not a canonical calendar date: {value!r}.")
    return ts


def _require_finite_nonnegative_float(value: Any, *, field_name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ContractValidationError(f"Field {field_name!r} must be finite float >= 0.0; got {value!r}.")
    if not isinstance(value, (int, float)):
        raise ContractValidationError(f"Field {field_name!r} must be numeric; got {type(value).__name__}.")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ContractValidationError(f"Field {field_name!r} must be finite and >= 0.0; got {num!r}.")
    return num


def _coerce_coverage_indicators(raw: CoverageIndicators | Mapping[str, Any]) -> CoverageIndicators:
    if isinstance(raw, CoverageIndicators):
        obj = raw
    elif isinstance(raw, Mapping):
        required = {
            "origin_obs_count_trailing_30d",
            "eligible_origin",
            "combo_dec_prediction_coverage_pct",
            "is_low_volume_geography_flag",
        }
        missing = sorted(required - set(raw.keys()))
        if missing:
            raise ContractValidationError(f"coverage_indicators missing required subfield(s): {missing}.")
        obj = CoverageIndicators(
            origin_obs_count_trailing_30d=raw["origin_obs_count_trailing_30d"],
            eligible_origin=raw["eligible_origin"],
            combo_dec_prediction_coverage_pct=raw["combo_dec_prediction_coverage_pct"],
            is_low_volume_geography_flag=raw["is_low_volume_geography_flag"],
        )
    else:
        raise ContractValidationError("coverage_indicators must be CoverageIndicators or dict.")

    if isinstance(obj.origin_obs_count_trailing_30d, bool) or not isinstance(obj.origin_obs_count_trailing_30d, int):
        raise ContractValidationError("origin_obs_count_trailing_30d must be a non-bool integer.")
    if obj.origin_obs_count_trailing_30d < 0:
        raise ContractValidationError("origin_obs_count_trailing_30d must be >= 0.")
    if not isinstance(obj.eligible_origin, bool) or not isinstance(obj.is_low_volume_geography_flag, bool):
        raise ContractValidationError("eligible_origin and is_low_volume_geography_flag must be booleans.")
    cov_pct = _require_finite_nonnegative_float(
        obj.combo_dec_prediction_coverage_pct,
        field_name="combo_dec_prediction_coverage_pct",
    )
    if cov_pct > 100.0:
        raise ContractValidationError(
            f"combo_dec_prediction_coverage_pct must be in [0, 100]; got {cov_pct}."
        )
    return CoverageIndicators(
        origin_obs_count_trailing_30d=obj.origin_obs_count_trailing_30d,
        eligible_origin=obj.eligible_origin,
        combo_dec_prediction_coverage_pct=cov_pct,
        is_low_volume_geography_flag=obj.is_low_volume_geography_flag,
    )


def _coerce_quality_indicators(raw: InputDataQualityIndicators | Mapping[str, Any]) -> InputDataQualityIndicators:
    if isinstance(raw, InputDataQualityIndicators):
        obj = raw
    elif isinstance(raw, Mapping):
        required = {
            "hist_at_t_is_observed",
            "hist_at_t_minus_7_is_observed",
            "days_since_last_obs",
            "input_has_missing_lags",
            "input_has_nonfinite_values",
            "zero_history_values_count_30d",
            "low_volume_status_verified",
            "low_volume_evaluation_status",
        }
        missing = sorted(required - set(raw.keys()))
        if missing:
            raise ContractValidationError(f"input_data_quality_indicators missing subfield(s): {missing}.")
        obj = InputDataQualityIndicators(
            hist_at_t_is_observed=raw["hist_at_t_is_observed"],
            hist_at_t_minus_7_is_observed=raw["hist_at_t_minus_7_is_observed"],
            days_since_last_obs=raw["days_since_last_obs"],
            input_has_missing_lags=raw["input_has_missing_lags"],
            input_has_nonfinite_values=raw["input_has_nonfinite_values"],
            zero_history_values_count_30d=raw["zero_history_values_count_30d"],
            low_volume_status_verified=raw["low_volume_status_verified"],
            low_volume_evaluation_status=raw["low_volume_evaluation_status"],
        )
    else:
        raise ContractValidationError("input_data_quality_indicators must be InputDataQualityIndicators or dict.")

    for flag_name, flag_val in (
        ("hist_at_t_is_observed", obj.hist_at_t_is_observed),
        ("hist_at_t_minus_7_is_observed", obj.hist_at_t_minus_7_is_observed),
        ("input_has_missing_lags", obj.input_has_missing_lags),
        ("input_has_nonfinite_values", obj.input_has_nonfinite_values),
        ("low_volume_status_verified", obj.low_volume_status_verified),
    ):
        if not isinstance(flag_val, bool):
            raise ContractValidationError(f"Quality indicator {flag_name!r} must be bool; got {flag_val!r}.")

    for cnt_name, cnt_val in (
        ("days_since_last_obs", obj.days_since_last_obs),
        ("zero_history_values_count_30d", obj.zero_history_values_count_30d),
    ):
        if cnt_val is not None:
            if isinstance(cnt_val, bool) or not isinstance(cnt_val, int) or cnt_val < 0:
                raise ContractValidationError(f"Quality indicator {cnt_name!r} must be int >= 0 or None; got {cnt_val!r}.")

    if not isinstance(obj.low_volume_evaluation_status, str) or not obj.low_volume_evaluation_status.strip():
        raise ContractValidationError("low_volume_evaluation_status must be a non-empty string.")
    return obj


def _coerce_record(payload: ForecastOutputRecord | Mapping[str, Any]) -> ForecastOutputRecord:
    if isinstance(payload, ForecastOutputRecord):
        return payload
    if not isinstance(payload, Mapping):
        raise ContractValidationError("Output payload must be a ForecastOutputRecord or mapping.")

    expected_set = set(CANONICAL_OUTPUT_FIELDS)
    actual_set = set(payload.keys())
    missing = [c for c in CANONICAL_OUTPUT_FIELDS if c not in actual_set]
    extra = sorted(actual_set - expected_set)
    if missing or extra:
        raise ContractValidationError(
            f"Output schema mismatch against 24 canonical fields: missing={missing}, extra={extra}."
        )

    lims_raw = payload["known_limitations"]
    if isinstance(lims_raw, str) or not isinstance(lims_raw, Sequence):
        raise ContractValidationError("known_limitations must be a sequence of non-empty strings.")

    return ForecastOutputRecord(
        forecast_id=payload["forecast_id"],
        forecast_origin_date=payload["forecast_origin_date"],
        target_date=payload["target_date"],
        geography_level=payload["geography_level"],
        geography_id=payload["geography_id"],
        target_name=payload["target_name"],
        forecast_horizon=payload["forecast_horizon"],
        predicted_value=payload["predicted_value"],
        prediction_method=payload["prediction_method"],
        selected_model_or_baseline=payload["selected_model_or_baseline"],
        routing_status=payload["routing_status"],
        model_artifact_version=payload["model_artifact_version"],
        artifact_sha256=payload["artifact_sha256"],
        training_cutoff_date=payload["training_cutoff_date"],
        forecast_status=payload["forecast_status"],
        eligibility_status=payload["eligibility_status"],
        abstention_reason_code=payload["abstention_reason_code"],
        uncertainty_status=payload["uncertainty_status"],
        prediction_interval_lower=payload["prediction_interval_lower"],
        prediction_interval_upper=payload["prediction_interval_upper"],
        coverage_indicators=_coerce_coverage_indicators(payload["coverage_indicators"]),
        input_data_quality_indicators=_coerce_quality_indicators(payload["input_data_quality_indicators"]),
        known_limitations=tuple(str(x) for x in lims_raw),
        policy_version=payload["policy_version"],
    )


def validate_forecast_output_record(
    payload: ForecastOutputRecord | Mapping[str, Any],
    *,
    policy: DecisionPolicyBundle | None = None,
) -> ForecastOutputRecord:
    """Validate all 24 canonical fields and all 6 hard cross-field contract rules."""
    rec = _coerce_record(payload)

    # Validate enums and core field types
    if rec.forecast_status not in ALLOWED_FORECAST_STATUSES:
        raise ContractValidationError(f"Invalid forecast_status {rec.forecast_status!r}.")
    if rec.prediction_method not in ALLOWED_PREDICTION_METHODS:
        raise ContractValidationError(f"Invalid prediction_method {rec.prediction_method!r}.")
    if rec.routing_status not in ALLOWED_ROUTING_STATUSES:
        raise ContractValidationError(f"Invalid routing_status {rec.routing_status!r}.")
    if rec.eligibility_status not in ALLOWED_ELIGIBILITY_STATUSES:
        raise ContractValidationError(f"Invalid eligibility_status {rec.eligibility_status!r}.")
    if isinstance(rec.forecast_horizon, bool) or not isinstance(rec.forecast_horizon, int):
        raise ContractValidationError(f"forecast_horizon must be non-bool int; got {rec.forecast_horizon!r}.")
    if not isinstance(rec.geography_id, str) or (
        not rec.geography_id
        and not (rec.forecast_status == "ABSTAINED" and rec.abstention_reason_code == "UNKNOWN_GEOGRAPHY_ID")
    ):
        raise ContractValidationError(f"geography_id must be non-empty string; got {rec.geography_id!r}.")
    if not isinstance(rec.policy_version, str) or not rec.policy_version.strip():
        raise ContractValidationError("policy_version must be non-empty string.")
    if policy is not None and rec.policy_version != policy.policy_version:
        raise ContractValidationError(
            f"policy_version {rec.policy_version!r} mismatches active policy {policy.policy_version!r}."
        )

    # Scope enum strictness (unsupported scope values only permissible on exact ABSTAINED scope failure)
    if rec.target_name not in APPROVED_TARGETS and not (
        rec.forecast_status == "ABSTAINED" and rec.abstention_reason_code == "UNKNOWN_TARGET"
    ):
        raise ContractValidationError(f"Invalid target_name {rec.target_name!r} for status {rec.forecast_status!r}.")
    if rec.forecast_horizon not in APPROVED_HORIZONS and not (
        rec.forecast_status == "ABSTAINED" and rec.abstention_reason_code == "UNKNOWN_HORIZON"
    ):
        raise ContractValidationError(
            f"Invalid forecast_horizon {rec.forecast_horizon!r} for status {rec.forecast_status!r}."
        )
    if rec.geography_level not in APPROVED_GRAINS and not (
        rec.forecast_status == "ABSTAINED" and rec.abstention_reason_code == "UNKNOWN_GRAIN"
    ):
        raise ContractValidationError(
            f"Invalid geography_level {rec.geography_level!r} for status {rec.forecast_status!r}."
        )

    # Validate nested structures & non-empty limitations
    cov = _coerce_coverage_indicators(rec.coverage_indicators)
    qual = _coerce_quality_indicators(rec.input_data_quality_indicators)
    if not rec.known_limitations or any(not isinstance(x, str) or not x.strip() for x in rec.known_limitations):
        raise ContractValidationError("known_limitations must be a non-empty sequence of non-empty strings.")
    if not cov.is_low_volume_geography_flag and not qual.low_volume_status_verified:
        if "low_volume_status_unavailable_not_verified" not in rec.known_limitations:
            raise ContractValidationError(
                "Unverified low-volume status must attach 'low_volume_status_unavailable_not_verified' to known_limitations."
            )

    # Rule 4: Calendar Identity Integrity
    origin_ts = _require_iso_date(rec.forecast_origin_date, field_name="forecast_origin_date")
    target_ts = _require_iso_date(rec.target_date, field_name="target_date")
    if target_ts != origin_ts + pd.Timedelta(int(rec.forecast_horizon), unit="D"):
        raise ContractValidationError(
            f"Contract Rule 4 violated: target_date ({rec.target_date}) != "
            f"forecast_origin_date ({rec.forecast_origin_date}) + {rec.forecast_horizon}d."
        )

    expected_id = build_forecast_id(
        geography_level=rec.geography_level,
        geography_id=rec.geography_id,
        target_name=rec.target_name,
        forecast_horizon=rec.forecast_horizon,
        forecast_origin_date=rec.forecast_origin_date,
        prediction_method=rec.prediction_method,
    )
    if rec.forecast_id != expected_id:
        raise ContractValidationError(
            f"forecast_id mismatch: expected={expected_id!r}, actual={rec.forecast_id!r}."
        )

    # Rule 5: Uncertainty Non-Fabrication
    if rec.uncertainty_status != UNCERTAINTY_UNAVAILABLE_ENUM:
        raise ContractValidationError(
            f"Contract Rule 5 violated: uncertainty_status must be {UNCERTAINTY_UNAVAILABLE_ENUM!r}; "
            f"got {rec.uncertainty_status!r}."
        )
    if rec.prediction_interval_lower is not None or rec.prediction_interval_upper is not None:
        raise ContractValidationError(
            "Contract Rule 5 violated: interval bounds must remain null when uncertainty is uncalibrated."
        )

    # Rule 6: National ML Block
    if rec.geography_level == "national" and (
        rec.forecast_status == "GENERATED_ML" or rec.prediction_method == "ml"
    ):
        raise ContractValidationError(
            "Contract Rule 6 violated: national forecasts must never generate ML predictions."
        )

    # Rules 1, 2, 3: Status-specific integrity
    allowed_reason_codes = set(policy.abstention_reason_codes.keys()) if policy is not None else None
    if rec.forecast_status == "ABSTAINED":
        if rec.predicted_value is not None:
            raise ContractValidationError("Contract Rule 1 violated: ABSTAINED record must have predicted_value=None.")
        if not isinstance(rec.abstention_reason_code, str) or not rec.abstention_reason_code:
            raise ContractValidationError("Contract Rule 1 violated: ABSTAINED record requires non-null abstention_reason_code.")
        if allowed_reason_codes is not None and rec.abstention_reason_code not in allowed_reason_codes:
            raise ContractValidationError(
                f"Unknown abstention_reason_code {rec.abstention_reason_code!r} outside policy YAML."
            )
        if rec.eligibility_status == "ELIGIBLE":
            raise ContractValidationError("Contract Rule 1 violated: ABSTAINED record cannot have eligibility_status='ELIGIBLE'.")
        if rec.prediction_method != "none":
            raise ContractValidationError("ABSTAINED record must use prediction_method='none' with no model attribution.")
        if (
            rec.selected_model_or_baseline is not None
            or rec.model_artifact_version is not None
            or rec.artifact_sha256 is not None
            or rec.training_cutoff_date is not None
        ):
            raise ContractValidationError(
                "ABSTAINED record must leave selected_model_or_baseline, artifact, sha256, and training_cutoff_date null."
            )

    elif rec.forecast_status == "GENERATED_ML":
        if rec.prediction_method != "ml":
            raise ContractValidationError("Contract Rule 2 violated: GENERATED_ML requires prediction_method='ml'.")
        if rec.geography_level not in {"district", "state"}:
            raise ContractValidationError("Contract Rule 2 violated: GENERATED_ML restricted to district/state.")
        _require_finite_nonnegative_float(rec.predicted_value, field_name="predicted_value")
        if not isinstance(rec.selected_model_or_baseline, str) or not rec.selected_model_or_baseline:
            raise ContractValidationError("Contract Rule 2 violated: GENERATED_ML requires selected_model_or_baseline.")
        if not isinstance(rec.model_artifact_version, str) or not rec.model_artifact_version:
            raise ContractValidationError("Contract Rule 2 violated: GENERATED_ML requires model_artifact_version.")
        if not isinstance(rec.artifact_sha256, str) or not _SHA256_LOWER_HEX_RE.match(rec.artifact_sha256):
            raise ContractValidationError("Contract Rule 2 violated: GENERATED_ML requires 64-char hex artifact_sha256.")
        if rec.training_cutoff_date not in FROZEN_BATCH2_CUTOFF_DATES:
            raise ContractValidationError(
                f"Contract Rule 2 violated: training_cutoff_date {rec.training_cutoff_date!r} not in {sorted(FROZEN_BATCH2_CUTOFF_DATES)}."
            )
        if rec.abstention_reason_code is not None or rec.eligibility_status != "ELIGIBLE":
            raise ContractValidationError("Contract Rule 2 violated: GENERATED_ML requires ELIGIBLE and abstention_reason_code=None.")
        if rec.routing_status == "BASELINE_PREFERRED":
            raise ContractValidationError("GENERATED_ML cannot be emitted under BASELINE_PREFERRED routing_status.")
        if rec.routing_status == "CONDITIONAL_CANDIDATE":
            if SHADOW_EVAL_LIMITATION_TAG not in rec.known_limitations:
                raise ContractValidationError(
                    "Conditional shadow ML outputs must explicitly carry "
                    f"{SHADOW_EVAL_LIMITATION_TAG!r} in known_limitations."
                )

    else:  # GENERATED_BASELINE
        if rec.prediction_method != "baseline":
            raise ContractValidationError("Contract Rule 3 violated: GENERATED_BASELINE requires prediction_method='baseline'.")
        _require_finite_nonnegative_float(rec.predicted_value, field_name="predicted_value")
        if not isinstance(rec.selected_model_or_baseline, str) or not rec.selected_model_or_baseline:
            raise ContractValidationError("Contract Rule 3 violated: GENERATED_BASELINE requires selected_model_or_baseline.")
        if rec.model_artifact_version is not None or rec.artifact_sha256 is not None:
            raise ContractValidationError(
                "Contract Rule 3 violated: GENERATED_BASELINE must set model_artifact_version=None and artifact_sha256=None."
            )
        _require_iso_date(rec.training_cutoff_date, field_name="training_cutoff_date")
        if rec.abstention_reason_code is not None or rec.eligibility_status != "ELIGIBLE":
            raise ContractValidationError(
                "Contract Rule 3 violated: GENERATED_BASELINE requires ELIGIBLE and abstention_reason_code=None."
            )

    return ForecastOutputRecord(
        forecast_id=rec.forecast_id,
        forecast_origin_date=rec.forecast_origin_date,
        target_date=rec.target_date,
        geography_level=rec.geography_level,
        geography_id=rec.geography_id,
        target_name=rec.target_name,
        forecast_horizon=rec.forecast_horizon,
        predicted_value=None if rec.predicted_value is None else float(rec.predicted_value),
        prediction_method=rec.prediction_method,
        selected_model_or_baseline=rec.selected_model_or_baseline,
        routing_status=rec.routing_status,
        model_artifact_version=rec.model_artifact_version,
        artifact_sha256=rec.artifact_sha256,
        training_cutoff_date=rec.training_cutoff_date,
        forecast_status=rec.forecast_status,
        eligibility_status=rec.eligibility_status,
        abstention_reason_code=rec.abstention_reason_code,
        uncertainty_status=rec.uncertainty_status,
        prediction_interval_lower=rec.prediction_interval_lower,
        prediction_interval_upper=rec.prediction_interval_upper,
        coverage_indicators=cov,
        input_data_quality_indicators=qual,
        known_limitations=tuple(rec.known_limitations),
        policy_version=rec.policy_version,
    )
