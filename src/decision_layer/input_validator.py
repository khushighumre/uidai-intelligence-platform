"""Input schema, cohort eligibility, history gate, and finiteness validation (Phase 5.5.2 Batch C).

Strictly preserves NaN vs observed-zero semantics, validates optional target integrity
only when target fields are supplied, never invents low-volume proxies from future/December
data, and delegates schema/finiteness/forbidden-column checks to `src.forecasting.ml_features`
and `src.forecasting.ml_preprocessing` without duplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.decision_layer.policy_loader import DecisionPolicyBundle
from src.forecasting.ml_features import (
    FORBIDDEN_LEAKY_COLUMNS,
    ML_ALL_PREDICTOR_COLUMNS,
    ML_NUMERIC_PREDICTOR_COLUMNS,
    extract_parent_state,
    validate_no_forbidden_columns,
    validate_numerical_finiteness,
    validate_target_integrity,
)
from src.forecasting.ml_preprocessing import validate_predictor_matrix_schema

_UNSET = object()


class RequestValidationError(ValueError):
    """Raised on structurally malformed request dates or origin/target-date misalignments."""


@dataclass(frozen=True)
class LowVolumeAssessment:
    """Explicit pre-origin low-volume evaluation without invented proxies."""

    is_low_volume_geography_flag: bool
    low_volume_status_verified: bool
    provenance: str
    reference_sum: float | None = None
    threshold: float = 500.0


@dataclass(frozen=True)
class InputDataQualitySummary:
    """Causal pre-origin missingness and zero-history indicators preserved without coercion."""

    hist_at_t_is_observed: bool
    hist_at_t_minus_7_is_observed: bool
    days_since_last_obs: int | None
    input_has_missing_lags: bool
    input_has_nonfinite_values: bool
    zero_history_values_count_30d: int | None
    origin_obs_count_trailing_30d: int | None


@dataclass(frozen=True)
class ForecastRequest:
    """Single-entity forecast request payload entering Phase 5.5.2 decision gates."""

    geography_level: Any
    geography_id: Any
    target_name: Any
    forecast_horizon: Any
    forecast_origin_date: Any
    target_date: Any = None
    predictors: pd.DataFrame | Mapping[str, Any] | None = None
    history_series: pd.Series | None = None
    origin_obs_count_trailing_30d: int | None = None
    target_observed: Any = _UNSET
    target_value: Any = _UNSET
    low_volume_reference_sum: float | None = None
    low_volume_reference_source: str | None = None
    is_low_volume_geography_override: bool | None = None
    method_override: str | None = None
    requested_model_or_baseline: str | None = None


@dataclass(frozen=True)
class InputValidationResult:
    """Structured gate outcome distinguishing ELIGIBLE requests from deterministic abstentions."""

    eligible: bool
    eligibility_status: str
    abstention_reason_code: str | None
    detail: str
    geography_level: str | None
    geography_id: str | None
    target_name: str | None
    forecast_horizon: int | None
    forecast_origin_date: pd.Timestamp
    target_date: pd.Timestamp | None
    predictor_frame: pd.DataFrame | None
    predictors_validated: bool
    target_fields_supplied: bool
    quality_summary: InputDataQualitySummary
    low_volume_assessment: LowVolumeAssessment
    limitations: tuple[str, ...]

    @property
    def forecast_origin_date_str(self) -> str:
        return self.forecast_origin_date.strftime("%Y-%m-%d")

    @property
    def target_date_str(self) -> str | None:
        return None if self.target_date is None else self.target_date.strftime("%Y-%m-%d")


def _parse_exact_int_horizon(raw_horizon: Any) -> int | None:
    if raw_horizon is None or isinstance(raw_horizon, (bool, np.bool_)):
        return None
    if isinstance(raw_horizon, (int, np.integer)):
        return int(raw_horizon)
    if isinstance(raw_horizon, (float, np.floating)):
        if not np.isfinite(raw_horizon) or np.floor(raw_horizon) != raw_horizon:
            return None
        return int(raw_horizon)
    if isinstance(raw_horizon, str):
        text = raw_horizon.strip()
        if not text:
            return None
        try:
            parsed = int(text)
        except ValueError:
            return None
        return parsed
    return None


def _parse_origin_date(raw_date: Any) -> pd.Timestamp:
    if raw_date is None or isinstance(raw_date, (bool, np.bool_)):
        raise RequestValidationError(f"Invalid forecast_origin_date: {raw_date!r}.")
    try:
        ts = pd.Timestamp(raw_date)
    except (TypeError, ValueError) as exc:
        raise RequestValidationError(f"Unable to parse forecast_origin_date {raw_date!r}: {exc}") from exc
    if pd.isna(ts):
        raise RequestValidationError(f"forecast_origin_date cannot be NaT/null: {raw_date!r}.")
    return ts.normalize()


def _validate_target_alignment(
    origin_ts: pd.Timestamp,
    horizon: int | None,
    raw_target_date: Any,
) -> pd.Timestamp | None:
    if horizon is None:
        return None
    expected_target = origin_ts + pd.Timedelta(days=int(horizon))
    if raw_target_date is None:
        return expected_target
    if isinstance(raw_target_date, (bool, np.bool_)):
        raise RequestValidationError(f"Invalid target_date: {raw_target_date!r}.")
    try:
        parsed_target = pd.Timestamp(raw_target_date)
    except (TypeError, ValueError) as exc:
        raise RequestValidationError(f"Unable to parse target_date {raw_target_date!r}: {exc}") from exc
    if pd.isna(parsed_target):
        raise RequestValidationError("target_date cannot be NaT when explicitly supplied.")
    parsed_target = parsed_target.normalize()
    if parsed_target != expected_target:
        raise RequestValidationError(
            f"Forecast date alignment violation: target_date={parsed_target.strftime('%Y-%m-%d')} "
            f"!= forecast_origin_date ({origin_ts.strftime('%Y-%m-%d')}) + {int(horizon)}d "
            f"({expected_target.strftime('%Y-%m-%d')})."
        )
    return expected_target


def _coerce_predictor_frame(predictors: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
    if isinstance(predictors, pd.DataFrame):
        if len(predictors) != 1:
            raise RequestValidationError(
                f"Expected single-row predictor DataFrame for decision validation; got {len(predictors)} rows."
            )
        return predictors.copy()
    if isinstance(predictors, Mapping):
        return pd.DataFrame([dict(predictors)])
    raise RequestValidationError(
        f"Unsupported predictors payload type {type(predictors).__name__}; expected single-row DataFrame or Mapping."
    )


def _assess_low_volume(
    request: ForecastRequest,
    policy: DecisionPolicyBundle,
) -> LowVolumeAssessment:
    threshold = float(policy.low_volume_wape_warning_actual_sum_threshold)
    source = None if request.low_volume_reference_source is None else request.low_volume_reference_source.strip()

    if request.low_volume_reference_sum is not None:
        if not source:
            raise RequestValidationError(
                "low_volume_reference_source provenance must be documented when supplying low_volume_reference_sum."
            )
        if isinstance(request.low_volume_reference_sum, (bool, np.bool_)):
            raise RequestValidationError("low_volume_reference_sum must be a finite non-negative float, not bool.")
        ref_sum = float(request.low_volume_reference_sum)
        if not np.isfinite(ref_sum) or ref_sum < 0.0:
            raise RequestValidationError(
                f"low_volume_reference_sum must be finite and >= 0.0; got {request.low_volume_reference_sum!r}."
            )
        return LowVolumeAssessment(
            is_low_volume_geography_flag=bool(ref_sum < threshold),
            low_volume_status_verified=True,
            provenance=source,
            reference_sum=ref_sum,
            threshold=threshold,
        )

    if request.is_low_volume_geography_override is not None:
        if not isinstance(request.is_low_volume_geography_override, (bool, np.bool_)):
            raise RequestValidationError("is_low_volume_geography_override must be boolean when provided.")
        if not source:
            raise RequestValidationError(
                "low_volume_reference_source provenance must be documented when supplying is_low_volume_geography_override."
            )
        return LowVolumeAssessment(
            is_low_volume_geography_flag=bool(request.is_low_volume_geography_override),
            low_volume_status_verified=True,
            provenance=source,
            reference_sum=None,
            threshold=threshold,
        )

    # Unavailable without future/December leakage: preserve boolean field without inventing proxies
    return LowVolumeAssessment(
        is_low_volume_geography_flag=False,
        low_volume_status_verified=False,
        provenance="unavailable_not_evaluated",
        reference_sum=None,
        threshold=threshold,
    )


def _validate_optional_target_fields(request: ForecastRequest) -> tuple[bool, tuple[str, str] | None]:
    has_obs = request.target_observed is not _UNSET
    has_val = request.target_value is not _UNSET
    if not has_obs and not has_val:
        return False, None

    if has_obs != has_val:
        return True, (
            "INELIGIBLE_MISSING_OR_INVALID_FEATURES",
            "NEGATIVE_OR_INVALID_OBSERVED_TARGET",
        )

    probe = pd.DataFrame(
        {
            "target_observed": [request.target_observed],
            "target_value": [request.target_value],
        }
    )
    try:
        validate_target_integrity(probe)
    except ValueError:
        return True, (
            "INELIGIBLE_MISSING_OR_INVALID_FEATURES",
            "NEGATIVE_OR_INVALID_OBSERVED_TARGET",
        )
    return True, None


def _evaluate_causal_history_stats(
    history_series: pd.Series | None,
    origin_ts: pd.Timestamp,
    lookback_days: int,
) -> tuple[int | None, int | None, str | None, str | None]:
    """Return `(obs_count_30d, zero_count_30d, error_status, error_code)` using strictly dates <= origin."""
    if history_series is None:
        return None, None, None, None

    if not isinstance(history_series, pd.Series):
        raise RequestValidationError("history_series must be a pandas Series indexed by calendar date.")

    s = history_series.copy()
    try:
        s.index = pd.to_datetime(s.index, errors="raise").normalize()
    except (TypeError, ValueError) as exc:
        raise RequestValidationError(f"history_series index must contain valid calendar dates: {exc}") from exc

    # Strictly filter causal observations <= origin_ts; future entries cannot alter history gates
    s = s.loc[s.index <= origin_ts].sort_index()
    if s.empty:
        return 0, 0, None, None

    # Validate non-null entries are finite and non-negative while preserving NaN gaps
    non_null = s.dropna()
    if not non_null.empty:
        if any(isinstance(v, (bool, np.bool_)) for v in non_null.tolist()):
            return None, None, "INELIGIBLE_MISSING_OR_INVALID_FEATURES", "NEGATIVE_OR_INVALID_OBSERVED_TARGET"
        try:
            vals = pd.to_numeric(non_null, errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError):
            return None, None, "INELIGIBLE_MISSING_OR_INVALID_FEATURES", "NEGATIVE_OR_INVALID_OBSERVED_TARGET"

        if np.isinf(vals).any():
            return None, None, "INELIGIBLE_MISSING_OR_INVALID_FEATURES", "NON_FINITE_FEATURE_VALUE"
        if (vals < 0.0).any():
            return None, None, "INELIGIBLE_MISSING_OR_INVALID_FEATURES", "NEGATIVE_OR_INVALID_OBSERVED_TARGET"

    window_start = origin_ts - pd.Timedelta(days=int(lookback_days) - 1)
    window = s.loc[(s.index >= window_start) & (s.index <= origin_ts)].dropna()
    # Deduplicate by unique calendar date if duplicate timestamps occurred
    window_unique = window.groupby(level=0).last()
    obs_30d = int(len(window_unique))
    zeros_30d = int((pd.to_numeric(window_unique, errors="coerce") == 0.0).sum())
    return obs_30d, zeros_30d, None, None


def _build_abstain_result(
    *,
    eligibility_status: str,
    reason_code: str,
    detail: str,
    geography_level: str | None,
    geography_id: str | None,
    target_name: str | None,
    forecast_horizon: int | None,
    origin_ts: pd.Timestamp,
    target_date: pd.Timestamp | None,
    predictor_frame: pd.DataFrame | None = None,
    predictors_validated: bool = False,
    target_fields_supplied: bool = False,
    quality_summary: InputDataQualitySummary,
    low_volume_assessment: LowVolumeAssessment,
    limitations: tuple[str, ...] = (),
) -> InputValidationResult:
    base_lims = list(limitations)
    if not low_volume_assessment.low_volume_status_verified:
        tag = "low_volume_status_unavailable_not_verified"
        if tag not in base_lims:
            base_lims.append(tag)
    return InputValidationResult(
        eligible=False,
        eligibility_status=eligibility_status,
        abstention_reason_code=reason_code,
        detail=detail,
        geography_level=geography_level,
        geography_id=geography_id,
        target_name=target_name,
        forecast_horizon=forecast_horizon,
        forecast_origin_date=origin_ts,
        target_date=target_date,
        predictor_frame=predictor_frame,
        predictors_validated=predictors_validated,
        target_fields_supplied=target_fields_supplied,
        quality_summary=quality_summary,
        low_volume_assessment=low_volume_assessment,
        limitations=tuple(base_lims),
    )


def _extract_quality_from_frame(
    pred_df: pd.DataFrame | None,
    obs_30d: int | None,
    zeros_30d: int | None,
    *,
    nonfinite_detected: bool = False,
) -> InputDataQualitySummary:
    if pred_df is None or pred_df.empty:
        return InputDataQualitySummary(
            hist_at_t_is_observed=False,
            hist_at_t_minus_7_is_observed=False,
            days_since_last_obs=None,
            input_has_missing_lags=True,
            input_has_nonfinite_values=nonfinite_detected,
            zero_history_values_count_30d=zeros_30d,
            origin_obs_count_trailing_30d=obs_30d,
        )
    row = pred_df.iloc[0]
    hist_t_obs = bool(row["hist_at_t_is_observed"]) if "hist_at_t_is_observed" in pred_df.columns and pd.notna(row["hist_at_t_is_observed"]) else False
    hist_t7_obs = bool(row["hist_at_t_minus_7_is_observed"]) if "hist_at_t_minus_7_is_observed" in pred_df.columns and pd.notna(row["hist_at_t_minus_7_is_observed"]) else False
    raw_days = row.get("days_since_last_obs") if "days_since_last_obs" in pred_df.columns else None
    days_since = int(raw_days) if raw_days is not None and pd.notna(raw_days) and np.isfinite(float(raw_days)) else None
    lag_cols = ("hist_at_t", "hist_at_t_minus_1", "hist_at_t_minus_7", "hist_at_t_minus_14")
    has_missing_lags = any(c not in pred_df.columns or pd.isna(row[c]) for c in lag_cols)
    return InputDataQualitySummary(
        hist_at_t_is_observed=hist_t_obs,
        hist_at_t_minus_7_is_observed=hist_t7_obs,
        days_since_last_obs=days_since,
        input_has_missing_lags=has_missing_lags,
        input_has_nonfinite_values=nonfinite_detected,
        zero_history_values_count_30d=zeros_30d,
        origin_obs_count_trailing_30d=obs_30d,
    )


def validate_forecast_request(
    request: ForecastRequest,
    policy: DecisionPolicyBundle,
    *,
    require_predictors: bool = True,
) -> InputValidationResult:
    """Validate request context, scope, geography cohort, 14/30d history, and 26-predictor integrity."""
    origin_ts = _parse_origin_date(request.forecast_origin_date)
    low_volume = _assess_low_volume(request, policy)
    empty_quality = _extract_quality_from_frame(None, request.origin_obs_count_trailing_30d, None)

    target_name = None if request.target_name is None else str(request.target_name)
    parsed_horizon = _parse_exact_int_horizon(request.forecast_horizon)
    geo_level = None if request.geography_level is None else str(request.geography_level)
    geo_id = None if request.geography_id is None else str(request.geography_id)

    # Target date alignment checked even if horizon happens to be out of approved set
    target_ts = _validate_target_alignment(origin_ts, parsed_horizon, request.target_date)

    # 1. Scope gates: target, horizon, grain
    if target_name not in policy.supported_scope.approved_targets:
        return _build_abstain_result(
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
            reason_code="UNKNOWN_TARGET",
            detail=f"Target {request.target_name!r} is outside approved targets {policy.supported_scope.approved_targets}.",
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            quality_summary=empty_quality,
            low_volume_assessment=low_volume,
        )

    if parsed_horizon is None or parsed_horizon not in policy.supported_scope.approved_horizons:
        return _build_abstain_result(
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
            reason_code="UNKNOWN_HORIZON",
            detail=f"Horizon {request.forecast_horizon!r} is outside approved horizons {policy.supported_scope.approved_horizons}.",
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            quality_summary=empty_quality,
            low_volume_assessment=low_volume,
        )

    approved_grains = (*policy.supported_scope.approved_ml_or_hybrid_grains, *policy.supported_scope.baseline_only_grains)
    if geo_level not in approved_grains:
        return _build_abstain_result(
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
            reason_code="UNKNOWN_GRAIN",
            detail=f"Geography level {request.geography_level!r} is outside {approved_grains}.",
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            quality_summary=empty_quality,
            low_volume_assessment=low_volume,
        )

    # 2. Geography registry and authoritative cohort gates
    if not geo_id:
        return _build_abstain_result(
            eligibility_status="INELIGIBLE_GEOGRAPHY_COHORT",
            reason_code="UNKNOWN_GEOGRAPHY_ID",
            detail="geography_id cannot be empty.",
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            quality_summary=empty_quality,
            low_volume_assessment=low_volume,
        )

    geo_entry = policy.get_geography_entry(geography_level=geo_level, geography_id=geo_id)
    if geo_entry is None:
        return _build_abstain_result(
            eligibility_status="INELIGIBLE_GEOGRAPHY_COHORT",
            reason_code="UNKNOWN_GEOGRAPHY_ID",
            detail=f"Geography ({geo_level!r}, {geo_id!r}) absent from canonical eligibility registry.",
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            quality_summary=empty_quality,
            low_volume_assessment=low_volume,
        )

    if geo_level == "district" and (
        not geo_entry.cohort_eligible
        or geo_entry.cohort_tier != policy.supported_scope.district_cohort_rule.authoritative_district_tier
    ):
        return _build_abstain_result(
            eligibility_status="INELIGIBLE_GEOGRAPHY_COHORT",
            reason_code="EXCLUDED_DISTRICT_COHORT",
            detail=(
                f"District {geo_id!r} excluded from 759 sufficiently_observed cohort "
                f"(tier={geo_entry.cohort_tier!r}, reason={geo_entry.cohort_exclusion_reason!r})."
            ),
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            quality_summary=empty_quality,
            low_volume_assessment=low_volume,
            limitations=("district_outside_759_sufficiently_observed_cohort",),
        )

    if not geo_entry.cohort_eligible:
        return _build_abstain_result(
            eligibility_status="INELIGIBLE_GEOGRAPHY_COHORT",
            reason_code="UNKNOWN_GEOGRAPHY_ID",
            detail=f"Geography ({geo_level!r}, {geo_id!r}) is marked cohort_eligible=False.",
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            quality_summary=empty_quality,
            low_volume_assessment=low_volume,
        )

    # 3. Optional target metadata validation (only when target-related fields are supplied)
    target_supplied, target_err = _validate_optional_target_fields(request)
    if target_err is not None:
        return _build_abstain_result(
            eligibility_status=target_err[0],
            reason_code=target_err[1],
            detail="Supplied target_observed/target_value violates strict missing-vs-zero target integrity.",
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            target_fields_supplied=True,
            quality_summary=empty_quality,
            low_volume_assessment=low_volume,
        )

    # 4. Predictor matrix schema, forbidden features, and finiteness checks (preserving NaN lags)
    pred_df: pd.DataFrame | None = None
    predictors_validated = False
    if request.predictors is None:
        if require_predictors:
            return _build_abstain_result(
                eligibility_status="INELIGIBLE_MISSING_OR_INVALID_FEATURES",
                reason_code="MISSING_REQUIRED_FEATURES",
                detail="Required 26-column causal predictor payload was not supplied.",
                geography_level=geo_level,
                geography_id=geo_id,
                target_name=target_name,
                forecast_horizon=parsed_horizon,
                origin_ts=origin_ts,
                target_date=target_ts,
                target_fields_supplied=target_supplied,
                quality_summary=empty_quality,
                low_volume_assessment=low_volume,
            )
    else:
        pred_df = _coerce_predictor_frame(request.predictors)
        cols = list(pred_df.columns)

        missing_cols = [c for c in ML_ALL_PREDICTOR_COLUMNS if c not in cols]
        forbidden_present = [
            c for c in cols if c in FORBIDDEN_LEAKY_COLUMNS or c in policy.supported_scope.forbidden_ml_features
        ]
        # Check missing required columns first, then forbidden/schema mismatches
        if missing_cols:
            return _build_abstain_result(
                eligibility_status="INELIGIBLE_MISSING_OR_INVALID_FEATURES",
                reason_code="MISSING_REQUIRED_FEATURES",
                detail=f"Missing required causal predictor column(s): {missing_cols}.",
                geography_level=geo_level,
                geography_id=geo_id,
                target_name=target_name,
                forecast_horizon=parsed_horizon,
                origin_ts=origin_ts,
                target_date=target_ts,
                predictor_frame=None,
                target_fields_supplied=target_supplied,
                quality_summary=_extract_quality_from_frame(pred_df, request.origin_obs_count_trailing_30d, None),
                low_volume_assessment=low_volume,
            )

        if forbidden_present:
            return _build_abstain_result(
                eligibility_status="INELIGIBLE_MISSING_OR_INVALID_FEATURES",
                reason_code="FEATURE_SCHEMA_MISMATCH",
                detail=f"Forbidden leakage/target column(s) present in predictors: {forbidden_present}.",
                geography_level=geo_level,
                geography_id=geo_id,
                target_name=target_name,
                forecast_horizon=parsed_horizon,
                origin_ts=origin_ts,
                target_date=target_ts,
                predictor_frame=None,
                target_fields_supplied=target_supplied,
                quality_summary=_extract_quality_from_frame(pred_df, request.origin_obs_count_trailing_30d, None),
                low_volume_assessment=low_volume,
            )

        try:
            validate_no_forbidden_columns(cols)
            validate_predictor_matrix_schema(pred_df, expected_columns=ML_ALL_PREDICTOR_COLUMNS)
        except ValueError as exc:
            return _build_abstain_result(
                eligibility_status="INELIGIBLE_MISSING_OR_INVALID_FEATURES",
                reason_code="FEATURE_SCHEMA_MISMATCH",
                detail=str(exc),
                geography_level=geo_level,
                geography_id=geo_id,
                target_name=target_name,
                forecast_horizon=parsed_horizon,
                origin_ts=origin_ts,
                target_date=target_ts,
                predictor_frame=None,
                target_fields_supplied=target_supplied,
                quality_summary=_extract_quality_from_frame(pred_df, request.origin_obs_count_trailing_30d, None),
                low_volume_assessment=low_volume,
            )

        try:
            validate_numerical_finiteness(
                pred_df,
                ML_NUMERIC_PREDICTOR_COLUMNS,
                allow_nan=True,
                context="predictors",
            )
        except ValueError as exc:
            return _build_abstain_result(
                eligibility_status="INELIGIBLE_MISSING_OR_INVALID_FEATURES",
                reason_code="NON_FINITE_FEATURE_VALUE",
                detail=str(exc),
                geography_level=geo_level,
                geography_id=geo_id,
                target_name=target_name,
                forecast_horizon=parsed_horizon,
                origin_ts=origin_ts,
                target_date=target_ts,
                predictor_frame=None,
                target_fields_supplied=target_supplied,
                quality_summary=_extract_quality_from_frame(
                    pred_df,
                    request.origin_obs_count_trailing_30d,
                    None,
                    nonfinite_detected=True,
                ),
                low_volume_assessment=low_volume,
            )

        # Verify geographic predictor identifiers agree with request context
        if str(pred_df["geography_id"].iloc[0]) != geo_id:
            return _build_abstain_result(
                eligibility_status="INELIGIBLE_MISSING_OR_INVALID_FEATURES",
                reason_code="FEATURE_SCHEMA_MISMATCH",
                detail=f"Predictor geography_id {pred_df['geography_id'].iloc[0]!r} != request geography_id {geo_id!r}.",
                geography_level=geo_level,
                geography_id=geo_id,
                target_name=target_name,
                forecast_horizon=parsed_horizon,
                origin_ts=origin_ts,
                target_date=target_ts,
                target_fields_supplied=target_supplied,
                quality_summary=_extract_quality_from_frame(pred_df, request.origin_obs_count_trailing_30d, None),
                low_volume_assessment=low_volume,
            )

        if geo_level in ("district", "state"):
            expected_state = str(extract_parent_state(pd.Series([geo_id]), pd.Series([geo_level])).iloc[0])
            if str(pred_df["parent_state"].iloc[0]) != expected_state:
                return _build_abstain_result(
                    eligibility_status="INELIGIBLE_MISSING_OR_INVALID_FEATURES",
                    reason_code="FEATURE_SCHEMA_MISMATCH",
                    detail=f"Predictor parent_state {pred_df['parent_state'].iloc[0]!r} != expected {expected_state!r}.",
                    geography_level=geo_level,
                    geography_id=geo_id,
                    target_name=target_name,
                    forecast_horizon=parsed_horizon,
                    origin_ts=origin_ts,
                    target_date=target_ts,
                    target_fields_supplied=target_supplied,
                    quality_summary=_extract_quality_from_frame(pred_df, request.origin_obs_count_trailing_30d, None),
                    low_volume_assessment=low_volume,
                )

        predictors_validated = True

    # 5. Causal history & trailing 30-day >= 14 observed days gate (uniform across district/state/national)
    gate = policy.supported_scope.origin_history_gate
    hist_obs_30d, zeros_30d, hist_err_status, hist_err_code = _evaluate_causal_history_stats(
        request.history_series,
        origin_ts,
        gate.lookback_calendar_days,
    )
    if hist_err_status is not None and hist_err_code is not None:
        return _build_abstain_result(
            eligibility_status=hist_err_status,
            reason_code=hist_err_code,
            detail="Causal history_series contains invalid/negative or non-finite values.",
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            predictor_frame=pred_df if predictors_validated else None,
            predictors_validated=predictors_validated,
            target_fields_supplied=target_supplied,
            quality_summary=_extract_quality_from_frame(
                pred_df,
                hist_obs_30d,
                zeros_30d,
                nonfinite_detected=(hist_err_code == "NON_FINITE_FEATURE_VALUE"),
            ),
            low_volume_assessment=low_volume,
        )

    effective_obs_30d = request.origin_obs_count_trailing_30d
    if hist_obs_30d is not None:
        if effective_obs_30d is not None and int(effective_obs_30d) != hist_obs_30d:
            raise RequestValidationError(
                f"Inconsistent origin_obs_count_trailing_30d ({effective_obs_30d}) vs history_series count ({hist_obs_30d})."
            )
        effective_obs_30d = hist_obs_30d
    elif effective_obs_30d is None and pred_df is not None and pd.notna(pred_df["trailing_30d_obs_count"].iloc[0]):
        raw_cnt = float(pred_df["trailing_30d_obs_count"].iloc[0])
        if np.floor(raw_cnt) == raw_cnt and raw_cnt >= 0:
            effective_obs_30d = int(raw_cnt)

    quality = _extract_quality_from_frame(pred_df, effective_obs_30d, zeros_30d)

    if effective_obs_30d is None or isinstance(effective_obs_30d, (bool, np.bool_)) or int(effective_obs_30d) < 0:
        return _build_abstain_result(
            eligibility_status="INELIGIBLE_INSUFFICIENT_HISTORY",
            reason_code="INSUFFICIENT_ORIGIN_HISTORY",
            detail="Missing or invalid trailing 30-day observed day count.",
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            predictor_frame=pred_df if predictors_validated else None,
            predictors_validated=predictors_validated,
            target_fields_supplied=target_supplied,
            quality_summary=quality,
            low_volume_assessment=low_volume,
        )

    if int(effective_obs_30d) < gate.min_observed_target_days_in_trailing_30d:
        return _build_abstain_result(
            eligibility_status="INELIGIBLE_INSUFFICIENT_HISTORY",
            reason_code="INSUFFICIENT_ORIGIN_HISTORY",
            detail=(
                f"Unit has {int(effective_obs_30d)} observed target days in trailing {gate.lookback_calendar_days}d "
                f"window [t-29, t]; minimum required is {gate.min_observed_target_days_in_trailing_30d}."
            ),
            geography_level=geo_level,
            geography_id=geo_id,
            target_name=target_name,
            forecast_horizon=parsed_horizon,
            origin_ts=origin_ts,
            target_date=target_ts,
            predictor_frame=pred_df if predictors_validated else None,
            predictors_validated=predictors_validated,
            target_fields_supplied=target_supplied,
            quality_summary=quality,
            low_volume_assessment=low_volume,
        )

    limitations: list[str] = ["event_volume_not_unique_individuals", "no_calibrated_uncertainty"]
    if not low_volume.low_volume_status_verified:
        limitations.append("low_volume_status_unavailable_not_verified")

    return InputValidationResult(
        eligible=True,
        eligibility_status="ELIGIBLE",
        abstention_reason_code=None,
        detail="Request satisfied scope, cohort, history, and predictor integrity gates.",
        geography_level=geo_level,
        geography_id=geo_id,
        target_name=target_name,
        forecast_horizon=parsed_horizon,
        forecast_origin_date=origin_ts,
        target_date=target_ts,
        predictor_frame=pred_df if predictors_validated else None,
        predictors_validated=predictors_validated,
        target_fields_supplied=target_supplied,
        quality_summary=quality,
        low_volume_assessment=low_volume,
        limitations=tuple(limitations),
    )
