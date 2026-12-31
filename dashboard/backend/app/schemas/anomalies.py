"""Pydantic v2 response schemas for Phase 8.3 Anomaly Detection endpoints."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .common import PaginationMeta


class DetectorSpecItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    detector_id: str
    detector_type: str
    pillar: str
    description: str
    watch_floor: float | None
    high_floor: float | None
    critical_floor: float | None


class AnomalyMetadataResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    categories: list[str]
    target_names: list[str]
    severity_tiers: list[str]
    periods: list[str]
    source_views: list[str]
    states: list[str]
    districts_by_state: dict[str, list[str]]
    detectors: list[DetectorSpecItem]
    pillar_weights: dict[str, float]
    calibration_window: str
    validation_window: str
    heldout_window: str
    calibration_locked: bool
    no_refit_verified: bool
    ground_truth_labels_available: bool
    missing_december_enrolment_days: int
    governance_caveats: list[str]


class SeveritySummaryRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    period: str
    geography_level: str
    target_name: str
    total_rows: int
    scorable_rows: int
    scorable_pct: float
    not_scorable_rows: int
    normal_count: int
    watch_count: int
    high_count: int
    critical_count: int
    high_critical_combined_count: int
    high_critical_rate_pct: float


class DetectorSummaryRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    period: str
    grain: str
    target_name: str
    detector_name: str
    total_rows: int
    scorable_rows: int
    scorable_pct: float
    not_scorable_rows: int
    default_high_count: int
    default_low_count: int
    abs_q50: float | None
    abs_q95: float | None
    abs_q98: float | None
    abs_max: float | None


class DecemberDailyPatternRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    date: str
    scorable_rows: int
    watch_count: int
    high_count: int
    critical_count: int
    high_crit_rate_pct: float


class DetectorReliabilityRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    detector_name: str
    grain: str
    nov_bio_demo_scorable_pct: float
    dec_bio_demo_scorable_pct: float
    dec_enroll_scorable_pct: float
    dec_bio_demo_triggered: int
    dec_corroborated_triggers: int
    dec_solo_uncorroborated_triggers: int
    dec_solo_trigger_share_pct: float
    dec_triggers_in_high_or_crit: int


class AnomalySummaryResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    ground_truth_labels_available: bool
    calibration_locked: bool
    severity_rows: list[SeveritySummaryRow]
    detector_rows: list[DetectorSummaryRow]
    daily_december_pattern: list[DecemberDailyPatternRow]
    reliability_rows: list[DetectorReliabilityRow]


class AnomalyAlertRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_view: str
    analysis_status: str
    observation_date: str | None
    geography_level: str
    geography_id: str
    parent_state: str
    target_name: str
    category: str
    severity_tier: str
    combined_score: float | None
    corroborating_pillar_count: int | None
    dominant_direction: str | None
    detector_evidence: dict[str, float | int | bool | str | None]
    low_volume_flag: bool
    multi_district_state_event: bool
    interpretation_caveat: str
    explanation: str


class AnomalyAlertsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_view: str
    data_disclaimer: str
    ground_truth_labels_available: bool
    pagination: PaginationMeta
    alerts: list[AnomalyAlertRecord]


class AnomalySeriesPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    date: str
    raw_value: float | None
    source_observed: bool
    trailing_28d_median: float | None
    severity_tier: str
    combined_anomaly_score: float | None
    rolling_mad_score: float | None
    weekday_mad_score: float | None
    cusum_score: float | None
    two_window_score: float | None
    iforest_percentile: float | None
    iforest_binary_flag: bool | None
    corroborating_pillar_count: int | None
    dominant_direction: str | None
    primary_severity_reason: str | None
    source_quality_note: str | None
    high_or_critical_district_count: int | None
    scorable_district_count: int | None
    multi_district_state_event: bool | None


class AnomalySeriesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    geography_level: str
    geography_id: str
    target_name: str
    category: str
    series_mode: str
    series_note: str
    ground_truth_labels_available: bool
    interpretation_caveat: str
    summary_stats: dict[str, int | float | str | bool | None]
    points: list[AnomalySeriesPoint]
