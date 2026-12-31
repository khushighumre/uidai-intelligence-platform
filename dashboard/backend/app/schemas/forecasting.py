"""Pydantic v2 response schemas for Phase 8.3 Forecasting endpoints."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .common import PaginationMeta


class ForecastGeographyOption(BaseModel):
    model_config = ConfigDict(frozen=True)

    geography_level: str
    geography_id: str
    parent_state: str
    district_name: str | None
    cohort_eligible: bool
    cohort_tier: str
    sep_dec_union_days: int
    sep_dec_bio_days: int
    sep_dec_demo_days: int


class ForecastRoutingRuleSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    combination_key: str
    geography_level: str
    target_name: str
    forecast_horizon: int
    frozen_ml_config_id: str
    frozen_ml_model_family: str
    frozen_ml_cutoff: str
    frozen_baseline_winner: str
    routing_status: str
    active_routed_method: str
    active_routed_model: str
    evidence_strength: str
    key_limitations: str


class ForecastSplitPurgeItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_name: str
    forecast_horizon: int
    geography_level: str
    origin_split: str
    total_rows: int
    eligible_origin_rows: int
    purged_validation_dec_overlap_rows: int
    scorable_observed_targets: int
    min_origin_date: str | None
    max_origin_date: str | None
    min_target_date: str | None
    max_target_date: str | None


class ForecastMetadataResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    targets: list[str]
    horizons: list[int]
    geography_levels: list[str]
    splits: list[str]
    baseline_models: list[str]
    states: list[str]
    geographies: list[ForecastGeographyOption]
    routing_matrix: list[ForecastRoutingRuleSummary]
    split_purge_summary: list[ForecastSplitPurgeItem]
    decision_policy_status: str
    production_active: bool
    uncertainty_status: str
    important_limitations: list[str]


class ForecastMetricDefinition(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric: str
    definition: str


class ForecastSummaryRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    combination_key: str
    split: str
    geography_level: str
    target_name: str
    forecast_horizon: int
    ml_config_id: str | None
    ml_model_family: str | None
    loaded_cutoff: str | None
    baseline_name: str
    scored_rows: int
    prediction_coverage_pct: float
    ml_wape: float | None
    baseline_wape: float
    wape_delta_pp: float | None
    ml_mae: float | None
    baseline_mae: float
    ml_rmse: float | None
    baseline_rmse: float
    ml_bias: float | None
    baseline_bias: float | None
    ml_beats_baseline: bool | None
    active_policy_route: str | None


class ForecastSummaryResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    split: str
    total_rows: int
    ml_wins_count: int
    ml_comparisons_count: int
    production_active: bool
    metric_definitions: list[ForecastMetricDefinition]
    rows: list[ForecastSummaryRow]
    national_baseline_rows: list[ForecastSummaryRow]


class ForecastSeriesPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    forecast_origin_date: str
    target_date: str
    actual_value: float | None
    ml_predicted: float | None
    baseline_predicted: float | None
    ml_abs_error: float | None
    baseline_abs_error: float | None
    ml_config_id: str | None
    baseline_name: str | None
    target_observed: bool
    loaded_cutoff: str | None


class ForecastSeriesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    geography_level: str
    geography_id: str
    cohort_tier: str
    target_name: str
    forecast_horizon: int
    split: str
    active_policy_route: str
    ml_config_id: str | None
    baseline_name: str | None
    uncertainty_status: str
    production_active: bool
    ml_available_for_scope: bool
    note: str
    summary_metrics: dict[str, float | int | str | None]
    points: list[ForecastSeriesPoint]


class ForecastComparisonRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    geography_level: str
    target_name: str
    forecast_horizon: int
    geography_id: str
    parent_state: str
    error_volume_rank: int
    scored_rows: int
    actual_sum: float
    ml_mae: float
    ml_wape: float | None
    ml_bias: float
    baseline_mae: float
    baseline_wape: float | None
    wape_delta_pp: float | None
    share_of_combo_actual_pct: float
    low_volume_warning: bool


class CandidateModelComparisonRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_name: str
    forecast_horizon: int
    geography_level: str
    ml_rank_in_combo: int
    is_selected_ml_model: bool
    config_id: str
    model_family: str
    val_rows: int
    ml_val_wape: float | None
    baseline_selected_model: str
    baseline_val_wape: float | None
    ml_vs_baseline_wape_delta_pp: float | None
    beats_baseline_on_val_wape: bool


class ForecastComparisonResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    pagination: PaginationMeta
    geography_rows: list[ForecastComparisonRow]
    candidate_models: list[CandidateModelComparisonRow]
