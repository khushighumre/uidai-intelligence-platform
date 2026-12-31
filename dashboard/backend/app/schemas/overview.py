"""Pydantic response schemas for GET /api/v1/overview."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class DatasetOverviewMetrics(BaseModel):
    """Audited Phases 1-3 ingestion, cleaning, and geographic metrics."""

    model_config = ConfigDict(frozen=True)

    raw_records: int
    cleaned_records: int
    duplicates_removed: int
    quarantined_records: int
    states_uts: int
    districts: int
    operational_events: int
    biometric_events: int
    demographic_events: int
    enrolment_events: int
    reconciliation_checks_passed: int
    reconciliation_checks_total: int
    date_start: str
    date_end: str


class FeatureStoreOverviewMetrics(BaseModel):
    """Verified Phase 3 feature store row dimensions."""

    model_config = ConfigDict(frozen=True)

    district_daily_rows: int
    state_daily_rows: int
    national_daily_rows: int
    district_summary_rows: int


class ForecastComboSnapshot(BaseModel):
    """Compact summary row for one held-out December forecasting comparison."""

    model_config = ConfigDict(frozen=True)

    combination_key: str
    geography_level: str
    target_name: str
    forecast_horizon: int
    ml_config_id: str
    baseline_name: str
    ml_test_wape: float
    baseline_test_wape: float
    wape_delta_pp: float
    ml_beats_baseline: bool


class ForecastingOverviewSnapshot(BaseModel):
    """Verified Phase 5 forecasting benchmarks and Phase 5.5 policy status."""

    model_config = ConfigDict(frozen=True)

    targets: list[str]
    horizons: list[int]
    tier1_districts: int
    eligible_states: int
    national_reference_included: bool
    december_heldout_observations: int
    total_comparisons: int
    ml_wins_count: int
    baseline_wins_count: int
    excluded_from_ml: list[str]
    decision_policy_status: str
    policy_production_active: bool
    comparisons: list[ForecastComboSnapshot]


class AnomalyOverviewSnapshot(BaseModel):
    """Verified Phase 6 anomaly detection implementation and governance snapshot."""

    model_config = ConfigDict(frozen=True)

    statistical_detectors: list[str]
    isolation_forest_levels: list[str]
    district_model_id: str
    state_model_id: str
    calibration_window: str
    validation_window: str
    heldout_window: str
    calibration_locked: bool
    no_refit_verified: bool
    ground_truth_labels_available: bool
    synthetic_benchmark_distinction: str
    district_iforest_synthetic_roc_auc: float
    district_iforest_synthetic_pr_auc: float
    dec_district_bio_high_crit: int
    dec_district_demo_high_crit: int
    dec_district_enroll_high_crit: int


class ArchitectureStageItem(BaseModel):
    """Verified architectural stage for overview pipeline visualization."""

    model_config = ConfigDict(frozen=True)

    stage_order: int
    id: str
    title: str
    subtitle: str
    metric_badge: str


class MonthlyCoveragePoint(BaseModel):
    """Monthly Mar-Dec reporting regime record."""

    model_config = ConfigDict(frozen=True)

    year_month: str
    calendar_days: int
    union_reporting_dates: int
    biometric_reporting_dates: int
    demographic_reporting_dates: int
    enrolment_reporting_dates: int
    total_bio: int | None
    total_demo: int | None
    total_enroll: int | None
    total_operations: int | None
    reporting_coverage_pct: float
    cadence_regime: str


class NationalDailyPoint(BaseModel):
    """Daily national operational volume point preserving missing sources as null."""

    model_config = ConfigDict(frozen=True)

    date: str
    total_bio: int | None
    total_demo: int | None
    total_enroll: int | None
    total_operations: int | None
    observed_source_count: int


class GovernanceAndLimitationsSummary(BaseModel):
    """Explicit missing-data, policy, and known-limitation governance block."""

    model_config = ConfigDict(frozen=True)

    data_coverage_summary: str
    missing_data_handling: str
    research_only_policy_status: str
    production_active: bool
    known_limitations: list[str]


class OverviewResponse(BaseModel):
    """Complete artifact-backed overview response for Phase 8.2 dashboard."""

    model_config = ConfigDict(frozen=True)

    product_name: str
    platform_description: str
    research_only_notice: str
    backend_status: str
    generated_utc: str
    dataset: DatasetOverviewMetrics
    feature_store: FeatureStoreOverviewMetrics
    forecasting: ForecastingOverviewSnapshot
    anomaly_detection: AnomalyOverviewSnapshot
    architecture_stages: list[ArchitectureStageItem]
    coverage_regimes: list[MonthlyCoveragePoint]
    national_daily_series: list[NationalDailyPoint]
    governance: GovernanceAndLimitationsSummary
