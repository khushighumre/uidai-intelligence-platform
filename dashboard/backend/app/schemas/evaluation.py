"""Pydantic v2 response schemas for Phase 8.3 Evaluation & Robustness endpoints."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ForecastingComboEvaluationItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    combination_key: str
    geography_level: str
    target_name: str
    forecast_horizon: int
    ml_config_id: str
    ml_model_family: str
    loaded_cutoff: str
    baseline_name: str
    scored_rows: int
    prediction_coverage_pct: float
    ml_val_wape: float
    baseline_val_wape: float
    ml_test_wape: float
    baseline_test_wape: float
    wape_delta_pp: float
    ml_test_mae: float
    baseline_test_mae: float
    ml_test_rmse: float
    baseline_test_rmse: float
    ml_test_bias: float
    baseline_test_bias: float
    ml_beats_baseline_on_test_wape: bool
    active_policy_route: str


class ForecastingEvaluationResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    evaluation_nature: str
    heldout_window: str
    validation_window: str
    total_matched_dec_rows: int
    ml_wins_count: int
    total_comparisons: int
    h7_purged_validation_rows: int
    combinations: list[ForecastingComboEvaluationItem]
    ridge_log1p_exclusion_note: str
    cross_os_parity_note: str


class IsolationForestBenchmarkItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_version: str
    grain: str
    feature_config: str
    n_predictors: int
    train_rows: int
    val_rows: int
    val_flag_pct: float
    spearman_cutoff_rho: float | None
    top_2pct_jaccard: float | None
    syn_roc_auc: float | None
    syn_pr_auc: float | None
    syn_rec_spike4x: float | None
    syn_rec_drop85: float | None
    syn_rec_cross5x: float | None


class AnomalySeverityEvalRow(BaseModel):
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


class AnomalyEvaluationResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    ground_truth_labels_available: bool
    synthetic_disclaimer: str
    selected_district_model: str
    district_synthetic_roc_auc: float
    district_synthetic_pr_auc: float
    combined_mixed_synthetic_roc_auc: float
    selected_state_model: str
    state_synthetic_roc_auc: float
    state_synthetic_pr_auc: float
    state_iforest_validation_flagged: int
    state_iforest_december_flagged: int
    state_iforest_explanation: str
    candidate_models: list[IsolationForestBenchmarkItem]
    severity_summaries: list[AnomalySeverityEvalRow]


class RobustnessInvariantItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    condition: str
    expected_behavior: str
    observed_severity: str
    observed_caveat: str
    passed: bool


class ReportingBreadthDayItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    subperiod: str
    date: str
    day_of_week: int
    district_bio_observed: int
    district_demo_observed: int
    district_enroll_observed: int
    district_bio_total_sum: int
    district_demo_total_sum: int
    district_bio_high_crit: int
    district_demo_high_crit: int
    breadth_classification: str


class DetectorReliabilitySummaryItem(BaseModel):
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


class RobustnessEvaluationResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    protected_hash_count_verified: int
    protected_hash_mismatches: int
    december_missing_enrolment_rows: int
    december_enrolment_false_alerts: int
    sunday_demo_negative_control_high_crit: int
    cross_cutoff_spearman_district: float
    cross_cutoff_spearman_state: float
    dec23_alert_summary: dict[str, int]
    invariant_checks: list[RobustnessInvariantItem]
    detector_reliability: list[DetectorReliabilitySummaryItem]
    reporting_breadth_series: list[ReportingBreadthDayItem]
    honest_evaluation_disclosures: list[str]
