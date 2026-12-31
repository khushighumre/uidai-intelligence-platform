export type ThemeMode = "light" | "dark" | "system";
export type ResolvedTheme = "light" | "dark";

export interface DatasetOverviewMetrics {
  raw_records: number;
  cleaned_records: number;
  duplicates_removed: number;
  quarantined_records: number;
  states_uts: number;
  districts: number;
  operational_events: number;
  biometric_events: number;
  demographic_events: number;
  enrolment_events: number;
  reconciliation_checks_passed: number;
  reconciliation_checks_total: number;
  date_start: string;
  date_end: string;
}

export interface FeatureStoreOverviewMetrics {
  district_daily_rows: number;
  state_daily_rows: number;
  national_daily_rows: number;
  district_summary_rows: number;
}

export interface ForecastComboSnapshot {
  combination_key: string;
  geography_level: string;
  target_name: string;
  forecast_horizon: number;
  ml_config_id: string;
  baseline_name: string;
  ml_test_wape: number;
  baseline_test_wape: number;
  wape_delta_pp: number;
  ml_beats_baseline: boolean;
}

export interface ForecastingOverviewSnapshot {
  targets: string[];
  horizons: number[];
  tier1_districts: number;
  eligible_states: number;
  national_reference_included: boolean;
  december_heldout_observations: number;
  total_comparisons: number;
  ml_wins_count: number;
  baseline_wins_count: number;
  excluded_from_ml: string[];
  decision_policy_status: string;
  policy_production_active: boolean;
  comparisons: ForecastComboSnapshot[];
}

export interface AnomalyOverviewSnapshot {
  statistical_detectors: string[];
  isolation_forest_levels: string[];
  district_model_id: string;
  state_model_id: string;
  calibration_window: string;
  validation_window: string;
  heldout_window: string;
  calibration_locked: boolean;
  no_refit_verified: boolean;
  ground_truth_labels_available: boolean;
  synthetic_benchmark_distinction: string;
  district_iforest_synthetic_roc_auc: number;
  district_iforest_synthetic_pr_auc: number;
  dec_district_bio_high_crit: number;
  dec_district_demo_high_crit: number;
  dec_district_enroll_high_crit: number;
}

export interface ArchitectureStageItem {
  stage_order: number;
  id: string;
  title: string;
  subtitle: string;
  metric_badge: string;
}

export interface MonthlyCoveragePoint {
  year_month: string;
  calendar_days: number;
  union_reporting_dates: number;
  biometric_reporting_dates: number;
  demographic_reporting_dates: number;
  enrolment_reporting_dates: number;
  total_bio: number | null;
  total_demo: number | null;
  total_enroll: number | null;
  total_operations: number | null;
  reporting_coverage_pct: number;
  cadence_regime: string;
}

export interface NationalDailyPoint {
  date: string;
  total_bio: number | null;
  total_demo: number | null;
  total_enroll: number | null;
  total_operations: number | null;
  observed_source_count: number;
}

export interface GovernanceAndLimitationsSummary {
  data_coverage_summary: string;
  missing_data_handling: string;
  research_only_policy_status: string;
  production_active: boolean;
  known_limitations: string[];
}

export interface OverviewResponse {
  product_name: string;
  platform_description: string;
  research_only_notice: string;
  backend_status: string;
  generated_utc: string;
  dataset: DatasetOverviewMetrics;
  feature_store: FeatureStoreOverviewMetrics;
  forecasting: ForecastingOverviewSnapshot;
  anomaly_detection: AnomalyOverviewSnapshot;
  architecture_stages: ArchitectureStageItem[];
  coverage_regimes: MonthlyCoveragePoint[];
  national_daily_series: NationalDailyPoint[];
  governance: GovernanceAndLimitationsSummary;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  environment: string;
  production_active: boolean;
  read_only_mode: boolean;
  timestamp_utc: string;
  approved_directories_accessible: number;
  approved_directories_total: number;
  missing_critical_artifacts: number;
}

export interface ApiErrorEnvelope {
  status: "error";
  error: {
    code: string;
    message: string;
    details: Record<string, unknown>;
  };
  timestamp_utc: string;
  request_id: string;
}

export interface PaginationMeta {
  total: number;
  limit: number;
  offset: number;
  has_more: boolean;
}

export interface SystemInfoResponse {
  platform_name: string;
  api_version: string;
  environment: string;
  timestamp_utc: string;
  approved_relative_roots: string[];
  governance: {
    production_active: boolean;
    read_only_mode: boolean;
    official_uidai_affiliation: boolean;
    ground_truth_anomaly_labels: boolean;
    arbitrary_file_paths_accepted: boolean;
    sensitive_env_vars_exposed: boolean;
    data_caveat: string;
  };
  dataset_scope: {
    study_date_start: string;
    study_date_end: string;
    dense_modeling_window: string;
    canonical_states: number;
    canonical_districts: number;
    tier1_forecast_districts: number;
    forecast_targets: string[];
    forecast_horizons: number[];
    anomaly_targets: string[];
  };
  artifacts_total: number;
  artifacts_available: number;
  artifacts_missing: number;
  artifacts_checked: Array<{
    artifact_id: string;
    relative_path: string;
    category: string;
    file_format: string;
    critical: boolean;
    exists: boolean;
    readable: boolean;
    size_bytes: number | null;
    sha256_prefix: string | null;
    note: string;
  }>;
}

export interface ForecastGeographyOption {
  geography_level: "district" | "state" | "national";
  geography_id: string;
  parent_state: string;
  district_name: string | null;
  cohort_eligible: boolean;
  cohort_tier: string;
  sep_dec_union_days: number;
  sep_dec_bio_days: number;
  sep_dec_demo_days: number;
}

export interface ForecastRoutingRuleSummary {
  combination_key: string;
  geography_level: string;
  target_name: string;
  forecast_horizon: number;
  frozen_ml_config_id: string;
  frozen_ml_model_family: string;
  frozen_ml_cutoff: string;
  frozen_baseline_winner: string;
  routing_status: string;
  active_routed_method: string;
  active_routed_model: string;
  evidence_strength: string;
  key_limitations: string;
}

export interface ForecastSplitPurgeItem {
  target_name: string;
  forecast_horizon: number;
  geography_level: string;
  origin_split: string;
  total_rows: number;
  eligible_origin_rows: number;
  purged_validation_dec_overlap_rows: number;
  scorable_observed_targets: number;
  min_origin_date: string | null;
  max_origin_date: string | null;
  min_target_date: string | null;
  max_target_date: string | null;
}

export interface ForecastMetadataResponse {
  targets: string[];
  horizons: number[];
  geography_levels: string[];
  splits: string[];
  baseline_models: string[];
  states: string[];
  geographies: ForecastGeographyOption[];
  routing_matrix: ForecastRoutingRuleSummary[];
  split_purge_summary: ForecastSplitPurgeItem[];
  decision_policy_status: string;
  production_active: boolean;
  uncertainty_status: string;
  important_limitations: string[];
}

export interface ForecastSummaryRow {
  combination_key: string;
  split: string;
  geography_level: string;
  target_name: string;
  forecast_horizon: number;
  ml_config_id: string | null;
  ml_model_family: string | null;
  loaded_cutoff: string | null;
  baseline_name: string;
  scored_rows: number;
  prediction_coverage_pct: number;
  ml_wape: number | null;
  baseline_wape: number;
  wape_delta_pp: number | null;
  ml_mae: number | null;
  baseline_mae: number;
  ml_rmse: number | null;
  baseline_rmse: number;
  ml_bias: number | null;
  baseline_bias: number | null;
  ml_beats_baseline: boolean | null;
  active_policy_route: string | null;
}

export interface ForecastSummaryResponse {
  split: string;
  total_rows: number;
  ml_wins_count: number;
  ml_comparisons_count: number;
  production_active: boolean;
  metric_definitions: Array<{ metric: string; definition: string }>;
  rows: ForecastSummaryRow[];
  national_baseline_rows: ForecastSummaryRow[];
}

export interface ForecastSeriesPoint {
  forecast_origin_date: string;
  target_date: string;
  actual_value: number | null;
  ml_predicted: number | null;
  baseline_predicted: number | null;
  ml_abs_error: number | null;
  baseline_abs_error: number | null;
  ml_config_id: string | null;
  baseline_name: string | null;
  target_observed: boolean;
  loaded_cutoff: string | null;
}

export interface ForecastSeriesResponse {
  geography_level: string;
  geography_id: string;
  cohort_tier: string;
  target_name: string;
  forecast_horizon: number;
  split: string;
  active_policy_route: string;
  ml_config_id: string | null;
  baseline_name: string | null;
  uncertainty_status: string;
  production_active: boolean;
  ml_available_for_scope: boolean;
  note: string;
  summary_metrics: Record<string, number | string | null>;
  points: ForecastSeriesPoint[];
}

export interface ForecastComparisonRow {
  geography_level: string;
  target_name: string;
  forecast_horizon: number;
  geography_id: string;
  parent_state: string;
  error_volume_rank: number;
  scored_rows: number;
  actual_sum: number;
  ml_mae: number;
  ml_wape: number | null;
  ml_bias: number;
  baseline_mae: number;
  baseline_wape: number | null;
  wape_delta_pp: number | null;
  share_of_combo_actual_pct: number;
  low_volume_warning: boolean;
}

export interface CandidateModelComparisonRow {
  target_name: string;
  forecast_horizon: number;
  geography_level: string;
  ml_rank_in_combo: number;
  is_selected_ml_model: boolean;
  config_id: string;
  model_family: string;
  val_rows: number;
  ml_val_wape: number | null;
  baseline_selected_model: string;
  baseline_val_wape: number | null;
  ml_vs_baseline_wape_delta_pp: number | null;
  beats_baseline_on_val_wape: boolean;
}

export interface ForecastComparisonResponse {
  pagination: PaginationMeta;
  geography_rows: ForecastComparisonRow[];
  candidate_models: CandidateModelComparisonRow[];
}

export interface AnomalyMetadataResponse {
  categories: string[];
  target_names: string[];
  severity_tiers: string[];
  periods: string[];
  source_views: string[];
  states: string[];
  districts_by_state: Record<string, string[]>;
  detectors: Array<{
    detector_id: string;
    detector_type: string;
    pillar: string;
    description: string;
    watch_floor: number | null;
    high_floor: number | null;
    critical_floor: number | null;
  }>;
  pillar_weights: Record<string, number>;
  calibration_window: string;
  validation_window: string;
  heldout_window: string;
  calibration_locked: boolean;
  no_refit_verified: boolean;
  ground_truth_labels_available: boolean;
  missing_december_enrolment_days: number;
  governance_caveats: string[];
}

export interface AnomalySummaryResponse {
  ground_truth_labels_available: boolean;
  calibration_locked: boolean;
  severity_rows: Array<{
    period: string;
    geography_level: string;
    target_name: string;
    total_rows: number;
    scorable_rows: number;
    scorable_pct: number;
    not_scorable_rows: number;
    normal_count: number;
    watch_count: number;
    high_count: number;
    critical_count: number;
    high_critical_combined_count: number;
    high_critical_rate_pct: number;
  }>;
  detector_rows: Array<{
    period: string;
    grain: string;
    target_name: string;
    detector_name: string;
    total_rows: number;
    scorable_rows: number;
    scorable_pct: number;
    not_scorable_rows: number;
    default_high_count: number;
    default_low_count: number;
    abs_q50: number | null;
    abs_q95: number | null;
    abs_q98: number | null;
    abs_max: number | null;
  }>;
  daily_december_pattern: Array<{
    date: string;
    scorable_rows: number;
    watch_count: number;
    high_count: number;
    critical_count: number;
    high_crit_rate_pct: number;
  }>;
  reliability_rows: Array<{
    detector_name: string;
    grain: string;
    nov_bio_demo_scorable_pct: number;
    dec_bio_demo_scorable_pct: number;
    dec_enroll_scorable_pct: number;
    dec_bio_demo_triggered: number;
    dec_corroborated_triggers: number;
    dec_solo_uncorroborated_triggers: number;
    dec_solo_trigger_share_pct: number;
    dec_triggers_in_high_or_crit: number;
  }>;
}

export interface AnomalyAlertRecord {
  source_view: string;
  analysis_status: string;
  observation_date: string | null;
  geography_level: string;
  geography_id: string;
  parent_state: string;
  target_name: string;
  category: string;
  severity_tier: string;
  combined_score: number | null;
  corroborating_pillar_count: number | null;
  dominant_direction: string | null;
  detector_evidence: Record<string, string | number | boolean | null>;
  low_volume_flag: boolean;
  multi_district_state_event: boolean;
  interpretation_caveat: string;
  explanation: string;
}

export interface AnomalyAlertsResponse {
  source_view: string;
  data_disclaimer: string;
  ground_truth_labels_available: boolean;
  pagination: PaginationMeta;
  alerts: AnomalyAlertRecord[];
}

export interface AnomalySeriesPoint {
  date: string;
  raw_value: number | null;
  source_observed: boolean;
  trailing_28d_median: number | null;
  severity_tier: string;
  combined_anomaly_score: number | null;
  rolling_mad_score: number | null;
  weekday_mad_score: number | null;
  cusum_score: number | null;
  two_window_score: number | null;
  iforest_percentile: number | null;
  iforest_binary_flag: boolean | null;
  corroborating_pillar_count: number | null;
  dominant_direction: string | null;
  primary_severity_reason: string | null;
  source_quality_note: string | null;
  high_or_critical_district_count: number | null;
  scorable_district_count: number | null;
  multi_district_state_event: boolean | null;
}

export interface AnomalySeriesResponse {
  geography_level: string;
  geography_id: string;
  target_name: string;
  category: string;
  series_mode: string;
  series_note: string;
  ground_truth_labels_available: boolean;
  interpretation_caveat: string;
  summary_stats: Record<string, number | string | boolean | null>;
  points: AnomalySeriesPoint[];
}

export interface GeographySummaryResponse {
  canonical_states: number;
  canonical_districts: number;
  tier1_forecast_districts: number;
  excluded_districts: number;
  date_start: string;
  date_end: string;
  total_operations: number;
  total_bio: number;
  total_demo: number;
  total_enroll: number;
  map_boundary_status: {
    geojson_available: boolean;
    leaflet_map_enabled: boolean;
    canonical_states_count: number;
    canonical_districts_count: number;
    provenance_note: string;
  };
}

export interface StateGeographyRow {
  state: string;
  rank_total_operations: number;
  total_canonical_districts: number;
  observed_reporting_days: number;
  total_operations: number;
  total_bio: number;
  total_demo: number;
  total_enroll: number;
  mean_daily_operations: number | null;
  bio_share_pct: number;
  demo_share_pct: number;
  enroll_share_pct: number;
  dec_bio_demo_high_crit_district_events: number;
  dec_multi_district_state_events: number;
  dec_state_iforest_flagged_days: number;
}

export interface GeographyStatesResponse {
  date_filtered: boolean;
  date_start: string;
  date_end: string;
  pagination: PaginationMeta;
  states: StateGeographyRow[];
}

export interface DistrictGeographyRow {
  geography_id: string;
  state: string;
  district: string;
  cohort_tier: string;
  cohort_eligible: boolean;
  active_reporting_days: number;
  reporting_coverage_pct: number;
  total_operations: number;
  total_bio: number | null;
  total_demo: number | null;
  total_enroll: number | null;
  bio_share_pct: number | null;
  demo_share_pct: number | null;
  enroll_share_pct: number | null;
  dec_high_crit_bio_demo_count: number;
  low_volume_district: boolean | null;
}

export interface GeographyDistrictsResponse {
  date_filtered: boolean;
  date_start: string;
  date_end: string;
  pagination: PaginationMeta;
  districts: DistrictGeographyRow[];
}

export interface ForecastingEvaluationResponse {
  evaluation_nature: string;
  heldout_window: string;
  validation_window: string;
  total_matched_dec_rows: number;
  ml_wins_count: number;
  total_comparisons: number;
  h7_purged_validation_rows: number;
  combinations: Array<{
    combination_key: string;
    geography_level: string;
    target_name: string;
    forecast_horizon: number;
    ml_config_id: string;
    ml_model_family: string;
    loaded_cutoff: string;
    baseline_name: string;
    scored_rows: number;
    prediction_coverage_pct: number;
    ml_val_wape: number;
    baseline_val_wape: number;
    ml_test_wape: number;
    baseline_test_wape: number;
    wape_delta_pp: number;
    ml_test_mae: number;
    baseline_test_mae: number;
    ml_test_rmse: number;
    baseline_test_rmse: number;
    ml_test_bias: number;
    baseline_test_bias: number;
    ml_beats_baseline_on_test_wape: boolean;
    active_policy_route: string;
  }>;
  ridge_log1p_exclusion_note: string;
  cross_os_parity_note: string;
}

export interface AnomalyEvaluationResponse {
  ground_truth_labels_available: boolean;
  synthetic_disclaimer: string;
  selected_district_model: string;
  district_synthetic_roc_auc: number;
  district_synthetic_pr_auc: number;
  combined_mixed_synthetic_roc_auc: number;
  selected_state_model: string;
  state_synthetic_roc_auc: number;
  state_synthetic_pr_auc: number;
  state_iforest_validation_flagged: number;
  state_iforest_december_flagged: number;
  state_iforest_explanation: string;
  candidate_models: Array<{
    model_version: string;
    grain: string;
    feature_config: string;
    n_predictors: number;
    train_rows: number;
    val_rows: number;
    val_flag_pct: number;
    spearman_cutoff_rho: number | null;
    top_2pct_jaccard: number | null;
    syn_roc_auc: number | null;
    syn_pr_auc: number | null;
    syn_rec_spike4x: number | null;
    syn_rec_drop85: number | null;
    syn_rec_cross5x: number | null;
  }>;
  severity_summaries: AnomalySummaryResponse["severity_rows"];
}

export interface RobustnessEvaluationResponse {
  protected_hash_count_verified: number;
  protected_hash_mismatches: number;
  december_missing_enrolment_rows: number;
  december_enrolment_false_alerts: number;
  sunday_demo_negative_control_high_crit: number;
  cross_cutoff_spearman_district: number;
  cross_cutoff_spearman_state: number;
  dec23_alert_summary: Record<string, number>;
  invariant_checks: Array<{
    condition: string;
    expected_behavior: string;
    observed_severity: string;
    observed_caveat: string;
    passed: boolean;
  }>;
  detector_reliability: AnomalySummaryResponse["reliability_rows"];
  reporting_breadth_series: Array<{
    subperiod: string;
    date: string;
    day_of_week: number;
    district_bio_observed: number;
    district_demo_observed: number;
    district_enroll_observed: number;
    district_bio_total_sum: number;
    district_demo_total_sum: number;
    district_bio_high_crit: number;
    district_demo_high_crit: number;
    breadth_classification: string;
  }>;
  honest_evaluation_disclosures: string[];
}
