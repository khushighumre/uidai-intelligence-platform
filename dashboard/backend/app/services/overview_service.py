"""Read-only overview aggregation service backed strictly by verified artifacts."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml

from ..core.config import BackendSettings
from ..core.errors import ArtifactReadError, ErrorCode, DashboardApiError
from ..core.security import ArtifactRegistry
from ..schemas.overview import (
    AnomalyOverviewSnapshot,
    ArchitectureStageItem,
    DatasetOverviewMetrics,
    FeatureStoreOverviewMetrics,
    ForecastComboSnapshot,
    ForecastingOverviewSnapshot,
    GovernanceAndLimitationsSummary,
    MonthlyCoveragePoint,
    NationalDailyPoint,
    OverviewResponse,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if pd.isna(value):
        return None
    return int(round(float(value)))


def _parquet_row_count(path: Path) -> int:
    pf = pq.ParquetFile(path)
    return int(pf.metadata.num_rows)


class OverviewService:
    """Builds GET /api/v1/overview cleanly from ArtifactRegistry-resolved files."""

    def __init__(self, settings: BackendSettings, registry: ArtifactRegistry) -> None:
        self._settings = settings
        self._registry = registry
        self._cached_payload: dict[str, Any] | None = None

    def _resolve(self, artifact_id: str) -> Path:
        _, resolved = self._registry.resolve_registered_artifact(artifact_id)
        return resolved

    def _load_cached_artifacts(self) -> dict[str, Any]:
        if self._cached_payload is not None:
            return self._cached_payload

        try:
            dup_path = self._resolve("phase2_duplicate_summary")
            quarantine_path = self._resolve("phase2_quarantine_summary")
            cov_report_path = self._resolve("phase3_coverage_report")
            recon_path = self._resolve("phase3_reconciliation_report")
            district_summary_path = self._resolve("district_summary_features")
            national_daily_path = self._resolve("national_daily_features")
            reporting_cov_path = self._resolve("reporting_coverage_statistics")
            eligibility_path = self._resolve("forecast_eligibility_summary")
            ml_heldout_path = self._resolve("ml_heldout_december_predictions")
            ml_vs_base_path = self._resolve("phase5_ml_vs_baseline_comparison")
            policy_path = self._resolve("phase5_5_decision_policy")
            anom_cfg_path = self._resolve("phase6_5_anomaly_calibration")
            anom_model_manifest_path = self._resolve("phase6_anomaly_model_manifest")
            iforest_comp_path = self._resolve("phase6_iforest_comparison")
            severity_summary_path = self._resolve("phase6_6_severity_summary")
            phase6_6_manifest_path = self._resolve("phase6_6_integrity_manifest")

            # Phase 2 & 3 Dataset + Feature Store Metrics
            dup_df = pd.read_csv(dup_path)
            dup_totals = dup_df[dup_df["file_name"] == "__CATEGORY_TOTAL__"]
            raw_records = int(dup_totals["raw_rows"].sum())
            duplicates_removed = int(dup_totals["total_duplicates_removed"].sum())

            q_df = pd.read_csv(quarantine_path)
            quarantined_records = int(q_df["row_count"].sum())
            cleaned_records = raw_records - duplicates_removed - quarantined_records

            cov_df = pd.read_csv(cov_report_path)
            unified_row = cov_df[cov_df["scope"] == "unified_district_daily"].iloc[0]

            recon_df = pd.read_csv(recon_path)
            unified_recon = recon_df[recon_df["scope"] == "unified_feature_store"]
            ops_by_metric = {
                str(r["metric"]): int(r["national_total"]) for _, r in unified_recon.iterrows()
            }
            reconciliation_checks_total = int(len(recon_df))
            reconciliation_checks_passed = int(recon_df["all_grains_reconciled"].astype(bool).sum())

            dataset_metrics = DatasetOverviewMetrics(
                raw_records=raw_records,
                cleaned_records=cleaned_records,
                duplicates_removed=duplicates_removed,
                quarantined_records=quarantined_records,
                states_uts=int(unified_row["unique_states"]),
                districts=int(unified_row["unique_state_district_pairs"]),
                operational_events=ops_by_metric["total_operations"],
                biometric_events=ops_by_metric["total_bio"],
                demographic_events=ops_by_metric["total_demo"],
                enrolment_events=ops_by_metric["total_enroll"],
                reconciliation_checks_passed=reconciliation_checks_passed,
                reconciliation_checks_total=reconciliation_checks_total,
                date_start=str(unified_row["date_min"]),
                date_end=str(unified_row["date_max"]),
            )

            feature_store_metrics = FeatureStoreOverviewMetrics(
                district_daily_rows=int(unified_row["district_daily_rows"]),
                state_daily_rows=int(unified_row["state_daily_rows"]),
                national_daily_rows=int(unified_row["national_daily_rows"]),
                district_summary_rows=_parquet_row_count(district_summary_path),
            )

            # Monthly Reporting Regimes (10 rows)
            rep_cov_df = pd.read_csv(reporting_cov_path)
            coverage_regimes = [
                MonthlyCoveragePoint(
                    year_month=str(row["year_month"]),
                    calendar_days=int(row["calendar_days"]),
                    union_reporting_dates=int(row["union_reporting_dates"]),
                    biometric_reporting_dates=int(row["biometric_reporting_dates"]),
                    demographic_reporting_dates=int(row["demographic_reporting_dates"]),
                    enrolment_reporting_dates=int(row["enrolment_reporting_dates"]),
                    total_bio=_optional_int(row["total_bio"]),
                    total_demo=_optional_int(row["total_demo"]),
                    total_enroll=_optional_int(row["total_enroll"]),
                    total_operations=_optional_int(row["total_operations"]),
                    reporting_coverage_pct=round(float(row["reporting_coverage_pct"]), 2),
                    cadence_regime=str(row["cadence_regime"]),
                )
                for _, row in rep_cov_df.iterrows()
            ]

            # National Daily Features (115 rows, 6 projected columns only)
            nat_df = pd.read_parquet(
                national_daily_path,
                columns=[
                    "date",
                    "total_bio",
                    "total_demo",
                    "total_enroll",
                    "total_operations",
                    "observed_source_count",
                ],
            )
            nat_df["date_str"] = pd.to_datetime(nat_df["date"]).dt.strftime("%Y-%m-%d")
            nat_df = nat_df.sort_values("date_str")

            # Phase 5 Forecasting Metrics
            elig_df = pd.read_csv(eligibility_path)
            tier1_districts = int(
                (
                    (elig_df["geography_level"] == "district")
                    & (elig_df["cohort_eligible"].astype(bool))
                ).sum()
            )
            eligible_states = int(
                (
                    (elig_df["geography_level"] == "state")
                    & (elig_df["cohort_eligible"].astype(bool))
                ).sum()
            )
            national_included = bool(
                (
                    (elig_df["geography_level"] == "national")
                    & (elig_df["cohort_eligible"].astype(bool))
                ).any()
            )

            dec_heldout_obs = _parquet_row_count(ml_heldout_path)
            comp_df = pd.read_csv(ml_vs_base_path)
            comparisons = [
                ForecastComboSnapshot(
                    combination_key=str(r["combination_key"]),
                    geography_level=str(r["geography_level"]),
                    target_name=str(r["target_name"]),
                    forecast_horizon=int(r["forecast_horizon"]),
                    ml_config_id=str(r["ml_config_id"]),
                    baseline_name=str(r["baseline_name"]),
                    ml_test_wape=round(float(r["ml_test_wape"]), 2),
                    baseline_test_wape=round(float(r["baseline_test_wape"]), 2),
                    wape_delta_pp=round(float(r["wape_delta_pp"]), 2),
                    ml_beats_baseline=bool(r["ml_beats_baseline_on_test_wape"]),
                )
                for _, r in comp_df.iterrows()
            ]
            ml_wins = sum(1 for c in comparisons if c.ml_beats_baseline)

            policy_doc = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
            policy_meta = policy_doc.get("metadata", {})

            forecasting_snapshot = ForecastingOverviewSnapshot(
                targets=sorted({c.target_name for c in comparisons}),
                horizons=sorted({c.forecast_horizon for c in comparisons}),
                tier1_districts=tier1_districts,
                eligible_states=eligible_states,
                national_reference_included=national_included,
                december_heldout_observations=dec_heldout_obs,
                total_comparisons=len(comparisons),
                ml_wins_count=ml_wins,
                baseline_wins_count=len(comparisons) - ml_wins,
                excluded_from_ml=["total_enroll", "total_operations"],
                decision_policy_status=str(policy_meta.get("status", "proposed_design_only")),
                policy_production_active=bool(policy_meta.get("is_production_active", False)),
                comparisons=comparisons,
            )

            # Phase 6 Anomaly Detection Snapshot
            anom_cfg = yaml.safe_load(anom_cfg_path.read_text(encoding="utf-8")) or {}
            anom_model_manifest = json.loads(anom_model_manifest_path.read_text(encoding="utf-8"))
            iforest_comp_df = pd.read_csv(iforest_comp_path)
            sev_df = pd.read_csv(severity_summary_path)
            p66_manifest = json.loads(phase6_6_manifest_path.read_text(encoding="utf-8"))

            sel_dist_id = str(anom_model_manifest["selected_district_model"]["model_id"])
            sel_state_id = str(anom_model_manifest["selected_state_model"]["model_id"])
            dist_row = iforest_comp_df[iforest_comp_df["model_version"] == sel_dist_id].iloc[0]

            dec_dist_sev = sev_df[
                (sev_df["period"] == "dec_holdout") & (sev_df["geography_level"] == "district")
            ]
            hc_by_target = {
                str(r["target_name"]): int(r["high_critical_combined_count"])
                for _, r in dec_dist_sev.iterrows()
            }

            splits = anom_cfg.get("chronological_splits", {})
            cal_win = " to ".join(splits.get("calibration_train", ["2025-09-01", "2025-11-09"]))
            val_win = " to ".join(splits.get("validation", ["2025-11-10", "2025-11-29"]))
            dec_win = " to ".join(splits.get("held_out_locked", ["2025-12-01", "2025-12-31"]))

            anomaly_snapshot = AnomalyOverviewSnapshot(
                statistical_detectors=[
                    "rolling_median_mad",
                    "weekday_stratified_mad",
                    "cusum_persistent_shift",
                    "two_window_median_shift",
                ],
                isolation_forest_levels=["district", "state"],
                district_model_id=sel_dist_id,
                state_model_id=sel_state_id,
                calibration_window=cal_win,
                validation_window=val_win,
                heldout_window=dec_win,
                calibration_locked=bool(
                    anom_cfg.get("held_out_december_protocol", {}).get("calibration_locked", True)
                ),
                no_refit_verified=bool(p66_manifest.get("no_refit_verified", True)),
                ground_truth_labels_available=bool(
                    p66_manifest.get("ground_truth_labels_available", False)
                ),
                synthetic_benchmark_distinction=(
                    "Injected synthetic perturbations evaluate detector sensitivity only; zero "
                    "real-world anomaly or fraud labels exist, so synthetic ROC-AUC/PR-AUC must "
                    "not be interpreted as real-world precision or fraud accuracy."
                ),
                district_iforest_synthetic_roc_auc=round(float(dist_row["syn_roc_auc"]), 4),
                district_iforest_synthetic_pr_auc=round(float(dist_row["syn_pr_auc"]), 4),
                dec_district_bio_high_crit=hc_by_target.get("total_bio", 0),
                dec_district_demo_high_crit=hc_by_target.get("total_demo", 0),
                dec_district_enroll_high_crit=hc_by_target.get("total_enroll", 0),
            )

            self._cached_payload = {
                "dataset": dataset_metrics,
                "feature_store": feature_store_metrics,
                "coverage_regimes": coverage_regimes,
                "nat_df": nat_df,
                "forecasting": forecasting_snapshot,
                "anomaly": anomaly_snapshot,
            }
            return self._cached_payload
        except DashboardApiError:
            raise
        except Exception as exc:
            raise ArtifactReadError("overview_bundle", str(exc)) from exc

    def get_overview(
        self,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> OverviewResponse:
        """Assemble typed overview response with optional date-range filter."""
        if start_date and end_date and start_date > end_date:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message="'start_date' must be earlier than or equal to 'end_date'.",
                details={"start_date": str(start_date), "end_date": str(end_date)},
            )

        data = self._load_cached_artifacts()
        dataset: DatasetOverviewMetrics = data["dataset"]
        feature_store: FeatureStoreOverviewMetrics = data["feature_store"]
        forecasting: ForecastingOverviewSnapshot = data["forecasting"]
        anomaly: AnomalyOverviewSnapshot = data["anomaly"]
        nat_df: pd.DataFrame = data["nat_df"]

        filtered = nat_df
        if start_date:
            filtered = filtered[filtered["date_str"] >= start_date.isoformat()]
        if end_date:
            filtered = filtered[filtered["date_str"] <= end_date.isoformat()]

        daily_series = [
            NationalDailyPoint(
                date=str(row["date_str"]),
                total_bio=_optional_int(row["total_bio"]),
                total_demo=_optional_int(row["total_demo"]),
                total_enroll=_optional_int(row["total_enroll"]),
                total_operations=_optional_int(row["total_operations"]),
                observed_source_count=int(row["observed_source_count"]),
            )
            for _, row in filtered.iterrows()
        ]

        stages = [
            ArchitectureStageItem(
                stage_order=1,
                id="raw_ingestion",
                title="Raw Data",
                subtitle="12 immutable CSVs audited with SHA-256 checksums",
                metric_badge=f"{dataset.raw_records:,} raw rows",
            ),
            ArchitectureStageItem(
                stage_order=2,
                id="cleaning_std",
                title="Cleaning",
                subtitle="Exact deduplication, 36-state / 807-district standardisation & quarantine",
                metric_badge=f"{dataset.cleaned_records:,} retained / {dataset.quarantined_records} quarantined",
            ),
            ArchitectureStageItem(
                stage_order=3,
                id="feature_store",
                title="Feature Store",
                subtitle="Additive Parquet rollups preserving NaN vs 0 semantics",
                metric_badge=f"{dataset.operational_events:,} events",
            ),
            ArchitectureStageItem(
                stage_order=4,
                id="forecast_anomaly",
                title="Forecasting & Anomaly Detection",
                subtitle="Chronological ML/Baselines + 4 Statistical & 2 Isolation Forest detectors",
                metric_badge=f"{forecasting.ml_wins_count}/{forecasting.total_comparisons} ML wins · {anomaly.dec_district_bio_high_crit + anomaly.dec_district_demo_high_crit} Dec H+C",
            ),
            ArchitectureStageItem(
                stage_order=5,
                id="decision_support",
                title="Decision Support",
                subtitle="YAML routing, 16 abstention gates & multi-pillar severity scoring",
                metric_badge="Research-only (non-production)",
            ),
        ]

        governance = GovernanceAndLimitationsSummary(
            data_coverage_summary=(
                "Covers 2025-03-01 to 2025-12-31 across 115 active union dates: sparse monthly "
                "snapshots in Mar-Jul (14/153 days), zero reporting in Aug (0/31 days), and dense "
                "near-daily reporting in Sep-Dec (101/122 days; 20 missing Dec enrolment days)."
            ),
            missing_data_handling=(
                "Unobserved source days are preserved strictly as NULL/NaN rather than zero-filled; "
                "enrolment detectors and cross-ratios mask missing days to NOT_SCORABLE without "
                "manufacturing artificial -100% drops."
            ),
            research_only_policy_status=(
                f"{forecasting.decision_policy_status} (production_active={str(self._settings.production_active).lower()}; "
                "zero official UIDAI endorsement; outputs are operational monitoring indicators only)."
            ),
            production_active=self._settings.production_active,
            known_limitations=[
                "Zero verified fraud, error, or operational incident ground-truth labels exist in the repository.",
                "Transaction counts measure operational event records, not unique residents or population-normalized demand.",
                "Raw feeds exclude upstream API/sync telemetry (e.g., Dec 21-24 partial biometric contraction).",
                "Cross-OS XGBoost histogram execution varies slightly between Windows MSVC and Linux GNU OpenMP builds.",
                "No local GeoJSON/centroid boundary polygons currently exist for choropleth polygons.",
            ],
        )

        return OverviewResponse(
            product_name="UIDAI Intelligence Platform",
            platform_description=(
                "Independent end-to-end data engineering, leakage-safe demand forecasting, "
                "fail-closed decision routing, and causal multi-pillar anomaly monitoring across "
                "aggregated Aadhaar operational datasets (March–December 2025)."
            ),
            research_only_notice=(
                "Research-only analytical platform (production_active = false). Operational metrics "
                "represent event counts—not unique residents, population demand, or verified fraud."
            ),
            backend_status="ok",
            generated_utc=_utc_now_iso(),
            dataset=dataset,
            feature_store=feature_store,
            forecasting=forecasting,
            anomaly_detection=anomaly,
            architecture_stages=stages,
            coverage_regimes=data["coverage_regimes"],
            national_daily_series=daily_series,
            governance=governance,
        )
