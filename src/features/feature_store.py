"""Phase 3 Unified Data Engineering & Feature Store Orchestrator.

Reproducible entry point:
    python -m src.features.feature_store
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..data_engineering.aggregation import CATEGORY_SPECS, CategoryAggregationResult, aggregate_category
from ..data_engineering.calendar_builder import build_district_calendar_scaffold
from ..data_engineering.geographic_integrator import (
    integrate_district_daily,
    integrate_national_daily,
    integrate_state_daily,
)
from ..data_engineering.reconciliation import reconcile_category_aggregation, reconcile_unified_tables
from .demographic_features import add_demographic_features
from .feature_validation import validate_feature_store_tables
from .geographic_features import add_district_reporting_indicators, build_district_summary_features
from .operational_features import add_operational_features
from .temporal_features import add_temporal_features

LOGGER = logging.getLogger("uidai.phase3.feature_store")


def _file_sha256(path: Path, buf_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(buf_size):
            h.update(chunk)
    return h.hexdigest()


def _build_feature_dictionary_rows() -> list[dict[str, str]]:
    """Return complete documented feature dictionary covering all feature store fields."""
    return [
        # Identifiers & observation indicators
        {"Field": "date", "Description": "Reporting calendar date", "Formula": "Parsed from raw DD-MM-YYYY", "Source": "All", "Grain": "Daily (district/state/national/calendar)", "Missing-value policy": "Never missing; invalid dates quarantined in Phase 2"},
        {"Field": "state", "Description": "Canonical Indian State or Union Territory name (36 entities)", "Formula": "State alias lookup from state_aliases.csv", "Source": "All", "Grain": "District / State / Summary", "Missing-value policy": "Never missing; unmapped labels quarantined in Phase 2"},
        {"Field": "district", "Description": "Canonical state-qualified district name", "Formula": "State-qualified lookup from district_aliases.csv", "Source": "All", "Grain": "District / Summary", "Missing-value policy": "Never missing; placeholders quarantined in Phase 2"},
        {"Field": "biometric_observed", "Description": "Indicator that biometric records exist for this key", "Formula": "True if key present in biometric aggregate", "Source": "biometric", "Grain": "All daily tables", "Missing-value policy": "Boolean False when absent"},
        {"Field": "demographic_observed", "Description": "Indicator that demographic records exist for this key", "Formula": "True if key present in demographic aggregate", "Source": "demographic", "Grain": "All daily tables", "Missing-value policy": "Boolean False when absent"},
        {"Field": "enrolment_observed", "Description": "Indicator that enrolment records exist for this key", "Formula": "True if key present in enrolment aggregate", "Source": "enrolment", "Grain": "All daily tables", "Missing-value policy": "Boolean False when absent"},
        {"Field": "observed_source_count", "Description": "Number of sources observed for this key (0 to 3)", "Formula": "biometric_observed + demographic_observed + enrolment_observed", "Source": "Derived", "Grain": "All daily tables", "Missing-value policy": "0 on unobserved calendar gap days"},
        {"Field": "all_sources_observed", "Description": "Indicator that all three sources reported on this key", "Formula": "biometric_observed & demographic_observed & enrolment_observed", "Source": "Derived", "Grain": "All daily tables", "Missing-value policy": "Boolean False when any source absent"},
        {"Field": "any_source_observed", "Description": "Indicator that at least one source reported on this calendar day", "Formula": "biometric_observed | demographic_observed | enrolment_observed", "Source": "Derived", "Grain": "district_calendar_features", "Missing-value policy": "Boolean False on unreported calendar gap days"},
        # Biometric counts
        {"Field": "bio_age_5_17", "Description": "Biometric updates for ages 5 to 17", "Formula": "SUM(bio_age_5_17)", "Source": "biometric", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when biometric_observed is False"},
        {"Field": "bio_age_17_", "Description": "Biometric updates for ages >17", "Formula": "SUM(bio_age_17_)", "Source": "biometric", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when biometric_observed is False"},
        {"Field": "total_bio", "Description": "Total biometric update operations", "Formula": "bio_age_5_17 + bio_age_17_", "Source": "biometric", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when biometric_observed is False"},
        # Demographic counts
        {"Field": "demo_age_5_17", "Description": "Demographic updates for ages 5 to 17", "Formula": "SUM(demo_age_5_17)", "Source": "demographic", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when demographic_observed is False"},
        {"Field": "demo_age_17_", "Description": "Demographic updates for ages >17", "Formula": "SUM(demo_age_17_)", "Source": "demographic", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when demographic_observed is False"},
        {"Field": "total_demo", "Description": "Total demographic update operations", "Formula": "demo_age_5_17 + demo_age_17_", "Source": "demographic", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when demographic_observed is False"},
        # Enrolment counts
        {"Field": "age_0_5", "Description": "New Aadhaar enrolments for ages 0 to 5", "Formula": "SUM(age_0_5)", "Source": "enrolment", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when enrolment_observed is False"},
        {"Field": "age_5_17", "Description": "New Aadhaar enrolments for ages 5 to 17", "Formula": "SUM(age_5_17)", "Source": "enrolment", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when enrolment_observed is False"},
        {"Field": "age_18_greater", "Description": "New Aadhaar enrolments for ages >=18", "Formula": "SUM(age_18_greater)", "Source": "enrolment", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when enrolment_observed is False"},
        {"Field": "total_enroll", "Description": "Total new Aadhaar enrolment operations", "Formula": "age_0_5 + age_5_17 + age_18_greater", "Source": "enrolment", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA when enrolment_observed is False"},
        # Cross-category operational features
        {"Field": "total_operations", "Description": "Total operational events across observed categories (event count, not unique individuals)", "Formula": "coalesce(total_bio,0) + coalesce(total_demo,0) + coalesce(total_enroll,0) when any source observed", "Source": "Derived", "Grain": "All daily tables", "Missing-value policy": "Preserved as pd.NA on calendar gap days where any_source_observed is False"},
        {"Field": "total_operations_all_sources", "Description": "Total operational events restricted to keys where all 3 sources reported", "Formula": "total_bio + total_demo + total_enroll when all_sources_observed is True", "Source": "Derived", "Grain": "All daily tables", "Missing-value policy": "pd.NA whenever any of the 3 sources is unobserved"},
        {"Field": "bio_to_enroll_ratio", "Description": "Ratio of biometric updates to new enrolments", "Formula": "total_bio / total_enroll", "Source": "biometric + enrolment", "Grain": "All daily tables", "Missing-value policy": "NaN if either source unobserved or total_enroll == 0"},
        {"Field": "demo_to_enroll_ratio", "Description": "Ratio of demographic updates to new enrolments", "Formula": "total_demo / total_enroll", "Source": "demographic + enrolment", "Grain": "All daily tables", "Missing-value policy": "NaN if either source unobserved or total_enroll == 0"},
        # Demographic shares
        {"Field": "child_enrollment_share", "Description": "Share of new enrolments aged 0-5", "Formula": "age_0_5 / total_enroll", "Source": "enrolment", "Grain": "All daily tables", "Missing-value policy": "NaN if enrolment unobserved or total_enroll == 0"},
        {"Field": "school_age_enrollment_share", "Description": "Share of new enrolments aged 5-17", "Formula": "age_5_17 / total_enroll", "Source": "enrolment", "Grain": "All daily tables", "Missing-value policy": "NaN if enrolment unobserved or total_enroll == 0"},
        {"Field": "adult_enrollment_share", "Description": "Share of new enrolments aged 18+", "Formula": "age_18_greater / total_enroll", "Source": "enrolment", "Grain": "All daily tables", "Missing-value policy": "NaN if enrolment unobserved or total_enroll == 0"},
        {"Field": "bio_child_share", "Description": "Share of biometric updates aged 5-17", "Formula": "bio_age_5_17 / total_bio", "Source": "biometric", "Grain": "All daily tables", "Missing-value policy": "NaN if biometric unobserved or total_bio == 0"},
        {"Field": "bio_adult_share", "Description": "Share of biometric updates aged >17", "Formula": "bio_age_17_ / total_bio", "Source": "biometric", "Grain": "All daily tables", "Missing-value policy": "NaN if biometric unobserved or total_bio == 0"},
        {"Field": "demo_child_share", "Description": "Share of demographic updates aged 5-17", "Formula": "demo_age_5_17 / total_demo", "Source": "demographic", "Grain": "All daily tables", "Missing-value policy": "NaN if demographic unobserved or total_demo == 0"},
        {"Field": "demo_adult_share", "Description": "Share of demographic updates aged >17", "Formula": "demo_age_17_ / total_demo", "Source": "demographic", "Grain": "All daily tables", "Missing-value policy": "NaN if demographic unobserved or total_demo == 0"},
        # Geographic & intensity features
        {"Field": "active_pincodes", "Description": "Distinct pincodes with positive operational activity (>0) on that date across all sources", "Formula": "COUNT(DISTINCT pincode where category total > 0)", "Source": "All", "Grain": "Daily / District Summary", "Missing-value policy": "pd.NA on calendar gap days where any_source_observed is False"},
        {"Field": "observed_pincodes", "Description": "Distinct pincodes present in reporting records on that date (including zero-count rows)", "Formula": "COUNT(DISTINCT pincode)", "Source": "All", "Grain": "Daily / District Summary", "Missing-value policy": "pd.NA on calendar gap days"},
        {"Field": "active_pincodes_bio", "Description": "Distinct pincodes with positive biometric activity on that date", "Formula": "COUNT(DISTINCT pincode where total_bio > 0)", "Source": "biometric", "Grain": "District daily", "Missing-value policy": "pd.NA when biometric_observed is False"},
        {"Field": "active_pincodes_demo", "Description": "Distinct pincodes with positive demographic activity on that date", "Formula": "COUNT(DISTINCT pincode where total_demo > 0)", "Source": "demographic", "Grain": "District daily", "Missing-value policy": "pd.NA when demographic_observed is False"},
        {"Field": "active_pincodes_enroll", "Description": "Distinct pincodes with positive enrolment activity on that date", "Formula": "COUNT(DISTINCT pincode where total_enroll > 0)", "Source": "enrolment", "Grain": "District daily", "Missing-value policy": "pd.NA when enrolment_observed is False"},
        {"Field": "pincode_multi_state_count", "Description": "Distinct pincodes flagged as spanning >1 state (border/reorganization overlaps)", "Formula": "COUNT(DISTINCT pincode where pincode_multi_state_flag == True)", "Source": "All", "Grain": "Daily / District Summary", "Missing-value policy": "pd.NA on calendar gap days"},
        {"Field": "observed_districts", "Description": "Distinct reporting districts observed on that date", "Formula": "COUNT(DISTINCT district)", "Source": "All", "Grain": "State / National daily", "Missing-value policy": "Never missing on observed rows"},
        {"Field": "observed_states", "Description": "Distinct reporting states observed on that date", "Formula": "COUNT(DISTINCT state)", "Source": "All", "Grain": "National daily", "Missing-value policy": "Never missing on observed rows"},
        {"Field": "district_reporting_days", "Description": "Total observed reporting dates for the district across the study period", "Formula": "COUNT(DISTINCT date where any_source_observed)", "Source": "Derived", "Grain": "District daily / Calendar", "Missing-value policy": "Static per-district count"},
        {"Field": "district_active_days", "Description": "Total observed dates with positive operational volume (total_operations > 0)", "Formula": "COUNT(DISTINCT date where total_operations > 0)", "Source": "Derived", "Grain": "District daily / Calendar / Summary", "Missing-value policy": "Static per-district count"},
        {"Field": "enroll_per_active_pincode", "Description": "Average enrolments per active pincode on that date", "Formula": "total_enroll / active_pincodes", "Source": "enrolment + All", "Grain": "All daily tables", "Missing-value policy": "NaN when enrolment unobserved or active_pincodes == 0"},
        {"Field": "bio_per_active_pincode", "Description": "Average biometric updates per active pincode on that date", "Formula": "total_bio / active_pincodes", "Source": "biometric + All", "Grain": "All daily tables", "Missing-value policy": "NaN when biometric unobserved or active_pincodes == 0"},
        {"Field": "demo_per_active_pincode", "Description": "Average demographic updates per active pincode on that date", "Formula": "total_demo / active_pincodes", "Source": "demographic + All", "Grain": "All daily tables", "Missing-value policy": "NaN when demographic unobserved or active_pincodes == 0"},
        # Calendar temporal attributes
        {"Field": "day_of_week", "Description": "Day of week integer (0=Monday .. 6=Sunday)", "Formula": "date.dt.dayofweek", "Source": "date", "Grain": "All daily tables", "Missing-value policy": "Never missing"},
        {"Field": "day_name", "Description": "English day name", "Formula": "date.dt.day_name()", "Source": "date", "Grain": "All daily tables", "Missing-value policy": "Never missing"},
        {"Field": "is_weekend", "Description": "Weekend indicator (Saturday or Sunday)", "Formula": "day_of_week >= 5", "Source": "date", "Grain": "All daily tables", "Missing-value policy": "Never missing"},
        {"Field": "month", "Description": "Calendar month (1..12)", "Formula": "date.dt.month", "Source": "date", "Grain": "All daily tables", "Missing-value policy": "Never missing"},
        {"Field": "quarter", "Description": "Calendar quarter (1..4)", "Formula": "date.dt.quarter", "Source": "date", "Grain": "All daily tables", "Missing-value policy": "Never missing"},
        {"Field": "day_of_month", "Description": "Day of month (1..31)", "Formula": "date.dt.day", "Source": "date", "Grain": "All daily tables", "Missing-value policy": "Never missing"},
        {"Field": "is_month_start", "Description": "First day of calendar month indicator", "Formula": "date.dt.is_month_start", "Source": "date", "Grain": "All daily tables", "Missing-value policy": "Never missing"},
        {"Field": "is_month_end", "Description": "Last day of calendar month indicator", "Formula": "date.dt.is_month_end", "Source": "date", "Grain": "All daily tables", "Missing-value policy": "Never missing"},
        # Lag & rolling features (explicitly documented for total_enroll, total_bio, total_demo)
        *[
            row
            for tgt in ("total_enroll", "total_bio", "total_demo")
            for row in (
                {"Field": f"{tgt}_lag_1", "Description": f"{tgt} 1 calendar day prior within same group", "Formula": f"shift(1) on {tgt} over contiguous calendar", "Source": "Derived", "Grain": "District / State / National / Calendar", "Missing-value policy": "NaN if t-1 calendar day unobserved or out of range"},
                {"Field": f"{tgt}_lag_7", "Description": f"{tgt} 7 calendar days prior within same group", "Formula": f"shift(7) on {tgt} over contiguous calendar", "Source": "Derived", "Grain": "District / State / National / Calendar", "Missing-value policy": "NaN if t-7 calendar day unobserved or out of range"},
                {"Field": f"{tgt}_lag_14", "Description": f"{tgt} 14 calendar days prior within same group", "Formula": f"shift(14) on {tgt} over contiguous calendar", "Source": "Derived", "Grain": "District / State / National / Calendar", "Missing-value policy": "NaN if t-14 calendar day unobserved or out of range"},
                {"Field": f"{tgt}_rolling_mean_7", "Description": f"Strictly past 7-calendar-day rolling mean of {tgt} (excludes date t)", "Formula": f"shift(1).rolling(7, min_periods=7).mean() on {tgt}", "Source": "Derived", "Grain": "District / State / National / Calendar", "Missing-value policy": "NaN if any of prior 7 calendar days is missing"},
                {"Field": f"{tgt}_rolling_std_7", "Description": f"Strictly past 7-calendar-day rolling sample std of {tgt} (excludes date t)", "Formula": f"shift(1).rolling(7, min_periods=7).std() on {tgt}", "Source": "Derived", "Grain": "District / State / National / Calendar", "Missing-value policy": "NaN if any of prior 7 calendar days is missing"},
                {"Field": f"{tgt}_rolling_mean_14", "Description": f"Strictly past 14-calendar-day rolling mean of {tgt} (excludes date t)", "Formula": f"shift(1).rolling(14, min_periods=14).mean() on {tgt}", "Source": "Derived", "Grain": "District / State / National / Calendar", "Missing-value policy": "NaN if any of prior 14 calendar days is missing"},
                {"Field": f"{tgt}_rolling_std_14", "Description": f"Strictly past 14-calendar-day rolling sample std of {tgt} (excludes date t)", "Formula": f"shift(1).rolling(14, min_periods=14).std() on {tgt}", "Source": "Derived", "Grain": "District / State / National / Calendar", "Missing-value policy": "NaN if any of prior 14 calendar days is missing"},
            )
        ],
        # District summary fields (explicitly documented per column)
        {"Field": "first_observed_date", "Description": "Earliest reporting date observed for the district", "Formula": "MIN(date) over observed days", "Source": "All", "Grain": "District Summary", "Missing-value policy": "Never missing"},
        {"Field": "last_observed_date", "Description": "Latest reporting date observed for the district", "Formula": "MAX(date) over observed days", "Source": "All", "Grain": "District Summary", "Missing-value policy": "Never missing"},
        {"Field": "active_reporting_days", "Description": "Observed dates count for district in >=1 source", "Formula": "COUNT(DISTINCT date)", "Source": "All", "Grain": "District Summary", "Missing-value policy": "Never missing"},
        {"Field": "biometric_observed_days", "Description": "Observed reporting day count in biometric source", "Formula": "SUM(biometric_observed)", "Source": "biometric", "Grain": "District Summary", "Missing-value policy": "0 if biometric never observed in district"},
        {"Field": "demographic_observed_days", "Description": "Observed reporting day count in demographic source", "Formula": "SUM(demographic_observed)", "Source": "demographic", "Grain": "District Summary", "Missing-value policy": "0 if demographic never observed in district"},
        {"Field": "enrolment_observed_days", "Description": "Observed reporting day count in enrolment source", "Formula": "SUM(enrolment_observed)", "Source": "enrolment", "Grain": "District Summary", "Missing-value policy": "0 if enrolment never observed in district"},
        {"Field": "all_sources_observed_days", "Description": "Days where all three sources were simultaneously observed", "Formula": "SUM(all_sources_observed)", "Source": "Derived", "Grain": "District Summary", "Missing-value policy": "0 if never simultaneously observed"},
        {"Field": "total_enroll_sum", "Description": "Cumulative enrolment volume over observed enrolment days", "Formula": "SUM(total_enroll)", "Source": "enrolment", "Grain": "District Summary", "Missing-value policy": "pd.NA when enrolment_observed_days == 0"},
        {"Field": "total_bio_sum", "Description": "Cumulative biometric volume over observed biometric days", "Formula": "SUM(total_bio)", "Source": "biometric", "Grain": "District Summary", "Missing-value policy": "pd.NA when biometric_observed_days == 0"},
        {"Field": "total_demo_sum", "Description": "Cumulative demographic volume over observed demographic days", "Formula": "SUM(total_demo)", "Source": "demographic", "Grain": "District Summary", "Missing-value policy": "pd.NA when demographic_observed_days == 0"},
        {"Field": "total_operations_sum", "Description": "Cumulative operational events across observed days", "Formula": "SUM(total_operations)", "Source": "Derived", "Grain": "District Summary", "Missing-value policy": "Never missing"},
        *[
            row
            for prefix, src_name, obs_field in (
                ("enroll", "enrolment", "enrolment_observed_days"),
                ("bio", "biometric", "biometric_observed_days"),
                ("demo", "demographic", "demographic_observed_days"),
            )
            for row in (
                {"Field": f"{prefix}_daily_mean", "Description": f"Mean daily {src_name} total over observed days", "Formula": f"MEAN(total_{prefix}) on observed days", "Source": src_name, "Grain": "District Summary", "Missing-value policy": f"NaN when {obs_field} == 0"},
                {"Field": f"{prefix}_daily_median", "Description": f"Median daily {src_name} total over observed days", "Formula": f"MEDIAN(total_{prefix}) on observed days", "Source": src_name, "Grain": "District Summary", "Missing-value policy": f"NaN when {obs_field} == 0"},
                {"Field": f"{prefix}_daily_std", "Description": f"Sample std of daily {src_name} total over observed days", "Formula": f"STD(total_{prefix}) on observed days", "Source": src_name, "Grain": "District Summary", "Missing-value policy": f"NaN when {obs_field} < 2"},
                {"Field": f"{prefix}_max_daily", "Description": f"Maximum daily {src_name} total over observed days", "Formula": f"MAX(total_{prefix}) on observed days", "Source": src_name, "Grain": "District Summary", "Missing-value policy": f"NaN when {obs_field} == 0"},
                {"Field": f"{prefix}_min_daily", "Description": f"Minimum daily {src_name} total over observed days", "Formula": f"MIN(total_{prefix}) on observed days", "Source": src_name, "Grain": "District Summary", "Missing-value policy": f"NaN when {obs_field} == 0"},
            )
        ],
        {"Field": "total_calendar_days", "Description": "Total calendar span in days across study period", "Formula": "(max_date - min_date).days + 1", "Source": "Derived", "Grain": "District Summary", "Missing-value policy": "Never missing"},
        {"Field": "missing_calendar_days", "Description": "Calendar days with no reporting in any source", "Formula": "total_calendar_days - active_reporting_days", "Source": "Derived", "Grain": "District Summary", "Missing-value policy": "Never missing"},
        {"Field": "reporting_coverage_pct", "Description": "Percentage of calendar days with >=1 reporting source", "Formula": "active_reporting_days / total_calendar_days * 100", "Source": "Derived", "Grain": "District Summary", "Missing-value policy": "Never missing"},
        {"Field": "mean_daily_active_pincodes", "Description": "Mean distinct active pincodes per observed reporting day", "Formula": "MEAN(active_pincodes) over observed days", "Source": "All", "Grain": "District Summary", "Missing-value policy": "Never missing"},
    ]


def _write_phase3_reports(
    reports_dir: Path,
    agg_results: dict[str, CategoryAggregationResult],
    reconciliation_rows: list[dict[str, Any]],
    district_daily: pd.DataFrame,
    state_daily: pd.DataFrame,
    national_daily: pd.DataFrame,
    district_summary: pd.DataFrame,
    district_calendar: pd.DataFrame,
    validation_summary: dict[str, Any],
    input_fingerprints: dict[str, str],
    output_sizes: dict[str, int],
    runtime_seconds: float,
    peak_memory_mb: float,
    chunk_size: int,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated_utc = datetime.now(timezone.utc).isoformat()

    # 1. Feature Dictionary CSV
    pd.DataFrame(_build_feature_dictionary_rows()).to_csv(
        reports_dir / "phase3_feature_dictionary.csv", index=False
    )

    # 2. Reconciliation Report CSV
    pd.DataFrame(reconciliation_rows).to_csv(
        reports_dir / "phase3_reconciliation_report.csv", index=False
    )

    # 3. Coverage Report CSV
    total_cal_days = int((district_calendar["date"].max() - district_calendar["date"].min()).days + 1)
    coverage_rows: list[dict[str, Any]] = []
    for cat in ("biometric", "demographic", "enrolment"):
        r = agg_results[cat]
        coverage_rows.append(
            {
                "scope": cat,
                "date_min": r.date_min.strftime("%Y-%m-%d"),
                "date_max": r.date_max.strftime("%Y-%m-%d"),
                "unique_dates": r.unique_dates,
                "calendar_span_days": total_cal_days,
                "date_coverage_pct": round((r.unique_dates / total_cal_days) * 100.0, 2),
                "unique_states": r.unique_states,
                "unique_state_district_pairs": r.unique_districts,
                "unique_pincodes": r.unique_pincodes,
                "pincode_daily_rows": len(r.pincode_daily),
                "district_daily_rows": len(r.district_daily),
                "state_daily_rows": len(r.state_daily),
                "national_daily_rows": len(r.national_daily),
            }
        )
    coverage_rows.append(
        {
            "scope": "unified_district_daily",
            "date_min": district_daily["date"].min().strftime("%Y-%m-%d"),
            "date_max": district_daily["date"].max().strftime("%Y-%m-%d"),
            "unique_dates": int(district_daily["date"].nunique()),
            "calendar_span_days": total_cal_days,
            "date_coverage_pct": round((district_daily["date"].nunique() / total_cal_days) * 100.0, 2),
            "unique_states": int(district_daily["state"].nunique()),
            "unique_state_district_pairs": len(district_summary),
            "unique_pincodes": int(
                pd.concat([r.pincode_daily["pincode"] for r in agg_results.values()]).nunique()
            ),
            "pincode_daily_rows": sum(len(r.pincode_daily) for r in agg_results.values()),
            "district_daily_rows": len(district_daily),
            "state_daily_rows": len(state_daily),
            "national_daily_rows": len(national_daily),
        }
    )
    pd.DataFrame(coverage_rows).to_csv(reports_dir / "phase3_coverage_report.csv", index=False)

    # 4. Aggregation Report MD
    agg_lines = [
        "# Phase 3 Aggregation & Reconciliation Report",
        "",
        f"- **Generated (UTC):** `{generated_utc}`",
        f"- **Environment:** Python `{platform.python_version()}`, Pandas `{pd.__version__}`, NumPy `{np.__version__}`, PyArrow `{pa.__version__}`",
        f"- **Chunk/Batch Size:** `{chunk_size:,}` rows | **Runtime:** `{runtime_seconds:.2f}s` | **Peak Traced Memory:** `{peak_memory_mb:.2f} MB`",
        "",
        "## 1. Key Collision Resolution Policy",
        "",
        "Phase 2 retained post-standardisation key collisions sharing `(date, state, district, pincode)`. "
        "Empirical inspection confirmed that 100% of collision groups correspond to distinct raw geographic spellings "
        "(e.g., `Orissa` vs. `Odisha`, `Ananthapur` vs. `Ananthapuramu`, `Andaman & Nicobar Islands` vs. `Andaman and Nicobar Islands`) "
        "reporting additive operational sub-batches on the same day and pincode. Accordingly, Phase 3 sums operational counts at "
        "`(date, state, district, pincode)` before aggregating upward to `(date, state, district)`, `(date, state)`, and `(date)`.",
        "",
        "| Category | Cleaned Input Rows | Collision Groups | Extra Collision Rows Summed | Pincode Daily Rows | District Daily Rows | State Daily Rows | National Daily Rows |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat in ("biometric", "demographic", "enrolment"):
        r = agg_results[cat]
        agg_lines.append(
            f"| {cat} | {r.source_rows:,} | {r.collision_groups:,} | {r.collision_rows:,} | "
            f"{len(r.pincode_daily):,} | {len(r.district_daily):,} | {len(r.state_daily):,} | {len(r.national_daily):,} |"
        )

    agg_lines.extend([
        "",
        "## 2. Unified Feature Store Dimensions & Output Sizes",
        "",
        "| Table | Rows | Columns | Parquet Size (bytes) |",
        "|---|---:|---:|---:|",
        f"| `district_daily_features.parquet` | {len(district_daily):,} | {district_daily.shape[1]} | {output_sizes['district_daily_features.parquet']:,} |",
        f"| `state_daily_features.parquet` | {len(state_daily):,} | {state_daily.shape[1]} | {output_sizes['state_daily_features.parquet']:,} |",
        f"| `national_daily_features.parquet` | {len(national_daily):,} | {national_daily.shape[1]} | {output_sizes['national_daily_features.parquet']:,} |",
        f"| `district_summary_features.parquet` | {len(district_summary):,} | {district_summary.shape[1]} | {output_sizes['district_summary_features.parquet']:,} |",
        f"| `district_calendar_features.parquet` | {len(district_calendar):,} | {district_calendar.shape[1]} | {output_sizes['district_calendar_features.parquet']:,} |",
        "",
        "## 3. Source-to-Aggregate & Unified Reconciliation",
        "",
        "| Scope | Metric | Source Total | Pincode Total | District Total | State Total | National Total | Reconciled |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for row in reconciliation_rows:
        agg_lines.append(
            f"| {row['scope']} | `{row['metric']}` | {row['source_total']:,} | {row['pincode_total']:,} | "
            f"{row['district_total']:,} | {row['state_total']:,} | {row['national_total']:,} | `{row['all_grains_reconciled']}` |"
        )
    agg_lines.extend(["", "## 4. Input SHA-256 Fingerprints", ""])
    for k, v in sorted(input_fingerprints.items()):
        agg_lines.append(f"- `{k}`: `{v}`")
    (reports_dir / "phase3_aggregation_report.md").write_text("\n".join(agg_lines), encoding="utf-8")

    # 5. Geographic Report MD
    only_bio = int((district_daily["biometric_observed"] & ~district_daily["demographic_observed"] & ~district_daily["enrolment_observed"]).sum())
    only_demo = int((~district_daily["biometric_observed"] & district_daily["demographic_observed"] & ~district_daily["enrolment_observed"]).sum())
    only_enrol = int((~district_daily["biometric_observed"] & ~district_daily["demographic_observed"] & district_daily["enrolment_observed"]).sum())
    all_three = int(district_daily["all_sources_observed"].sum())
    partial_two = len(district_daily) - all_three - only_bio - only_demo - only_enrol

    geo_lines = [
        "# Phase 3 Geographic Integration & Coverage Report",
        "",
        f"- **Generated (UTC):** `{generated_utc}`",
        f"- **Canonical States/UTs:** `{district_summary['state'].nunique()}`",
        f"- **Canonical State-District Pairs:** `{len(district_summary):,}`",
        f"- **Districts Observed in All 3 Sources (at least 1 day):** `{int((district_summary['all_sources_observed_days'] > 0).sum()):,}`",
        f"- **Districts Missing Biometric / Demographic / Enrolment Entirely:** "
        f"`{int((district_summary['biometric_observed_days'] == 0).sum())}` / "
        f"`{int((district_summary['demographic_observed_days'] == 0).sum())}` / "
        f"`{int((district_summary['enrolment_observed_days'] == 0).sum())}`",
        "",
        "## Outer-Join Observation Breakdown (`district_daily_features`)",
        "",
        f"- **Total `(date, state, district)` rows:** `{len(district_daily):,}`",
        f"- **All 3 sources observed:** `{all_three:,}` ({all_three/len(district_daily)*100:.2f}%)",
        f"- **Exactly 2 sources observed:** `{partial_two:,}` ({partial_two/len(district_daily)*100:.2f}%)",
        f"- **Biometric only:** `{only_bio:,}`",
        f"- **Demographic only:** `{only_demo:,}`",
        f"- **Enrolment only:** `{only_enrol:,}`",
        "",
        "## Geographic & Pincode Limitations Preserved",
        "",
        "- Multi-state border and historical reorganization pincodes (e.g., Andhra Pradesh / Telangana, Jammu & Kashmir / Ladakh) are preserved with `pincode_multi_state_count` indicators rather than forced into a single guessed state.",
        "- `active_pincodes` counts distinct pincodes with positive activity (`> 0`) per `(date, state, district)` across the union of all three sources, preventing cross-source or cross-district double-counting.",
        "- Legacy undivided districts (e.g., `Andamans`, `Medinipur`) and sub-district/block labels retained from Phase 2 remain state-qualified (`state + district`).",
    ]
    (reports_dir / "phase3_geographic_report.md").write_text("\n".join(geo_lines), encoding="utf-8")

    # 6. Temporal Feature Report MD
    temp_lines = [
        "# Phase 3 Temporal Feature & Calendar Report",
        "",
        f"- **Generated (UTC):** `{generated_utc}`",
        f"- **Calendar Date Span:** `{district_calendar['date'].min().strftime('%Y-%m-%d')}` to `{district_calendar['date'].max().strftime('%Y-%m-%d')}` (`{total_cal_days}` calendar days)",
        f"- **Calendar Scaffold Rows:** `{len(district_calendar):,}` (`{len(district_summary):,}` districts x `{total_cal_days}` days)",
        f"- **Observed District-Days:** `{int(district_calendar['any_source_observed'].sum()):,}` ({district_calendar['any_source_observed'].mean()*100:.2f}%)",
        f"- **Unobserved Calendar Gap Rows (kept as NA, not zero):** `{int((~district_calendar['any_source_observed']).sum()):,}`",
        "",
        "## Reporting Cadence Observation",
        "",
        "The raw operational exports contain sparse monthly snapshots from March–July 2025, **zero reporting dates in August 2025**, and dense near-daily reporting from September–December 2025. Consequently, `lag_1`, `lag_7`, `lag_14`, and strictly shifted `rolling_mean_7`/`rolling_mean_14`/`rolling_std_7`/`rolling_std_14` are computed on the **true contiguous daily calendar** (`shift(1)` excluding date `t`) rather than row-index offsets. Missing historical calendar windows remain `NaN`.",
        "",
        "## Non-Null Temporal Feature Coverage (Observed District-Days)",
        "",
        "| Target | `lag_1` Non-Null | `lag_7` Non-Null | `lag_14` Non-Null | `rolling_mean_7` Non-Null | `rolling_mean_14` Non-Null |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tgt in ("total_enroll", "total_bio", "total_demo"):
        temp_lines.append(
            f"| `{tgt}` | {int(district_daily[f'{tgt}_lag_1'].notna().sum()):,} | "
            f"{int(district_daily[f'{tgt}_lag_7'].notna().sum()):,} | "
            f"{int(district_daily[f'{tgt}_lag_14'].notna().sum()):,} | "
            f"{int(district_daily[f'{tgt}_rolling_mean_7'].notna().sum()):,} | "
            f"{int(district_daily[f'{tgt}_rolling_mean_14'].notna().sum()):,} |"
        )
    (reports_dir / "phase3_temporal_feature_report.md").write_text("\n".join(temp_lines), encoding="utf-8")

    # 7. Data Quality Report MD
    dq_lines = [
        "# Phase 3 Data Quality & Missingness Semantics Report",
        "",
        f"- **Generated (UTC):** `{generated_utc}`",
        f"- **Automated Validation Status:** `{validation_summary}`",
        "",
        "## Missing Reporting vs. Observed Zero Activity",
        "",
        "- Observed zero-count records in cleaned inputs (e.g., `11` biometric rows, `1,653` demographic rows where age counts sum to `0`) are preserved with `*_observed = True` and `total_* = 0`.",
        "- Unobserved `(date, state, district)` combinations retain `*_observed = False` and `pd.NA` in source count columns, preventing artificial zero-inflation of daily averages or rolling windows.",
        "- Zero-denominator ratios (`total_enroll == 0`, `active_pincodes == 0`) and undefined age shares (`total_* == 0`) evaluate to `NaN` cleanly.",
        "- No population-adjusted or synthetic accessibility labels are fabricated.",
    ]
    (reports_dir / "phase3_data_quality_report.md").write_text("\n".join(dq_lines), encoding="utf-8")


def build_feature_store(
    processed_dir: Path,
    reports_dir: Path,
    chunk_size: int = 200_000,
) -> dict[str, Any]:
    """Execute the full Phase 3 aggregation, integration, feature engineering, and validation pipeline."""
    t0 = time.perf_counter()
    tracemalloc.start()

    aggregated_dir = processed_dir / "aggregated"
    feature_store_dir = processed_dir / "feature_store"
    aggregated_dir.mkdir(parents=True, exist_ok=True)
    feature_store_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fingerprint Phase 2 inputs & aggregate each category independently (one at a time)
    input_fingerprints: dict[str, str] = {}
    agg_results: dict[str, CategoryAggregationResult] = {}
    reconciliation_rows: list[dict[str, Any]] = []

    for cat in ("biometric", "demographic", "enrolment"):
        clean_path = processed_dir / f"{cat}_clean.parquet"
        input_fingerprints[clean_path.name] = _file_sha256(clean_path)
        res = aggregate_category(
            category=cat,
            clean_parquet_path=clean_path,
            aggregated_dir=aggregated_dir,
            chunk_size=chunk_size,
        )
        reconciliation_rows.extend(reconcile_category_aggregation(res))
        agg_results[cat] = res

    # 2. Integrate unified district_daily via outer join on (date, state, district)
    district_daily = integrate_district_daily(agg_results)
    district_daily = add_operational_features(district_daily)
    district_daily = add_demographic_features(district_daily)
    district_daily = add_district_reporting_indicators(district_daily)

    # 3. Build unified state_daily and national_daily with exact union active_pincodes
    state_daily = integrate_state_daily(district_daily, agg_results=agg_results)
    state_daily = add_operational_features(state_daily)
    state_daily = add_demographic_features(state_daily)
    state_daily = add_temporal_features(state_daily, group_cols=("state",), calendar_complete=False)

    national_daily = integrate_national_daily(state_daily, agg_results=agg_results)
    national_daily = add_operational_features(national_daily)
    national_daily = add_demographic_features(national_daily)
    national_daily = add_temporal_features(national_daily, group_cols=(), calendar_complete=False)

    # 4. Build calendar scaffold + strictly shifted calendar temporal features
    min_date = min(r.date_min for r in agg_results.values())
    max_date = max(r.date_max for r in agg_results.values())
    total_cal_days = int((max_date - min_date).days + 1)

    district_calendar = build_district_calendar_scaffold(
        district_daily, min_date=min_date, max_date=max_date
    )
    # Propagate static per-district reporting indicators across calendar rows
    dist_meta = district_daily[["state", "district", "district_reporting_days", "district_active_days"]].drop_duplicates()
    district_calendar = district_calendar.drop(columns=["district_reporting_days", "district_active_days"]).merge(
        dist_meta, on=["state", "district"], how="left", validate="many_to_one"
    )
    district_calendar = add_temporal_features(
        district_calendar, group_cols=("state", "district"), calendar_complete=True
    )

    # Align calendar-computed temporal features onto observed district_daily rows
    temporal_feature_cols = [
        c
        for c in district_calendar.columns
        if c not in district_daily.columns and c != "any_source_observed"
    ]
    district_daily = district_daily.merge(
        district_calendar[["date", "state", "district", *temporal_feature_cols]],
        on=["date", "state", "district"],
        how="left",
        validate="one_to_one",
    ).sort_values(["date", "state", "district"]).reset_index(drop=True)

    # 5. Build district summary features
    district_summary = build_district_summary_features(
        district_daily=district_daily,
        agg_results=agg_results,
        total_calendar_days=total_cal_days,
    )

    # 6. Reconcile & validate everything before persisting
    reconciliation_rows.extend(
        reconcile_unified_tables(
            agg_results=agg_results,
            district_daily=district_daily,
            state_daily=state_daily,
            national_daily=national_daily,
        )
    )
    validation_summary = validate_feature_store_tables(
        district_daily=district_daily,
        state_daily=state_daily,
        national_daily=national_daily,
        district_summary=district_summary,
        district_calendar=district_calendar,
    )

    # 7. Save unified feature store Parquet files and verify reopening
    outputs: dict[str, pd.DataFrame] = {
        "district_daily_features.parquet": district_daily,
        "state_daily_features.parquet": state_daily,
        "national_daily_features.parquet": national_daily,
        "district_summary_features.parquet": district_summary,
        "district_calendar_features.parquet": district_calendar,
    }
    output_sizes: dict[str, int] = {}
    for fname, df in outputs.items():
        out_path = feature_store_dir / fname
        df.to_parquet(out_path, index=False, compression="snappy")
        # Verify Parquet can be reopened cleanly
        with out_path.open("rb") as fh:
            meta = pq.ParquetFile(fh).metadata
            if meta.num_rows != len(df):
                raise AssertionError(f"Parquet row count mismatch on reopen for {fname}")
        output_sizes[fname] = int(out_path.stat().st_size)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    runtime_seconds = time.perf_counter() - t0
    peak_memory_mb = peak_bytes / (1024 * 1024)

    _write_phase3_reports(
        reports_dir=reports_dir,
        agg_results=agg_results,
        reconciliation_rows=reconciliation_rows,
        district_daily=district_daily,
        state_daily=state_daily,
        national_daily=national_daily,
        district_summary=district_summary,
        district_calendar=district_calendar,
        validation_summary=validation_summary,
        input_fingerprints=input_fingerprints,
        output_sizes=output_sizes,
        runtime_seconds=runtime_seconds,
        peak_memory_mb=peak_memory_mb,
        chunk_size=chunk_size,
    )

    LOGGER.info(
        "Phase 3 complete in %.2fs (peak traced memory %.2f MB): district_daily=%d, state_daily=%d, national_daily=%d, summary=%d, calendar=%d",
        runtime_seconds,
        peak_memory_mb,
        len(district_daily),
        len(state_daily),
        len(national_daily),
        len(district_summary),
        len(district_calendar),
    )

    return {
        "agg_results": agg_results,
        "reconciliation_rows": reconciliation_rows,
        "validation_summary": validation_summary,
        "output_sizes": output_sizes,
        "runtime_seconds": runtime_seconds,
        "peak_memory_mb": peak_memory_mb,
        "tables": outputs,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Phase 3 Unified Data Engineering & Feature Store.")
    parser.add_argument("--processed-dir", type=Path, default=default_root / "data" / "processed")
    parser.add_argument("--reports-dir", type=Path, default=default_root / "reports")
    parser.add_argument("--chunk-size", type=int, default=200_000)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        build_feature_store(
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
            chunk_size=args.chunk_size,
        )
        return 0
    except Exception as exc:
        LOGGER.exception("Phase 3 pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
