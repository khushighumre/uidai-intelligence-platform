"""Phase 4 Orchestrator: Exploratory, Temporal, Statistical, Geographic & Outlier Analysis.

Reproducible entry point:
    python -m src.analysis.run_phase4
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pandas as pd

from ..visualization.eda_plots import generate_eda_plots
from ..visualization.geographic_plots import generate_geographic_plots
from ..visualization.statistical_plots import generate_statistical_plots
from ..visualization.temporal_plots import generate_temporal_plots
from .analysis_utils import verify_phase3_inputs
from .distribution_analysis import analyze_category_distributions
from .eda import run_district_eda, run_national_eda, run_state_eda
from .geographic_analysis import run_geographic_analysis
from .outlier_analysis import run_outlier_analysis
from .research_findings import (
    write_all_phase4_reports,
    write_outlier_report_md,
    write_research_findings_md,
    write_statistical_report_md,
)
from .statistical_analysis import run_correlation_analysis, run_hypothesis_tests
from .temporal_analysis import run_temporal_analysis

LOGGER = logging.getLogger("uidai.phase4.run")

# Column subsets needed from large Parquet files to keep RAM usage minimal
DISTRICT_DAILY_COLS: list[str] = [
    "date",
    "state",
    "district",
    "bio_age_5_17",
    "bio_age_17_",
    "total_bio",
    "biometric_observed",
    "demo_age_5_17",
    "demo_age_17_",
    "total_demo",
    "demographic_observed",
    "age_0_5",
    "age_5_17",
    "age_18_greater",
    "total_enroll",
    "enrolment_observed",
    "all_sources_observed",
    "active_pincodes",
    "total_operations",
    "bio_to_enroll_ratio",
    "demo_to_enroll_ratio",
    "child_enrollment_share",
    "is_weekend",
]


def run_phase4_pipeline(
    processed_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Execute full Phase 4 analytical pipeline without modifying Phase 1-3 artifacts."""
    t0 = time.perf_counter()
    tracemalloc.start()

    feature_store_dir = processed_dir / "feature_store"
    analysis_out_dir = processed_dir / "analysis"
    phase4_reports_dir = reports_dir / "phase4"
    figures_dir = phase4_reports_dir / "figures"

    analysis_out_dir.mkdir(parents=True, exist_ok=True)
    phase4_reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Input integrity verification
    LOGGER.info("Step 1/9: Auditing Phase 3 feature store inputs...")
    input_audit = verify_phase3_inputs(feature_store_dir=feature_store_dir, processed_dir=processed_dir)

    # Load required tables with column selection where beneficial
    national_df = pd.read_parquet(feature_store_dir / "national_daily_features.parquet")
    state_df = pd.read_parquet(feature_store_dir / "state_daily_features.parquet")
    district_summary_df = pd.read_parquet(feature_store_dir / "district_summary_features.parquet")
    district_daily_df = pd.read_parquet(
        feature_store_dir / "district_daily_features.parquet",
        columns=DISTRICT_DAILY_COLS,
    )
    district_calendar_meta_df = pd.read_parquet(
        feature_store_dir / "district_calendar_features.parquet",
        columns=["date", "state", "district", "any_source_observed"],
    )

    # 2. Descriptive EDA
    LOGGER.info("Step 2/9: Running national, state, and district EDA...")
    national_eda = run_national_eda(national_df)
    state_summary_df = run_state_eda(state_df, district_summary_df)
    district_eda_df = run_district_eda(district_daily_df, district_summary_df)

    # 3. Distribution diagnostics
    LOGGER.info("Step 3/9: Running distribution diagnostics...")
    dist_stats_df = analyze_category_distributions(
        national_df=national_df,
        state_df=state_df,
        district_daily_df=district_daily_df,
        district_summary_df=district_summary_df,
    )

    # 4. Temporal & cadence analysis
    LOGGER.info("Step 4/9: Running temporal & reporting-cadence analysis...")
    temporal_res = run_temporal_analysis(
        national_df=national_df,
        district_daily_df=district_daily_df,
        district_calendar_df=district_calendar_meta_df,
    )
    del district_calendar_meta_df

    # 5. Statistical correlation & hypothesis testing
    LOGGER.info("Step 5/9: Running correlation & FDR-corrected hypothesis tests...")
    corr_df = run_correlation_analysis(
        national_df=national_df,
        state_summary_df=state_summary_df,
        district_daily_df=district_daily_df,
        district_summary_df=district_summary_df,
    )
    hyp_df = run_hypothesis_tests(
        national_df=national_df,
        district_daily_df=district_daily_df,
        district_summary_df=district_summary_df,
    )

    # 6. Geographic analysis
    LOGGER.info("Step 6/9: Running geographic concentration & coverage analysis...")
    geo_res = run_geographic_analysis(
        state_df=state_df,
        state_summary_df=state_summary_df,
        district_summary_df=district_summary_df,
    )

    # 7. Outlier analysis
    LOGGER.info("Step 7/9: Running robust IQR & MAD outlier analysis...")
    outlier_res = run_outlier_analysis(
        district_daily_df=district_daily_df,
        district_summary_df=district_summary_df,
    )

    # 8. Export analytical CSV tables
    LOGGER.info("Step 8/9: Writing analytical CSV outputs...")
    national_eda["national_stats_df"].to_csv(analysis_out_dir / "national_descriptive_statistics.csv", index=False)
    state_summary_df.to_csv(analysis_out_dir / "state_descriptive_statistics.csv", index=False)
    district_eda_df.to_csv(analysis_out_dir / "district_descriptive_statistics.csv", index=False)
    dist_stats_df.to_csv(analysis_out_dir / "category_distribution_statistics.csv", index=False)
    corr_df.to_csv(analysis_out_dir / "correlation_results.csv", index=False)
    hyp_df.to_csv(analysis_out_dir / "hypothesis_test_results.csv", index=False)
    outlier_res["outlier_df"].to_csv(analysis_out_dir / "outlier_results.csv", index=False)
    temporal_res["monthly_coverage_df"].to_csv(analysis_out_dir / "reporting_coverage_statistics.csv", index=False)

    # 9. Generate visualizations
    LOGGER.info("Step 9/9: Generating publication-quality PNG figures...")
    generated_figures: list[str] = []
    generated_figures.extend(
        generate_eda_plots(
            figures_dir=figures_dir,
            national_summary=national_eda["national_summary"],
            state_summary_df=state_summary_df,
            district_daily_df=district_daily_df,
            district_summary_df=district_summary_df,
        )
    )
    generated_figures.extend(
        generate_temporal_plots(
            figures_dir=figures_dir,
            national_df=national_df,
            monthly_cov_df=temporal_res["monthly_coverage_df"],
            weekday_dense_df=temporal_res["weekday_dense_df"],
        )
    )
    generated_figures.extend(
        generate_statistical_plots(
            figures_dir=figures_dir,
            district_summary_df=district_summary_df,
            corr_df=corr_df,
            outlier_df=outlier_res["outlier_df"],
        )
    )
    generated_figures.extend(
        generate_geographic_plots(
            figures_dir=figures_dir,
            state_month_cov=geo_res["state_month_coverage_pivot"],
        )
    )

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    runtime_seconds = time.perf_counter() - t0
    peak_memory_mb = peak_bytes / (1024 * 1024)

    # 10. Write research & analytical Markdown reports
    write_all_phase4_reports(
        reports_dir=phase4_reports_dir,
        national_eda=national_eda,
        state_summary_df=state_summary_df,
        district_eda_df=district_eda_df,
        dist_stats_df=dist_stats_df,
        temporal_res=temporal_res,
        corr_df=corr_df,
        hyp_df=hyp_df,
        geo_res=geo_res,
        outlier_res=outlier_res,
        generated_figures=generated_figures,
        runtime_seconds=runtime_seconds,
        peak_memory_mb=peak_memory_mb,
    )

    # Final validation gate: verify Phase 3 hashes did not change & all outputs exist
    post_audit = verify_phase3_inputs(feature_store_dir=feature_store_dir, processed_dir=processed_dir)
    for k, v in input_audit.items():
        if post_audit[k]["sha256"] != v["sha256"]:
            raise AssertionError(f"Phase 3 artifact modified during Phase 4: {k}")

    LOGGER.info(
        "Phase 4 complete in %.2fs (peak traced memory %.2f MB): %d figures, 8 CSVs, 8 reports",
        runtime_seconds,
        peak_memory_mb,
        len(generated_figures),
    )
    return {
        "input_audit": input_audit,
        "national_eda": national_eda,
        "state_summary_df": state_summary_df,
        "district_eda_df": district_eda_df,
        "dist_stats_df": dist_stats_df,
        "temporal_res": temporal_res,
        "corr_df": corr_df,
        "hyp_df": hyp_df,
        "geo_res": geo_res,
        "outlier_res": outlier_res,
        "generated_figures": generated_figures,
        "runtime_seconds": runtime_seconds,
        "peak_memory_mb": peak_memory_mb,
    }


def refresh_affected_phase4_outputs(
    processed_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Regenerate only Phase 4.1 audited outputs (statistical CSVs, outlier CSV, and 3 MD reports)."""
    t0 = time.perf_counter()
    tracemalloc.start()

    feature_store_dir = processed_dir / "feature_store"
    analysis_out_dir = processed_dir / "analysis"
    phase4_reports_dir = reports_dir / "phase4"
    figures_dir = phase4_reports_dir / "figures"

    input_audit = verify_phase3_inputs(feature_store_dir=feature_store_dir, processed_dir=processed_dir)

    national_df = pd.read_parquet(feature_store_dir / "national_daily_features.parquet")
    state_df = pd.read_parquet(feature_store_dir / "state_daily_features.parquet")
    district_summary_df = pd.read_parquet(feature_store_dir / "district_summary_features.parquet")
    district_daily_df = pd.read_parquet(
        feature_store_dir / "district_daily_features.parquet",
        columns=DISTRICT_DAILY_COLS,
    )

    national_eda = run_national_eda(national_df)
    state_summary_df = run_state_eda(state_df, district_summary_df)
    district_eda_df = run_district_eda(district_daily_df, district_summary_df)
    geo_res = run_geographic_analysis(
        state_df=state_df,
        state_summary_df=state_summary_df,
        district_summary_df=district_summary_df,
    )

    corr_df = run_correlation_analysis(
        national_df=national_df,
        state_summary_df=state_summary_df,
        district_daily_df=district_daily_df,
        district_summary_df=district_summary_df,
    )
    hyp_df = run_hypothesis_tests(
        national_df=national_df,
        district_daily_df=district_daily_df,
        district_summary_df=district_summary_df,
    )
    outlier_res = run_outlier_analysis(
        district_daily_df=district_daily_df,
        district_summary_df=district_summary_df,
    )

    corr_df.to_csv(analysis_out_dir / "correlation_results.csv", index=False)
    hyp_df.to_csv(analysis_out_dir / "hypothesis_test_results.csv", index=False)
    outlier_res["outlier_df"].to_csv(analysis_out_dir / "outlier_results.csv", index=False)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    runtime_seconds = time.perf_counter() - t0
    peak_memory_mb = peak_bytes / (1024 * 1024)

    existing_figs = sorted(str(p) for p in figures_dir.glob("*.png"))
    write_statistical_report_md(reports_dir=phase4_reports_dir, corr_df=corr_df, hyp_df=hyp_df)
    write_outlier_report_md(reports_dir=phase4_reports_dir, outlier_res=outlier_res)
    write_research_findings_md(
        reports_dir=phase4_reports_dir,
        national_eda=national_eda,
        district_eda_df=district_eda_df,
        corr_df=corr_df,
        hyp_df=hyp_df,
        geo_res=geo_res,
        generated_figures=existing_figs,
        runtime_seconds=runtime_seconds,
        peak_memory_mb=peak_memory_mb,
    )

    post_audit = verify_phase3_inputs(feature_store_dir=feature_store_dir, processed_dir=processed_dir)
    for k, v in input_audit.items():
        if post_audit[k]["sha256"] != v["sha256"]:
            raise AssertionError(f"Phase 3 artifact modified during Phase 4.1 refresh: {k}")

    LOGGER.info(
        "Phase 4.1 affected outputs refreshed in %.2fs (peak traced memory %.2f MB)",
        runtime_seconds,
        peak_memory_mb,
    )
    return {
        "corr_df": corr_df,
        "hyp_df": hyp_df,
        "outlier_res": outlier_res,
        "runtime_seconds": runtime_seconds,
        "peak_memory_mb": peak_memory_mb,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Phase 4 Exploratory & Statistical Analysis.")
    parser.add_argument("--processed-dir", type=Path, default=default_root / "data" / "processed")
    parser.add_argument("--reports-dir", type=Path, default=default_root / "reports")
    parser.add_argument("--affected-only", action="store_true", help="Refresh only Phase 4.1 audited outputs.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        if args.affected_only:
            refresh_affected_phase4_outputs(processed_dir=args.processed_dir, reports_dir=args.reports_dir)
        else:
            run_phase4_pipeline(processed_dir=args.processed_dir, reports_dir=args.reports_dir)
        return 0
    except Exception as exc:
        LOGGER.exception("Phase 4 execution failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
