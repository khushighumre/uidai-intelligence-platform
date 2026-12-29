"""Descriptive outlier analysis using IQR and MAD on comparable district cohorts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _detect_iqr_and_mad_outliers(
    df: pd.DataFrame,
    value_col: str,
    category: str,
    reference_label: str,
    coverage_col: str,
) -> list[dict[str, Any]]:
    """Flag upper/lower IQR (1.5x) and modified Z-score (|MZ| > 3.5) statistical outliers."""
    sub = df.dropna(subset=[value_col]).copy()
    vals = pd.to_numeric(sub[value_col], errors="coerce").to_numpy(dtype=np.float64)
    if vals.size < 10:
        return []

    q25, median, q75 = np.percentile(vals, [25, 50, 75])
    iqr = float(q75 - q25)
    iqr_upper = float(q75 + 1.5 * iqr)
    iqr_lower = float(q25 - 1.5 * iqr)

    abs_dev = np.abs(vals - median)
    mad = float(np.median(abs_dev))
    mad_upper = float(median + (3.5 * mad / 0.6745)) if mad > 0 else np.nan
    mad_lower = float(median - (3.5 * mad / 0.6745)) if mad > 0 else np.nan

    results: list[dict[str, Any]] = []
    for row_idx, row in enumerate(sub.itertuples(index=False)):
        val = float(vals[row_idx])
        dq_flags: list[str] = []
        if getattr(row, "pincode_multi_state_count", 0) > 0:
            dq_flags.append("contains_multistate_pincodes")
        if getattr(row, "enrolment_observed_days", 1) == 0:
            dq_flags.append("missing_enrolment_source")
        if getattr(row, "biometric_observed_days", 1) == 0:
            dq_flags.append("missing_biometric_source")
        if getattr(row, "demographic_observed_days", 1) == 0:
            dq_flags.append("missing_demographic_source")

        cov_val = float(getattr(row, coverage_col))
        is_iqr = iqr > 0 and (val > iqr_upper or val < iqr_lower)
        is_mad = mad > 0 and (abs(0.6745 * (val - median) / mad) > 3.5)

        det_methods: list[str] = []
        if is_iqr:
            det_methods.append("IQR_1.5x")
        if is_mad:
            det_methods.append("MAD_modified_z_gt_3.5")
        if not det_methods:
            continue

        det_flags_str = "|".join(det_methods)
        dq_flags_str = "|".join(dq_flags) if dq_flags else "none"
        direction = "upper" if val >= median else "lower"

        if is_iqr:
            results.append(
                {
                    "state": row.state,
                    "district": row.district,
                    "category": category,
                    "metric": value_col,
                    "observed_value": val,
                    "reference_distribution": reference_label,
                    "detection_method": "IQR_1.5x",
                    "outlier_direction": direction,
                    "threshold": iqr_upper if direction == "upper" else iqr_lower,
                    "reference_median": float(median),
                    "reporting_coverage": cov_val,
                    "pincode_multi_state_count": int(getattr(row, "pincode_multi_state_count", 0)),
                    "outlier_detection_flags": det_flags_str,
                    "data_quality_flags": dq_flags_str,
                }
            )

        if is_mad:
            results.append(
                {
                    "state": row.state,
                    "district": row.district,
                    "category": category,
                    "metric": value_col,
                    "observed_value": val,
                    "reference_distribution": reference_label,
                    "detection_method": "MAD_modified_z_gt_3.5",
                    "outlier_direction": direction,
                    "threshold": mad_upper if direction == "upper" else mad_lower,
                    "reference_median": float(median),
                    "reporting_coverage": cov_val,
                    "pincode_multi_state_count": int(getattr(row, "pincode_multi_state_count", 0)),
                    "outlier_detection_flags": det_flags_str,
                    "data_quality_flags": dq_flags_str,
                }
            )

    return results


def run_outlier_analysis(
    district_daily_df: pd.DataFrame,
    district_summary_df: pd.DataFrame,
) -> dict[str, Any]:
    """Identify statistically unusual district patterns within comparable reporting windows."""
    dense = district_daily_df[district_daily_df["date"] >= pd.Timestamp("2025-09-01")].copy()
    for col in ("total_bio", "total_demo", "total_enroll", "total_operations", "bio_to_enroll_ratio", "demo_to_enroll_ratio"):
        dense[f"_{col}_f"] = pd.to_numeric(dense[col], errors="coerce").astype(np.float64)

    dense_cohort = dense.groupby(["state", "district"], as_index=False).agg(
        sep_dec_observed_days=("date", "nunique"),
        bio_days=("biometric_observed", "sum"),
        demo_days=("demographic_observed", "sum"),
        enroll_days=("enrolment_observed", "sum"),
        sep_dec_bio_mean=("_total_bio_f", "mean"),
        sep_dec_demo_mean=("_total_demo_f", "mean"),
        sep_dec_enroll_mean=("_total_enroll_f", "mean"),
        sep_dec_ops_mean=("_total_operations_f", "mean"),
        sep_dec_bio_to_enroll_median=("_bio_to_enroll_ratio_f", "median"),
        sep_dec_demo_to_enroll_median=("_demo_to_enroll_ratio_f", "median"),
    )
    meta_cols = district_summary_df[
        [
            "state",
            "district",
            "reporting_coverage_pct",
            "pincode_multi_state_count",
            "biometric_observed_days",
            "demographic_observed_days",
            "enrolment_observed_days",
        ]
    ]
    dense_cohort = dense_cohort.merge(meta_cols, on=["state", "district"], how="left", validate="one_to_one")
    comparable_20 = dense_cohort[dense_cohort["sep_dec_observed_days"] >= 20].copy()

    outlier_rows: list[dict[str, Any]] = []
    specs = [
        (comparable_20[comparable_20["bio_days"] >= 20], "sep_dec_bio_mean", "biometric", "sep_dec_ge20_days_districts", "sep_dec_observed_days"),
        (comparable_20[comparable_20["demo_days"] >= 20], "sep_dec_demo_mean", "demographic", "sep_dec_ge20_days_districts", "sep_dec_observed_days"),
        (comparable_20[comparable_20["enroll_days"] >= 20], "sep_dec_enroll_mean", "enrolment", "sep_dec_ge20_days_districts", "sep_dec_observed_days"),
        (comparable_20, "sep_dec_ops_mean", "all_operations", "sep_dec_ge20_days_districts", "sep_dec_observed_days"),
        (comparable_20[(comparable_20["bio_days"] >= 20) & (comparable_20["enroll_days"] >= 20)], "sep_dec_bio_to_enroll_median", "biometric_vs_enrolment", "sep_dec_ge20_days_districts", "sep_dec_observed_days"),
        (comparable_20[(comparable_20["demo_days"] >= 20) & (comparable_20["enroll_days"] >= 20)], "sep_dec_demo_to_enroll_median", "demographic_vs_enrolment", "sep_dec_ge20_days_districts", "sep_dec_observed_days"),
        (district_summary_df, "total_bio_sum", "biometric", "all_observed_districts_cumulative", "reporting_coverage_pct"),
        (district_summary_df, "total_demo_sum", "demographic", "all_observed_districts_cumulative", "reporting_coverage_pct"),
        (district_summary_df, "total_enroll_sum", "enrolment", "all_observed_districts_cumulative", "reporting_coverage_pct"),
    ]
    for sub_df, metric_col, cat_lbl, ref_lbl, cov_col in specs:
        outlier_rows.extend(_detect_iqr_and_mad_outliers(sub_df, metric_col, cat_lbl, ref_lbl, cov_col))

    out_df = pd.DataFrame(outlier_rows)
    if not out_df.empty:
        out_df = out_df.sort_values(
            ["category", "metric", "detection_method", "observed_value"],
            ascending=[True, True, True, False],
        ).reset_index(drop=True)

    spike_days = district_daily_df[
        pd.to_numeric(district_daily_df["total_demo"], errors="coerce").fillna(0) >= 10_000
    ][["date", "state", "district", "total_demo", "total_bio", "total_enroll"]].copy()

    return {
        "outlier_df": out_df,
        "comparable_cohort_size": int(len(comparable_20)),
        "daily_high_demo_spikes_ge_10000": spike_days,
    }
