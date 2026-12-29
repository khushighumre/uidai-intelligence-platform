"""Geographic concentration, coverage, and multi-state pincode analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_gini(values: np.ndarray) -> float:
    """Compute descriptive Gini concentration coefficient on non-negative values."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    arr = arr[~np.isnan(arr)]
    n = arr.size
    if n == 0 or np.sum(arr) == 0.0:
        return np.nan
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def run_geographic_analysis(
    state_df: pd.DataFrame,
    state_summary_df: pd.DataFrame,
    district_summary_df: pd.DataFrame,
) -> dict[str, Any]:
    """Analyze geographic concentration, reporting coverage, and multi-state pincode incidence."""
    total_ops = float(state_summary_df["total_operations"].sum())
    state_sorted = state_summary_df.sort_values("total_operations", ascending=False).reset_index(drop=True)
    top5_share_pct = float(state_sorted.head(5)["total_operations"].sum() / total_ops * 100.0) if total_ops > 0 else np.nan
    top10_share_pct = float(state_sorted.head(10)["total_operations"].sum() / total_ops * 100.0) if total_ops > 0 else np.nan

    state_gini = compute_gini(state_sorted["total_operations"].to_numpy(dtype=np.float64))
    dist_gini = compute_gini(district_summary_df["total_operations_sum"].to_numpy(dtype=np.float64))

    top10_dist_share_pct = float(
        district_summary_df.sort_values("total_operations_sum", ascending=False)
        .head(10)["total_operations_sum"]
        .sum()
        / total_ops
        * 100.0
    ) if total_ops > 0 else np.nan

    # Multi-state pincode incidence by state
    multi_dist = district_summary_df[district_summary_df["pincode_multi_state_count"] > 0].copy()
    multi_by_state = (
        multi_dist.groupby("state", as_index=False)
        .agg(
            districts_with_multistate_pincodes=("district", "nunique"),
            sum_district_multistate_pincode_counts=("pincode_multi_state_count", "sum"),
        )
        .sort_values("districts_with_multistate_pincodes", ascending=False)
    )

    # Incomplete-source districts
    incomplete_districts = district_summary_df[
        (district_summary_df["biometric_observed_days"] == 0)
        | (district_summary_df["demographic_observed_days"] == 0)
        | (district_summary_df["enrolment_observed_days"] == 0)
    ][
        [
            "state",
            "district",
            "active_reporting_days",
            "biometric_observed_days",
            "demographic_observed_days",
            "enrolment_observed_days",
            "total_operations_sum",
            "active_pincodes",
            "pincode_multi_state_count",
        ]
    ].sort_values(["state", "district"])

    # State x month reporting coverage matrix (observed reporting days per month)
    st_m = state_df.copy()
    st_m["year_month"] = st_m["date"].dt.strftime("%Y-%m")
    state_month_cov = (
        st_m.pivot_table(
            index="state",
            columns="year_month",
            values="date",
            aggfunc="nunique",
            fill_value=0,
        )
        .sort_index()
    )
    # Ensure August 2025 appears explicitly with 0 reporting dates
    if "2025-08" not in state_month_cov.columns:
        state_month_cov["2025-08"] = 0
    state_month_cov = state_month_cov[sorted(state_month_cov.columns)]

    return {
        "concentration_metrics": {
            "state_gini_total_operations": state_gini,
            "district_gini_total_operations": dist_gini,
            "top5_states_share_pct": top5_share_pct,
            "top10_states_share_pct": top10_share_pct,
            "top10_districts_share_pct": top10_dist_share_pct,
            "districts_with_multistate_pincodes": int(len(multi_dist)),
            "incomplete_source_districts_count": int(len(incomplete_districts)),
        },
        "multi_state_by_state_df": multi_by_state,
        "incomplete_districts_df": incomplete_districts,
        "state_month_coverage_pivot": state_month_cov,
    }
