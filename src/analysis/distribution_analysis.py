"""Distribution shape, zero-inflation, and non-normality diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .analysis_utils import compute_descriptive_stats


def analyze_category_distributions(
    national_df: pd.DataFrame,
    state_df: pd.DataFrame,
    district_daily_df: pd.DataFrame,
    district_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute distribution statistics across grains using strictly observed values."""
    specs = [
        ("national_daily", national_df, ("total_bio", "total_demo", "total_enroll", "total_operations")),
        ("state_daily", state_df, ("total_bio", "total_demo", "total_enroll", "total_operations")),
        ("district_daily_observed", district_daily_df, ("total_bio", "total_demo", "total_enroll", "total_operations")),
        ("district_summary", district_summary_df, ("total_bio_sum", "total_demo_sum", "total_enroll_sum", "total_operations_sum")),
    ]

    rows: list[dict[str, Any]] = []
    for grain_name, df, cols in specs:
        for col in cols:
            st = compute_descriptive_stats(df[col])
            mean_v = st["mean"]
            med_v = st["median"]
            mean_to_median = (mean_v / med_v) if (med_v is not None and not np.isnan(med_v) and med_v > 0) else np.nan
            p99 = float(np.nanpercentile(pd.to_numeric(df[col], errors="coerce").dropna(), 99)) if st["count"] > 0 else np.nan
            skew_v = st["skewness"]
            if skew_v is None or np.isnan(skew_v):
                shape = "undefined"
            elif skew_v > 2.0:
                shape = "highly_right_skewed"
            elif skew_v > 0.5:
                shape = "moderately_right_skewed"
            elif skew_v < -0.5:
                shape = "left_skewed"
            else:
                shape = "approximately_symmetric"

            rows.append(
                {
                    "grain": grain_name,
                    "metric": col,
                    **st,
                    "p99": p99,
                    "mean_to_median_ratio": mean_to_median,
                    "distribution_shape": shape,
                }
            )
    return pd.DataFrame(rows)
