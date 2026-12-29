"""Exploratory Data Analysis across national, state, district, and age-group dimensions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .analysis_utils import compute_descriptive_stats


def run_national_eda(national_df: pd.DataFrame) -> dict[str, Any]:
    """Compute national totals, category shares, age composition, and descriptive stats."""
    metrics = [
        "total_bio",
        "total_demo",
        "total_enroll",
        "total_operations",
        "bio_age_5_17",
        "bio_age_17_",
        "demo_age_5_17",
        "demo_age_17_",
        "age_0_5",
        "age_5_17",
        "age_18_greater",
        "active_pincodes",
    ]
    desc_rows: list[dict[str, Any]] = []
    for col in metrics:
        s = compute_descriptive_stats(national_df[col])
        desc_rows.append({"grain": "national_daily", "metric": col, **s})

    total_bio_sum = int(national_df["total_bio"].dropna().sum())
    total_demo_sum = int(national_df["total_demo"].dropna().sum())
    total_enroll_sum = int(national_df["total_enroll"].dropna().sum())
    total_ops_sum = int(national_df["total_operations"].dropna().sum())

    bio_5_17 = int(national_df["bio_age_5_17"].dropna().sum())
    bio_17_plus = int(national_df["bio_age_17_"].dropna().sum())
    demo_5_17 = int(national_df["demo_age_5_17"].dropna().sum())
    demo_17_plus = int(national_df["demo_age_17_"].dropna().sum())
    enroll_0_5 = int(national_df["age_0_5"].dropna().sum())
    enroll_5_17 = int(national_df["age_5_17"].dropna().sum())
    enroll_18_plus = int(national_df["age_18_greater"].dropna().sum())

    summary = {
        "reporting_dates_union": int(len(national_df)),
        "biometric_reporting_dates": int(national_df["biometric_observed"].sum()),
        "demographic_reporting_dates": int(national_df["demographic_observed"].sum()),
        "enrolment_reporting_dates": int(national_df["enrolment_observed"].sum()),
        "all_sources_reporting_dates": int(national_df["all_sources_observed"].sum()),
        "total_bio": total_bio_sum,
        "total_demo": total_demo_sum,
        "total_enroll": total_enroll_sum,
        "total_operations": total_ops_sum,
        "bio_share_of_operations_pct": (total_bio_sum / total_ops_sum) * 100.0,
        "demo_share_of_operations_pct": (total_demo_sum / total_ops_sum) * 100.0,
        "enroll_share_of_operations_pct": (total_enroll_sum / total_ops_sum) * 100.0,
        "age_composition": {
            "bio_5_17_share_pct": (bio_5_17 / total_bio_sum) * 100.0,
            "bio_17_plus_share_pct": (bio_17_plus / total_bio_sum) * 100.0,
            "demo_5_17_share_pct": (demo_5_17 / total_demo_sum) * 100.0,
            "demo_17_plus_share_pct": (demo_17_plus / total_demo_sum) * 100.0,
            "enroll_0_5_share_pct": (enroll_0_5 / total_enroll_sum) * 100.0,
            "enroll_5_17_share_pct": (enroll_5_17 / total_enroll_sum) * 100.0,
            "enroll_18_plus_share_pct": (enroll_18_plus / total_enroll_sum) * 100.0,
        },
    }
    return {
        "national_stats_df": pd.DataFrame(desc_rows),
        "national_summary": summary,
    }


def run_state_eda(
    state_df: pd.DataFrame,
    district_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Produce state-level descriptive statistics and per-category rankings."""
    dist_counts = district_summary_df.groupby("state", as_index=False).agg(
        total_canonical_districts=("district", "nunique"),
        state_unique_active_pincodes_sum_of_district=("active_pincodes", "sum"),
        multi_state_pincode_districts=("pincode_multi_state_count", lambda s: int((s > 0).sum())),
    )

    work = state_df.copy()
    for col in ("total_bio", "total_demo", "total_enroll", "total_operations", "active_pincodes", "observed_districts"):
        work[f"_{col}_f"] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)

    grouped = work.groupby("state", sort=True, as_index=False).agg(
        observed_reporting_days=("date", "nunique"),
        biometric_observed_days=("biometric_observed", "sum"),
        demographic_observed_days=("demographic_observed", "sum"),
        enrolment_observed_days=("enrolment_observed", "sum"),
        all_sources_observed_days=("all_sources_observed", "sum"),
        total_bio=("total_bio", "sum"),
        total_demo=("total_demo", "sum"),
        total_enroll=("total_enroll", "sum"),
        total_operations=("total_operations", "sum"),
        bio_age_5_17=("bio_age_5_17", "sum"),
        bio_age_17_=("bio_age_17_", "sum"),
        demo_age_5_17=("demo_age_5_17", "sum"),
        demo_age_17_=("demo_age_17_", "sum"),
        age_0_5=("age_0_5", "sum"),
        age_5_17=("age_5_17", "sum"),
        age_18_greater=("age_18_greater", "sum"),
        mean_daily_operations=("_total_operations_f", "mean"),
        median_daily_operations=("_total_operations_f", "median"),
        mean_daily_bio=("_total_bio_f", "mean"),
        mean_daily_demo=("_total_demo_f", "mean"),
        mean_daily_enroll=("_total_enroll_f", "mean"),
        mean_daily_active_pincodes=("_active_pincodes_f", "mean"),
        max_daily_active_districts=("_observed_districts_f", "max"),
    )

    out = grouped.merge(dist_counts, on="state", how="left", validate="one_to_one")
    out["bio_share_pct"] = (out["total_bio"] / out["total_operations"]) * 100.0
    out["demo_share_pct"] = (out["total_demo"] / out["total_operations"]) * 100.0
    out["enroll_share_pct"] = (out["total_enroll"] / out["total_operations"]) * 100.0

    # Category-specific age shares at state level
    out["enroll_child_share_pct"] = np.where(out["total_enroll"] > 0, (out["age_0_5"] / out["total_enroll"]) * 100.0, np.nan)
    out["bio_child_share_pct"] = np.where(out["total_bio"] > 0, (out["bio_age_5_17"] / out["total_bio"]) * 100.0, np.nan)
    out["demo_child_share_pct"] = np.where(out["total_demo"] > 0, (out["demo_age_5_17"] / out["total_demo"]) * 100.0, np.nan)

    # Explicit metric-based rankings
    out["rank_total_operations"] = out["total_operations"].rank(ascending=False, method="min").astype(int)
    out["rank_total_bio"] = out["total_bio"].rank(ascending=False, method="min").astype(int)
    out["rank_total_demo"] = out["total_demo"].rank(ascending=False, method="min").astype(int)
    out["rank_total_enroll"] = out["total_enroll"].rank(ascending=False, method="min").astype(int)
    return out.sort_values("rank_total_operations").reset_index(drop=True)


def run_district_eda(
    district_daily_df: pd.DataFrame,
    district_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich district_summary_features with age composition and variability metrics on observed days."""
    work = district_daily_df[
        [
            "state",
            "district",
            "bio_age_5_17",
            "bio_age_17_",
            "demo_age_5_17",
            "demo_age_17_",
            "age_0_5",
            "age_5_17",
            "age_18_greater",
            "total_operations",
        ]
    ].copy()
    work["_ops_f"] = pd.to_numeric(work["total_operations"], errors="coerce").astype(np.float64)

    dist_extra = work.groupby(["state", "district"], sort=True, as_index=False).agg(
        bio_age_5_17_sum=("bio_age_5_17", "sum"),
        bio_age_17_sum=("bio_age_17_", "sum"),
        demo_age_5_17_sum=("demo_age_5_17", "sum"),
        demo_age_17_sum=("demo_age_17_", "sum"),
        age_0_5_sum=("age_0_5", "sum"),
        age_5_17_sum=("age_5_17", "sum"),
        age_18_greater_sum=("age_18_greater", "sum"),
        ops_daily_mean=("_ops_f", "mean"),
        ops_daily_median=("_ops_f", "median"),
        ops_daily_std=("_ops_f", "std"),
        ops_daily_iqr=("_ops_f", lambda s: float(np.nanpercentile(s.dropna(), 75) - np.nanpercentile(s.dropna(), 25)) if s.notna().any() else np.nan),
    )

    out = district_summary_df.merge(dist_extra, on=["state", "district"], how="left", validate="one_to_one")

    # Preserve NA where source had 0 observed days
    tb = pd.to_numeric(out["total_bio_sum"], errors="coerce").astype(np.float64)
    td = pd.to_numeric(out["total_demo_sum"], errors="coerce").astype(np.float64)
    te = pd.to_numeric(out["total_enroll_sum"], errors="coerce").astype(np.float64)
    to = pd.to_numeric(out["total_operations_sum"], errors="coerce").astype(np.float64)

    out["bio_share_pct"] = np.where(to > 0, (tb / to) * 100.0, np.nan)
    out["demo_share_pct"] = np.where(to > 0, (td / to) * 100.0, np.nan)
    out["enroll_share_pct"] = np.where(to > 0, (te / to) * 100.0, np.nan)

    out["bio_child_share"] = np.where(tb > 0, out["bio_age_5_17_sum"].astype(np.float64) / tb, np.nan)
    out["demo_child_share"] = np.where(td > 0, out["demo_age_5_17_sum"].astype(np.float64) / td, np.nan)
    out["enroll_child_share"] = np.where(te > 0, out["age_0_5_sum"].astype(np.float64) / te, np.nan)
    out["enroll_school_age_share"] = np.where(te > 0, out["age_5_17_sum"].astype(np.float64) / te, np.nan)
    out["enroll_adult_share"] = np.where(te > 0, out["age_18_greater_sum"].astype(np.float64) / te, np.nan)
    out["ops_cv"] = np.where(out["ops_daily_mean"] > 0, out["ops_daily_std"] / out["ops_daily_mean"], np.nan)

    return out.sort_values(["state", "district"]).reset_index(drop=True)
