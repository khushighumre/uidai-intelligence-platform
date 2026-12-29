"""District-level geographic reporting indicators and summary table builder."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data_engineering.aggregation import CategoryAggregationResult


def add_district_reporting_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-(state, district) observed reporting_days and positive-activity active_days."""
    out = df.copy()
    any_obs = (
        out["biometric_observed"].astype(bool)
        | out["demographic_observed"].astype(bool)
        | out["enrolment_observed"].astype(bool)
    )
    pos_act = any_obs & (out["total_operations"].fillna(0) > 0)

    out["_obs_day"] = any_obs.astype(np.int64)
    out["_act_day"] = pos_act.astype(np.int64)

    out["district_reporting_days"] = (
        out.groupby(["state", "district"])["_obs_day"].transform("sum").astype(np.int64)
    )
    out["district_active_days"] = (
        out.groupby(["state", "district"])["_act_day"].transform("sum").astype(np.int64)
    )
    out.drop(columns=["_obs_day", "_act_day"], inplace=True)
    return out


def build_district_summary_features(
    district_daily: pd.DataFrame,
    agg_results: dict[str, CategoryAggregationResult],
    total_calendar_days: int,
) -> pd.DataFrame:
    """Build one summary row per (state, district) without treating unreported days as zero."""
    if district_daily.empty:
        raise ValueError("district_daily is empty")

    # Distinct pincodes & multi-state pincodes across ALL dates for each (state, district)
    pin_frames: list[pd.DataFrame] = []
    for res in agg_results.values():
        tot_col = res.spec.total_column
        sub = res.pincode_daily[["state", "district", "pincode", "pincode_multi_state_flag", tot_col]].copy()
        sub["_active"] = sub[tot_col] > 0
        pin_frames.append(sub[["state", "district", "pincode", "pincode_multi_state_flag", "_active"]])

    pin_union = (
        pd.concat(pin_frames, ignore_index=True)
        .groupby(["state", "district", "pincode"], as_index=False)
        .agg({"pincode_multi_state_flag": "max", "_active": "max"})
    )
    pin_union["_active_pin"] = np.where(pin_union["_active"], pin_union["pincode"], pd.NA)
    pin_union["_multi_pin"] = np.where(pin_union["pincode_multi_state_flag"], pin_union["pincode"], pd.NA)
    dist_pin_summary = pin_union.groupby(["state", "district"], as_index=False).agg(
        active_pincodes=("_active_pin", "nunique"),
        observed_pincodes=("pincode", "nunique"),
        pincode_multi_state_count=("_multi_pin", "nunique"),
    )

    df = district_daily.copy()
    df["_pos_ops"] = (df["total_operations"].fillna(0) > 0).astype(np.int64)
    df["_bio_obs_i"] = df["biometric_observed"].astype(np.int64)
    df["_demo_obs_i"] = df["demographic_observed"].astype(np.int64)
    df["_enrol_obs_i"] = df["enrolment_observed"].astype(np.int64)
    df["_all_obs_i"] = df["all_sources_observed"].astype(np.int64)

    # Convert nullable Int64 to float64 for clean NaN-aware mean/median/std/min/max
    for col in ("total_enroll", "total_bio", "total_demo", "total_operations", "active_pincodes"):
        df[f"_{col}_f"] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

    summary = df.groupby(["state", "district"], sort=True, as_index=False).agg(
        first_observed_date=("date", "min"),
        last_observed_date=("date", "max"),
        active_reporting_days=("date", "nunique"),
        district_active_days=("_pos_ops", "sum"),
        biometric_observed_days=("_bio_obs_i", "sum"),
        demographic_observed_days=("_demo_obs_i", "sum"),
        enrolment_observed_days=("_enrol_obs_i", "sum"),
        all_sources_observed_days=("_all_obs_i", "sum"),
        total_enroll_sum=("total_enroll", "sum"),
        total_bio_sum=("total_bio", "sum"),
        total_demo_sum=("total_demo", "sum"),
        total_operations_sum=("total_operations", "sum"),
        enroll_daily_mean=("_total_enroll_f", "mean"),
        enroll_daily_median=("_total_enroll_f", "median"),
        enroll_daily_std=("_total_enroll_f", "std"),
        enroll_max_daily=("_total_enroll_f", "max"),
        enroll_min_daily=("_total_enroll_f", "min"),
        bio_daily_mean=("_total_bio_f", "mean"),
        bio_daily_median=("_total_bio_f", "median"),
        bio_daily_std=("_total_bio_f", "std"),
        bio_max_daily=("_total_bio_f", "max"),
        bio_min_daily=("_total_bio_f", "min"),
        demo_daily_mean=("_total_demo_f", "mean"),
        demo_daily_median=("_total_demo_f", "median"),
        demo_daily_std=("_total_demo_f", "std"),
        demo_max_daily=("_total_demo_f", "max"),
        demo_min_daily=("_total_demo_f", "min"),
        mean_daily_active_pincodes=("_active_pincodes_f", "mean"),
    )

    # Preserve pd.NA where a source had 0 observed reporting days for a district
    summary["total_enroll_sum"] = summary["total_enroll_sum"].astype("Int64").where(
        summary["enrolment_observed_days"] > 0, other=pd.NA
    )
    summary["total_bio_sum"] = summary["total_bio_sum"].astype("Int64").where(
        summary["biometric_observed_days"] > 0, other=pd.NA
    )
    summary["total_demo_sum"] = summary["total_demo_sum"].astype("Int64").where(
        summary["demographic_observed_days"] > 0, other=pd.NA
    )
    summary["total_operations_sum"] = summary["total_operations_sum"].astype("Int64")

    summary["total_calendar_days"] = int(total_calendar_days)
    summary["missing_calendar_days"] = (int(total_calendar_days) - summary["active_reporting_days"]).astype(np.int64)
    summary["reporting_coverage_pct"] = (
        (summary["active_reporting_days"] / float(total_calendar_days)) * 100.0
        if total_calendar_days > 0
        else np.nan
    )

    summary = summary.merge(dist_pin_summary, on=["state", "district"], how="left", validate="one_to_one")
    summary["active_pincodes"] = summary["active_pincodes"].astype(np.int64)
    summary["observed_pincodes"] = summary["observed_pincodes"].astype(np.int64)
    summary["pincode_multi_state_count"] = summary["pincode_multi_state_count"].astype(np.int64)

    return summary.sort_values(["state", "district"]).reset_index(drop=True)
