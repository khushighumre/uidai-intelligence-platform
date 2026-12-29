"""Temporal and reporting-cadence analysis with strict sparse vs. dense separation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def run_temporal_analysis(
    national_df: pd.DataFrame,
    district_daily_df: pd.DataFrame,
    district_calendar_df: pd.DataFrame,
) -> dict[str, Any]:
    """Analyze monthly reporting coverage, August gap, sparse vs dense periods, and Sep-Dec weekdays."""
    # 1. Full 10-month calendar scaffold at month level (2025-03 through 2025-12)
    cal_dates = pd.date_range(
        start=district_calendar_df["date"].min(),
        end=district_calendar_df["date"].max(),
        freq="D",
    )
    month_cal = pd.DataFrame({"date": cal_dates})
    month_cal["year_month"] = month_cal["date"].dt.strftime("%Y-%m")
    cal_days_by_month = month_cal.groupby("year_month", as_index=False).agg(calendar_days=("date", "count"))

    nat = national_df.copy()
    nat["year_month"] = nat["date"].dt.strftime("%Y-%m")
    nat["_bio_obs_i"] = nat["biometric_observed"].astype(int)
    nat["_demo_obs_i"] = nat["demographic_observed"].astype(int)
    nat["_enrol_obs_i"] = nat["enrolment_observed"].astype(int)

    nat_month = nat.groupby("year_month", as_index=False).agg(
        union_reporting_dates=("date", "nunique"),
        biometric_reporting_dates=("_bio_obs_i", "sum"),
        demographic_reporting_dates=("_demo_obs_i", "sum"),
        enrolment_reporting_dates=("_enrol_obs_i", "sum"),
        total_bio=("total_bio", "sum"),
        total_demo=("total_demo", "sum"),
        total_enroll=("total_enroll", "sum"),
        total_operations=("total_operations", "sum"),
    )

    dist_m = district_daily_df.copy()
    dist_m["year_month"] = dist_m["date"].dt.strftime("%Y-%m")
    dist_month_cov = dist_m.groupby("year_month", as_index=False).agg(
        observed_district_days=("date", "count"),
        active_districts=("district", lambda s: len(set(zip(dist_m.loc[s.index, "state"], s)))),
    )

    monthly_cov = cal_days_by_month.merge(nat_month, on="year_month", how="left")
    monthly_cov = monthly_cov.merge(dist_month_cov, on="year_month", how="left")

    for col in (
        "union_reporting_dates",
        "biometric_reporting_dates",
        "demographic_reporting_dates",
        "enrolment_reporting_dates",
        "observed_district_days",
        "active_districts",
    ):
        monthly_cov[col] = monthly_cov[col].fillna(0).astype(int)

    # IMPORTANT: Keep operational sums as pd.NA where union_reporting_dates == 0 (e.g., August 2025!)
    for col in ("total_bio", "total_demo", "total_enroll", "total_operations"):
        monthly_cov[col] = pd.Series(monthly_cov[col], dtype="Int64").where(
            monthly_cov["union_reporting_dates"] > 0, other=pd.NA
        )

    monthly_cov["reporting_coverage_pct"] = (
        monthly_cov["union_reporting_dates"] / monthly_cov["calendar_days"]
    ) * 100.0
    monthly_cov["cadence_regime"] = np.where(
        monthly_cov["union_reporting_dates"] == 0,
        "no_reporting",
        np.where(monthly_cov["year_month"] <= "2025-07", "sparse_monthly_snapshot", "dense_near_daily"),
    )

    # 2. Sparse (Mar-Jul) vs Dense (Sep-Dec) summary on observed dates only
    nat["cadence_regime"] = np.where(nat["date"] < pd.Timestamp("2025-09-01"), "sparse_mar_jul", "dense_sep_dec")
    regime_rows: list[dict[str, Any]] = []
    for regime, sub in nat.groupby("cadence_regime", sort=True):
        regime_rows.append(
            {
                "cadence_regime": regime,
                "observed_dates": int(len(sub)),
                "biometric_dates": int(sub["biometric_observed"].sum()),
                "demographic_dates": int(sub["demographic_observed"].sum()),
                "enrolment_dates": int(sub["enrolment_observed"].sum()),
                "total_bio": int(sub["total_bio"].dropna().sum()),
                "total_demo": int(sub["total_demo"].dropna().sum()),
                "total_enroll": int(sub["total_enroll"].dropna().sum()),
                "total_operations": int(sub["total_operations"].dropna().sum()),
                "median_daily_operations": float(pd.to_numeric(sub["total_operations"], errors="coerce").median()),
                "mean_daily_operations": float(pd.to_numeric(sub["total_operations"], errors="coerce").mean()),
            }
        )
    regime_df = pd.DataFrame(regime_rows)

    # 3. Weekday analysis restricted strictly to Sep-Dec dense reporting period
    dense_nat = nat[nat["date"] >= pd.Timestamp("2025-09-01")].copy()
    for col in ("total_bio", "total_demo", "total_enroll", "total_operations"):
        dense_nat[f"_{col}_f"] = pd.to_numeric(dense_nat[col], errors="coerce").astype(np.float64)

    weekday_df = dense_nat.groupby(["day_of_week", "day_name", "is_weekend"], sort=True, as_index=False).agg(
        observed_dates=("date", "nunique"),
        biometric_dates=("biometric_observed", "sum"),
        demographic_dates=("demographic_observed", "sum"),
        enrolment_dates=("enrolment_observed", "sum"),
        mean_daily_operations=("_total_operations_f", "mean"),
        median_daily_operations=("_total_operations_f", "median"),
        mean_daily_bio=("_total_bio_f", "mean"),
        median_daily_bio=("_total_bio_f", "median"),
        mean_daily_demo=("_total_demo_f", "mean"),
        median_daily_demo=("_total_demo_f", "median"),
        mean_daily_enroll=("_total_enroll_f", "mean"),
        median_daily_enroll=("_total_enroll_f", "median"),
    )

    # 4. Reporting gaps per category on calendar
    gap_summary: dict[str, Any] = {}
    all_cal_dates = pd.date_range(nat["date"].min(), nat["date"].max(), freq="D")
    for obs_col, label in (
        ("biometric_observed", "biometric"),
        ("demographic_observed", "demographic"),
        ("enrolment_observed", "enrolment"),
    ):
        obs_dates = set(nat.loc[nat[obs_col], "date"])
        missing_dates = [d for d in all_cal_dates if d not in obs_dates]
        # Compute consecutive missing runs
        runs: list[int] = []
        cur = 0
        for d in all_cal_dates:
            if d not in obs_dates:
                cur += 1
            elif cur > 0:
                runs.append(cur)
                cur = 0
        if cur > 0:
            runs.append(cur)
        gap_summary[label] = {
            "observed_dates": len(obs_dates),
            "missing_calendar_dates": len(missing_dates),
            "gap_count": len(runs),
            "max_consecutive_missing_days": max(runs) if runs else 0,
            "august_2025_observed_dates": sum(1 for d in obs_dates if d.year == 2025 and d.month == 8),
        }

    return {
        "monthly_coverage_df": monthly_cov.sort_values("year_month").reset_index(drop=True),
        "regime_comparison_df": regime_df,
        "weekday_dense_df": weekday_df,
        "gap_summary": gap_summary,
    }
