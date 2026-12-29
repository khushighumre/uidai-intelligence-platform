"""Phase 5.1 Forecasting Feasibility, Target Design, Leakage Audit, and Validation Strategy.

Strict assessment module only: performs NO model training or predictive fitting.
Reads validated Phase 3 feature-store Parquets selectively and writes Phase 5.1 CSVs
and Markdown research reports under data/processed/forecasting/ and reports/phase5/.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.analysis.analysis_utils import verify_phase3_inputs

logger = logging.getLogger("uidai.phase5.feasibility")

CANDIDATE_TARGETS: tuple[tuple[str, str], ...] = (
    ("total_bio", "biometric"),
    ("bio_age_5_17", "biometric"),
    ("bio_age_17_", "biometric"),
    ("total_demo", "demographic"),
    ("demo_age_5_17", "demographic"),
    ("demo_age_17_", "demographic"),
    ("total_enroll", "enrolment"),
    ("age_0_5", "enrolment"),
    ("age_5_17", "enrolment"),
    ("age_18_greater", "enrolment"),
    ("total_operations", "composite_derived"),
)

REGIMES: tuple[tuple[str, str, str], ...] = (
    ("full_mar_dec", "2025-03-01", "2025-12-31"),
    ("sparse_mar_jul", "2025-03-01", "2025-07-31"),
    ("gap_aug", "2025-08-01", "2025-08-31"),
    ("dense_sep_dec", "2025-09-01", "2025-12-31"),
)

SOURCE_FLAG_BY_CATEGORY: dict[str, str | None] = {
    "biometric": "biometric_observed",
    "demographic": "demographic_observed",
    "enrolment": "enrolment_observed",
    "composite_derived": None,
}


def compute_binary_run_stats(observed_mask: np.ndarray) -> dict[str, Any]:
    """Compute observed counts and longest observed/missing contiguous runs on an ordered daily mask."""
    arr = np.asarray(observed_mask, dtype=bool)
    n_cal = int(arr.size)
    n_obs = int(arr.sum())
    n_miss = n_cal - n_obs

    def _longest(target_val: bool) -> int:
        best = 0
        cur = 0
        for flag in arr:
            if bool(flag) == target_val:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best

    obs_idx = np.where(arr)[0]
    if obs_idx.size >= 2:
        diffs = np.diff(obs_idx) - 1
        pos_gaps = diffs[diffs > 0]
        gap_count = int(pos_gaps.size)
        gap_med = float(np.median(diffs))
        gap_p75 = float(np.percentile(diffs, 75))
        gap_max = int(np.max(diffs))
    else:
        gap_count = 0
        gap_med = np.nan
        gap_p75 = np.nan
        gap_max = 0

    return {
        "calendar_days": n_cal,
        "observed_days": n_obs,
        "missing_days": n_miss,
        "observed_pct": (n_obs / n_cal * 100.0) if n_cal > 0 else np.nan,
        "longest_missing_run": _longest(False),
        "longest_observed_run": _longest(True),
        "gap_count_gt_0": gap_count,
        "gap_median_days": gap_med,
        "gap_p75_days": gap_p75,
        "gap_max_days": gap_max,
    }


def classify_district_feasibility(
    sep_dec_union_days: int,
    sep_dec_bio_days: int,
    sep_dec_demo_days: int,
) -> tuple[str, str]:
    """Classify district forecasting readiness under explicit Sep-Dec numerical thresholds."""
    if sep_dec_union_days >= 80 and sep_dec_bio_days >= 60 and sep_dec_demo_days >= 60:
        return (
            "sufficiently_observed",
            "Sep-Dec union_days >= 80 (>=65.6% of 122 days) AND bio_days >= 60 AND demo_days >= 60",
        )
    if sep_dec_union_days >= 60:
        return (
            "limited_observations",
            "Sep-Dec union_days in [60, 79] or one primary update source < 60 observed days; suitable for pooled/global models only",
        )
    if sep_dec_union_days >= 20:
        return (
            "highly_intermittent",
            "Sep-Dec union_days in [20, 59]; severe gaps break rolling history",
        )
    return (
        "insufficient_observations",
        "Sep-Dec union_days < 20; insufficient history for rolling lag features and chronological holdout",
    )


def _horizon_pair_count(series_on_calendar: pd.Series, horizon: int) -> int:
    """Count pairs (t, t + horizon) where BOTH origin t and target t+h are non-missing."""
    s = pd.to_numeric(series_on_calendar, errors="coerce")
    return int((s.notna() & s.shift(-horizon).notna()).sum())


def analyze_temporal_coverage(
    national_df: pd.DataFrame,
    state_df: pd.DataFrame,
    district_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize temporal coverage across regimes and national/state/district grains."""
    rows: list[dict[str, Any]] = []

    nat = national_df.copy()
    nat["date"] = pd.to_datetime(nat["date"])
    st = state_df.copy()
    st["date"] = pd.to_datetime(st["date"])
    dist = district_df.copy()
    dist["date"] = pd.to_datetime(dist["date"])

    # 1. National-level coverage across regimes & source categories
    for regime_name, s_date, e_date in REGIMES:
        cal_dates = pd.date_range(s_date, e_date, freq="D")
        cal = pd.DataFrame({"date": cal_dates}).merge(nat, on="date", how="left")
        cal["is_weekend"] = cal["date"].dt.dayofweek >= 5
        for src_label, obs_col in (
            ("all_union", "total_operations"),
            ("biometric", "total_bio"),
            ("demographic", "total_demo"),
            ("enrolment", "total_enroll"),
        ):
            mask = cal[obs_col].notna().to_numpy(dtype=bool)
            stats_d = compute_binary_run_stats(mask)
            wd = int((mask & (~cal["is_weekend"].to_numpy(dtype=bool))).sum())
            we = int((mask & cal["is_weekend"].to_numpy(dtype=bool)).sum())
            rows.append(
                {
                    "grain": "national",
                    "entity_scope": "India (1 national aggregate)",
                    "period_regime": regime_name,
                    "source_category": src_label,
                    "calendar_start": s_date,
                    "calendar_end": e_date,
                    **stats_d,
                    "weekday_obs_days": wd,
                    "weekend_obs_days": we,
                }
            )

    # 2. State-level (aggregated summary across all 36 states) & District-level across regimes
    all_states = sorted(st["state"].unique().tolist())
    all_districts = dist[["state", "district"]].drop_duplicates().sort_values(["state", "district"])

    for regime_name, s_date, e_date in REGIMES:
        cal_dates = pd.date_range(s_date, e_date, freq="D")
        n_cal = len(cal_dates)
        st_sub = st[(st["date"] >= s_date) & (st["date"] <= e_date)]
        dist_sub = dist[(dist["date"] >= s_date) & (dist["date"] <= e_date)]

        # Per-state metrics vectorized over state x calendar scaffold
        st_scaffold = pd.MultiIndex.from_product([all_states, cal_dates], names=["state", "date"]).to_frame(index=False)
        st_cal = st_scaffold.merge(
            st_sub[["date", "state", "total_operations", "biometric_observed", "demographic_observed", "enrolment_observed"]],
            on=["state", "date"],
            how="left",
        ).sort_values(["state", "date"])
        st_cal["is_weekend"] = st_cal["date"].dt.dayofweek >= 5
        st_cal["_obs"] = st_cal["total_operations"].notna()

        st_runs = []
        for _, grp in st_cal.groupby("state", sort=False):
            r = compute_binary_run_stats(grp["_obs"].to_numpy(dtype=bool))
            r["wd"] = int((grp["_obs"] & ~grp["is_weekend"]).sum())
            r["we"] = int((grp["_obs"] & grp["is_weekend"]).sum())
            st_runs.append(r)
        st_run_df = pd.DataFrame(st_runs)
        for agg_label, fn in (("median", "median"), ("min", "min"), ("max", "max")):
            def _st_eval(col: str) -> float:
                s = st_run_df[col].dropna()
                if s.empty:
                    return float(np.nan)
                return float(getattr(s, fn)())

            rows.append(
                {
                    "grain": "state",
                    "entity_scope": f"36 states/UTs ({agg_label})",
                    "period_regime": regime_name,
                    "source_category": "all_union",
                    "calendar_start": s_date,
                    "calendar_end": e_date,
                    "calendar_days": n_cal,
                    "observed_days": _st_eval("observed_days"),
                    "missing_days": _st_eval("missing_days"),
                    "observed_pct": _st_eval("observed_pct"),
                    "longest_missing_run": _st_eval("longest_missing_run"),
                    "longest_observed_run": _st_eval("longest_observed_run"),
                    "gap_count_gt_0": _st_eval("gap_count_gt_0"),
                    "gap_median_days": _st_eval("gap_median_days"),
                    "gap_p75_days": _st_eval("gap_p75_days"),
                    "gap_max_days": _st_eval("gap_max_days"),
                    "weekday_obs_days": _st_eval("wd"),
                    "weekend_obs_days": _st_eval("we"),
                }
            )

        # District-level coverage summary across 807 canonical districts
        d_scaffold = (
            all_districts.assign(_k=1)
            .merge(pd.DataFrame({"date": cal_dates, "_k": 1}), on="_k", how="inner")
            .drop(columns=["_k"])
        )
        d_cal = d_scaffold.merge(
            dist_sub[["date", "state", "district", "total_operations"]],
            on=["state", "district", "date"],
            how="left",
        ).sort_values(["state", "district", "date"])
        d_cal["is_weekend"] = d_cal["date"].dt.dayofweek >= 5
        d_cal["_obs"] = d_cal["total_operations"].notna()

        d_runs = []
        for _, grp in d_cal.groupby(["state", "district"], sort=False):
            r = compute_binary_run_stats(grp["_obs"].to_numpy(dtype=bool))
            r["wd"] = int((grp["_obs"] & ~grp["is_weekend"]).sum())
            r["we"] = int((grp["_obs"] & grp["is_weekend"]).sum())
            d_runs.append(r)
        d_run_df = pd.DataFrame(d_runs)
        for agg_label, fn in (("median", "median"), ("p10", lambda s: s.quantile(0.10)), ("p90", lambda s: s.quantile(0.90))):
            def _eval(col: str) -> float:
                s = d_run_df[col].dropna()
                if s.empty:
                    return float(np.nan)
                return float(s.median() if agg_label == "median" else fn(s))

            rows.append(
                {
                    "grain": "district",
                    "entity_scope": f"807 districts ({agg_label})",
                    "period_regime": regime_name,
                    "source_category": "all_union",
                    "calendar_start": s_date,
                    "calendar_end": e_date,
                    "calendar_days": n_cal,
                    "observed_days": _eval("observed_days"),
                    "missing_days": _eval("missing_days"),
                    "observed_pct": _eval("observed_pct"),
                    "longest_missing_run": _eval("longest_missing_run"),
                    "longest_observed_run": _eval("longest_observed_run"),
                    "gap_count_gt_0": _eval("gap_count_gt_0"),
                    "gap_median_days": _eval("gap_median_days"),
                    "gap_p75_days": _eval("gap_p75_days"),
                    "gap_max_days": _eval("gap_max_days"),
                    "weekday_obs_days": _eval("wd"),
                    "weekend_obs_days": _eval("we"),
                }
            )

    return pd.DataFrame(rows)


def analyze_candidate_targets(
    national_df: pd.DataFrame,
    state_df: pd.DataFrame,
    district_df: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate all 11 candidate targets across National, State, and District grains in Sep-Dec 2025."""
    rows: list[dict[str, Any]] = []
    cal_dates = pd.date_range("2025-09-01", "2025-12-31", freq="D")

    nat_sd = national_df[national_df["date"] >= pd.Timestamp("2025-09-01")].copy()
    st_sd = state_df[state_df["date"] >= pd.Timestamp("2025-09-01")].copy()
    dist_sd = district_df[district_df["date"] >= pd.Timestamp("2025-09-01")].copy()

    # Build calendar scaffolds for horizon pair counting
    nat_cal = pd.DataFrame({"date": cal_dates}).merge(nat_sd, on="date", how="left").sort_values("date")

    all_states = sorted(state_df["state"].unique().tolist())
    st_cal = (
        pd.MultiIndex.from_product([all_states, cal_dates], names=["state", "date"])
        .to_frame(index=False)
        .merge(st_sd, on=["state", "date"], how="left")
        .sort_values(["state", "date"])
    )

    all_districts = district_df[["state", "district"]].drop_duplicates().sort_values(["state", "district"])
    d_cal = (
        all_districts.assign(_k=1)
        .merge(pd.DataFrame({"date": cal_dates, "_k": 1}), on="_k", how="inner")
        .drop(columns=["_k"])
        .merge(dist_sd, on=["state", "district", "date"], how="left")
        .sort_values(["state", "district", "date"])
    )

    grain_specs = (
        ("national", 1, nat_sd, nat_cal, ()),
        ("state", len(all_states), st_sd, st_cal, ("state",)),
        ("district", len(all_districts), dist_sd, d_cal, ("state", "district")),
    )

    for target_col, category in CANDIDATE_TARGETS:
        for grain_name, n_ent, obs_df, cal_df, grp_cols in grain_specs:
            vals = pd.to_numeric(obs_df[target_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            n_valid = int(vals.size)
            total_slots = int(n_ent * len(cal_dates))
            missing_slots = total_slots - n_valid
            missing_pct = (missing_slots / total_slots * 100.0) if total_slots > 0 else np.nan

            if n_valid > 0:
                zero_count = int(np.sum(vals == 0.0))
                zero_pct = zero_count / n_valid * 100.0
                mean_v = float(np.mean(vals))
                med_v = float(np.median(vals))
                std_v = float(np.std(vals, ddof=1)) if n_valid > 1 else np.nan
                cv = (std_v / mean_v) if (mean_v > 0 and not np.isnan(std_v)) else np.nan
                skew_v = float(pd.Series(vals).skew()) if n_valid >= 3 else np.nan
                p99 = float(np.percentile(vals, 99))
                tot_sum = float(np.sum(vals))
                top_1_share = (float(np.sum(vals[vals >= p99])) / tot_sum * 100.0) if tot_sum > 0 else np.nan
            else:
                zero_count = 0
                zero_pct = mean_v = med_v = std_v = cv = skew_v = p99 = top_1_share = np.nan

            # Valid (t, t+h) transition counts without mixing across entities
            cal_s = pd.to_numeric(cal_df[target_col], errors="coerce")
            pair_counts: dict[int, int] = {}
            for h in (1, 7, 14, 30):
                if grp_cols:
                    shifted = cal_s.groupby([cal_df[c] for c in grp_cols], sort=False).shift(-h)
                    pair_counts[h] = int((cal_s.notna() & shifted.notna()).sum())
                else:
                    pair_counts[h] = int((cal_s.notna() & cal_s.shift(-h).notna()).sum())

            # Honest tier assignment
            if target_col == "total_operations":
                tier = "not_recommended_primary_coverage_confounded"
                rationale = (
                    "Composite total omits missing sources via coalesce(0); late-Sep bio/demo outage and Dec 1-20 "
                    "enrolment outage create mechanical step-drops unrelated to true workload."
                )
            elif zero_pct is not None and not np.isnan(zero_pct) and zero_pct > 25.0 and grain_name == "district":
                tier = "not_recommended_zero_inflated"
                rationale = f"Severe zero-inflation ({zero_pct:.2f}% zeros at district level, median={med_v:.1f}); unsuitable for continuous regression."
            elif target_col in ("total_demo", "total_bio"):
                tier = "tier1_primary"
                rationale = f"Near-zero zeros ({zero_pct:.2f}%), strong Dec coverage (26-28/31 days), and high signal-to-noise."
            elif target_col in ("bio_age_5_17", "bio_age_17_", "demo_age_17_"):
                tier = "tier2_secondary_age_split"
                rationale = f"Low zero fraction ({zero_pct:.2f}%) and strong Dec coverage; useful after total_bio/total_demo baselines."
            elif target_col == "total_enroll":
                tier = "tier2_conditional_dec_gap"
                rationale = "Zero fraction 0.00%, but Dec missing 20/31 days (max_obs_districts=79/122); unsuitable for standard Dec holdout without masking."
            elif zero_pct is not None and not np.isnan(zero_pct) and zero_pct > 2.0 and grain_name == "district":
                tier = "tier3_sparse_subgroup"
                rationale = f"Elevated zero frequency ({zero_pct:.2f}%) plus Dec gap ({target_col}); aggregate or model parent total first."
            else:
                tier = "tier2_conditional_subgroup"
                rationale = f"Low-to-moderate sparsity ({zero_pct:.2f}% zeros at {grain_name} grain), constrained by Dec gaps where enrolment."

            rows.append(
                {
                    "target_name": target_col,
                    "category": category,
                    "grain": grain_name,
                    "analysis_period": "2025-09-01 to 2025-12-31 (122 cal days)",
                    "n_entities": int(n_ent),
                    "n_valid_observations": n_valid,
                    "missing_calendar_slots": int(missing_slots),
                    "missing_pct": missing_pct,
                    "zero_count": zero_count,
                    "zero_pct": zero_pct,
                    "mean": mean_v,
                    "median": med_v,
                    "std": std_v,
                    "cv": cv,
                    "skewness": skew_v,
                    "p99": p99,
                    "top_1pct_share_pct": top_1_share,
                    "valid_pairs_h1": pair_counts[1],
                    "valid_pairs_h7": pair_counts[7],
                    "valid_pairs_h14": pair_counts[14],
                    "valid_pairs_h30": pair_counts[30],
                    "feasibility_tier": tier,
                    "recommendation_rationale": rationale,
                }
            )

    return pd.DataFrame(rows)


def analyze_geographic_feasibility(
    national_df: pd.DataFrame,
    state_df: pd.DataFrame,
    district_df: pd.DataFrame,
    district_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assess Sep-Dec forecasting readiness for National (1), State (36), and District (807) units."""
    rows: list[dict[str, Any]] = []
    cal_dates = pd.date_range("2025-09-01", "2025-12-31", freq="D")
    n_cal = len(cal_dates)

    def _unit_metrics(sub_cal: pd.DataFrame) -> dict[str, Any]:
        u_mask = sub_cal["total_operations"].notna().to_numpy(dtype=bool)
        run_d = compute_binary_run_stats(u_mask)
        is_wknd = sub_cal["is_weekend"].to_numpy(dtype=bool)
        bio_s = pd.to_numeric(sub_cal["total_bio"], errors="coerce")
        demo_s = pd.to_numeric(sub_cal["total_demo"], errors="coerce")
        return {
            "sep_dec_calendar_days": n_cal,
            "sep_dec_union_days": run_d["observed_days"],
            "sep_dec_union_pct": run_d["observed_pct"],
            "sep_dec_bio_days": int(bio_s.notna().sum()),
            "sep_dec_demo_days": int(demo_s.notna().sum()),
            "sep_dec_enroll_days": int(pd.to_numeric(sub_cal["total_enroll"], errors="coerce").notna().sum()),
            "sep_dec_all_sources_days": int(sub_cal["all_sources_observed"].eq(True).sum()),
            "longest_missing_run_union": run_d["longest_missing_run"],
            "longest_observed_run_union": run_d["longest_observed_run"],
            "weekday_obs_days": int((u_mask & ~is_wknd).sum()),
            "weekend_obs_days": int((u_mask & is_wknd).sum()),
            "valid_bio_pairs_h1": _horizon_pair_count(bio_s, 1),
            "valid_bio_pairs_h7": _horizon_pair_count(bio_s, 7),
            "valid_demo_pairs_h1": _horizon_pair_count(demo_s, 1),
            "valid_demo_pairs_h7": _horizon_pair_count(demo_s, 7),
        }

    # National row
    nat_sd = national_df[national_df["date"] >= pd.Timestamp("2025-09-01")].copy()
    nat_cal = pd.DataFrame({"date": cal_dates}).merge(nat_sd, on="date", how="left")
    nat_cal["is_weekend"] = nat_cal["date"].dt.dayofweek >= 5
    um = _unit_metrics(nat_cal)
    rows.append(
        {
            "grain": "national",
            "state": "ALL_INDIA",
            "district": "ALL_INDIA",
            **um,
            "full_period_reporting_days": int(len(national_df)),
            "feasibility_tier": "feasible_short_series_baselines_only",
            "feasibility_reason": f"{um['sep_dec_union_days']}/122 union days ({um['sep_dec_bio_days']} bio, {um['sep_dec_demo_days']} demo); sufficient for baselines & light time-series models, too short for deep nonlinear models",
        }
    )

    # State rows (36)
    st_sd = state_df[state_df["date"] >= pd.Timestamp("2025-09-01")].copy()
    for st_name in sorted(state_df["state"].unique().tolist()):
        st_sub = st_sd[st_sd["state"] == st_name]
        st_cal = pd.DataFrame({"date": cal_dates}).merge(st_sub, on="date", how="left")
        st_cal["is_weekend"] = st_cal["date"].dt.dayofweek >= 5
        um = _unit_metrics(st_cal)
        full_days = int(state_df.loc[state_df["state"] == st_name, "date"].nunique())
        tier = "feasible_pooled_or_hierarchical" if um["sep_dec_bio_days"] >= 60 and um["sep_dec_demo_days"] >= 60 else "limited_observations"
        rows.append(
            {
                "grain": "state",
                "state": st_name,
                "district": "ALL_DISTRICTS",
                **um,
                "full_period_reporting_days": full_days,
                "feasibility_tier": tier,
                "feasibility_reason": f"{um['sep_dec_union_days']}/122 union days ({um['sep_dec_bio_days']} bio, {um['sep_dec_demo_days']} demo); pool across states or pair with baseline models",
            }
        )

    # District rows (807)
    dist_sd = district_df[district_df["date"] >= pd.Timestamp("2025-09-01")].copy()
    full_days_map = dict(
        zip(
            zip(district_summary_df["state"], district_summary_df["district"]),
            district_summary_df["active_reporting_days"],
        )
    )
    all_dists = district_summary_df[["state", "district"]].drop_duplicates().sort_values(["state", "district"])
    d_scaffold = (
        all_dists.assign(_k=1)
        .merge(pd.DataFrame({"date": cal_dates, "_k": 1}), on="_k", how="inner")
        .drop(columns=["_k"])
        .merge(
            dist_sd[
                [
                    "date",
                    "state",
                    "district",
                    "total_operations",
                    "total_bio",
                    "total_demo",
                    "total_enroll",
                    "all_sources_observed",
                ]
            ],
            on=["state", "district", "date"],
            how="left",
        )
        .sort_values(["state", "district", "date"])
    )
    d_scaffold["is_weekend"] = d_scaffold["date"].dt.dayofweek >= 5

    for (st_name, dist_name), grp in d_scaffold.groupby(["state", "district"], sort=False):
        um = _unit_metrics(grp)
        tier, reason = classify_district_feasibility(
            um["sep_dec_union_days"],
            um["sep_dec_bio_days"],
            um["sep_dec_demo_days"],
        )
        rows.append(
            {
                "grain": "district",
                "state": st_name,
                "district": dist_name,
                **um,
                "full_period_reporting_days": int(full_days_map.get((st_name, dist_name), 0)),
                "feasibility_tier": tier,
                "feasibility_reason": reason,
            }
        )

    return pd.DataFrame(rows)


def audit_feature_availability(feature_store_dir: Path) -> pd.DataFrame:
    """Inspect all columns across Phase 3 feature-store Parquets and classify forecast-time leakage risk."""
    table_cols: dict[str, list[str]] = {}
    all_cols: list[str] = []
    seen: set[str] = set()
    for fname in (
        "district_calendar_features.parquet",
        "district_daily_features.parquet",
        "state_daily_features.parquet",
        "national_daily_features.parquet",
        "district_summary_features.parquet",
    ):
        cols = pq.ParquetFile(feature_store_dir / fname).schema_arrow.names
        table_cols[fname] = cols
        for c in cols:
            if c not in seen:
                seen.add(c)
                all_cols.append(c)

    id_cols = {"date", "state", "district"}
    cal_cols = {"day_of_week", "day_name", "is_weekend", "month", "quarter", "day_of_month", "is_month_start", "is_month_end"}
    full_period_cols = {
        "district_reporting_days",
        "district_active_days",
        "first_observed_date",
        "last_observed_date",
        "active_reporting_days",
        "biometric_observed_days",
        "demographic_observed_days",
        "enrolment_observed_days",
        "all_sources_observed_days",
        "total_enroll_sum",
        "total_bio_sum",
        "total_demo_sum",
        "total_operations_sum",
        "enroll_daily_mean",
        "enroll_daily_median",
        "enroll_daily_std",
        "enroll_max_daily",
        "enroll_min_daily",
        "bio_daily_mean",
        "bio_daily_median",
        "bio_daily_std",
        "bio_max_daily",
        "bio_min_daily",
        "demo_daily_mean",
        "demo_daily_median",
        "demo_daily_std",
        "demo_max_daily",
        "demo_min_daily",
        "mean_daily_active_pincodes",
        "total_calendar_days",
        "missing_calendar_days",
        "reporting_coverage_pct",
    }

    rows: list[dict[str, Any]] = []
    for col in all_cols:
        sources = [fn.replace("_features.parquet", "") for fn, cols in table_cols.items() if col in cols]
        if col in id_cols:
            fgrp = "identifier"
            avail_h1 = True
            avail_h7 = True
            risk = "none_identifier"
            reshift = False
            policy = "Join / panel grouping key only; encode categories inside train fold."
            notes = "Target key (date, state, district) known at prediction time."
        elif col in cal_cols:
            fgrp = "calendar_deterministic"
            avail_h1 = True
            avail_h7 = True
            risk = "none_known_future_calendar"
            reshift = False
            policy = "Safe for all horizons h >= 1 computed on target date t+h."
            notes = "Deterministic calendar function of target date."
        elif col.endswith("_lag_1") or "_rolling_" in col:
            fgrp = "temporal_short_history"
            avail_h1 = True
            avail_h7 = False
            risk = "horizon_dependent_leakage_if_h_gt_1"
            reshift = True
            policy = "Safe at h=1 only (row-aligned to t+1 means t). For h>1, recompute relative to origin t."
            notes = "Phase 3 shifts by 1 day from row date; row t+7 uses y(t+6) which leaks future data at horizon h=7!"
        elif col.endswith("_lag_7"):
            fgrp = "temporal_weekly_lag"
            avail_h1 = True
            avail_h7 = True
            risk = "safe_through_h7_leaks_if_h_gt_7"
            reshift = True
            policy = "Safe directly for h <= 7; for h > 7 recompute lag >= h relative to origin t."
            notes = "lag_7(t+7) = y(t), available at forecast origin t."
        elif col.endswith("_lag_14"):
            fgrp = "temporal_biweekly_lag"
            avail_h1 = True
            avail_h7 = True
            risk = "safe_through_h14_leaks_if_h_gt_14"
            reshift = False
            policy = "Safe for horizons h <= 14; for h=14 equals y(t)."
            notes = "lag_14(t+14) = y(t)."
        elif col in full_period_cols or (
            col in {"active_pincodes", "observed_pincodes", "pincode_multi_state_count"} and "district_summary" in sources and len(sources) == 1
        ):
            fgrp = "full_period_summary_static"
            avail_h1 = False
            avail_h7 = False
            risk = "critical_full_period_future_leakage"
            reshift = True
            policy = "EXCLUDE raw column; recompute strictly within training fold window <= t."
            notes = "Aggregated across entire Mar-Dec 2025 horizon; encodes future reporting coverage and test-period scale."
        else:
            fgrp = "contemporaneous_target_or_covariate"
            avail_h1 = False
            avail_h7 = False
            risk = "critical_target_day_leakage"
            reshift = True
            policy = "Target variable or contemporaneous covariate on t+h. NEVER pass unshifted as feature; lag by >= h from origin t."
            notes = "Observed only when target date t+h closes (volumes, observed flags, pincode counts, age shares, ratios)."

        rows.append(
            {
                "feature_name": col,
                "source_tables": ";".join(sources),
                "feature_group": fgrp,
                "available_at_origin_h1": avail_h1,
                "available_at_origin_h7": avail_h7,
                "leakage_risk_level": risk,
                "requires_origin_reshift": reshift,
                "safe_transformation_policy": policy,
                "audit_notes": notes,
            }
        )
    return pd.DataFrame(rows)


def _write_phase5_reports(
    reports_dir: Path,
    cov_df: pd.DataFrame,
    target_df: pd.DataFrame,
    geo_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    runtime_seconds: float,
    peak_memory_mb: float,
    ts: str,
) -> None:
    """Write the three Phase 5.1 Markdown deliverables."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    dist_geo = geo_df[geo_df["grain"] == "district"]
    tier_counts = dist_geo["feasibility_tier"].value_counts().to_dict()

    # 1. Main Feasibility Report
    main_lines = [
        "# Phase 5.1 Forecasting Feasibility Report",
        "",
        f"- **Generated (UTC):** `{ts}`",
        f"- **Scope:** Feasibility assessment, target design, leakage audit, and chronological validation plan ONLY (no models trained).",
        f"- **Runtime:** `{runtime_seconds:.2f}s` | **Peak Traced Memory:** `{peak_memory_mb:.2f} MB`",
        "",
        "## 1. Executive Temporal Coverage Findings",
        "",
        "| Regime | National Union Days (`obs / cal`, %) | Longest Missing Run | Biometric Days | Demographic Days | Enrolment Days | Assessment |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for reg, lbl in (
        ("full_mar_dec", "Full Mar–Dec 2025"),
        ("sparse_mar_jul", "Sparse Mar–Jul 2025"),
        ("gap_aug", "August 2025 Gap"),
        ("dense_sep_dec", "Dense Sep–Dec 2025"),
    ):
        u = cov_df[(cov_df["grain"] == "national") & (cov_df["period_regime"] == reg) & (cov_df["source_category"] == "all_union")].iloc[0]
        b = cov_df[(cov_df["grain"] == "national") & (cov_df["period_regime"] == reg) & (cov_df["source_category"] == "biometric")].iloc[0]
        d = cov_df[(cov_df["grain"] == "national") & (cov_df["period_regime"] == reg) & (cov_df["source_category"] == "demographic")].iloc[0]
        e = cov_df[(cov_df["grain"] == "national") & (cov_df["period_regime"] == reg) & (cov_df["source_category"] == "enrolment")].iloc[0]
        note = {
            "full_mar_dec": "Inhomogeneous combination; must not be modeled as one continuous daily series",
            "sparse_mar_jul": "Monthly snapshot batches only (14 union dates / 153 days); exclude from daily lags",
            "gap_aug": "0 reporting dates across all sources; complete 31-day outage",
            "dense_sep_dec": "Primary usable window for short-horizon forecasting despite clustered multi-day gaps",
        }[reg]
        main_lines.append(
            f"| {lbl} | {int(u['observed_days'])}/{int(u['calendar_days'])} ({u['observed_pct']:.1f}%) | "
            f"{int(u['longest_missing_run'])} days | {int(b['observed_days'])} | {int(d['observed_days'])} | {int(e['observed_days'])} | {note} |"
        )

    main_lines.extend([
        "",
        "- **Missingness vs. Zero Activity:** Across `Sep–Dec 2025`, unobserved dates (`21/122` union, `38/122` biometric, `32/122` demographic, `43/122` enrolment nationally) represent absent API/export reporting, whereas observed zeros on `total_bio` and `total_enroll` are `0.00%` (`6/69,429` for `total_demo`). Unobserved calendar days are preserved strictly as `NaN` and must never be zero-filled.",
        "",
        "## 2. Forecasting Granularity Assessment (Sep–Dec 2025 Window)",
        "",
        f"- **National (`1` aggregate series):** `101/122` union days (`84` biometric, `90` demographic, `79` enrolment). Viable **only for simple baselines and low-parameter statistical models**; `< 90` observations cannot support deep or high-dimensional nonlinear trees without severe overfitting risk.",
        f"- **State (`36` canonical states/UTs):** `93–101` union days per state (`median = 101`), `77–84` biometric days (`median = 83`), `85–90` demographic days (`median = 90`), `61–79` enrolment days (`median = 79`). All `36` states have `>= 60` bio and demo days (`tier = feasible_pooled_or_hierarchical`), making **pooled global/panel forecasting across the 36 states** substantially better powered than 36 isolated single-state regressions.",
        f"- **District (`807` canonical state-district pairs):** Classified via explicit Sep–Dec criteria:",
        f"  - **`sufficiently_observed`** (`union >= 80`, `bio >= 60`, `demo >= 60`): **`{tier_counts.get('sufficiently_observed', 0)}` districts** (`{tier_counts.get('sufficiently_observed', 0)/len(dist_geo)*100:.1f}%`). Eligible for Phase 5.2 pooled district forecasting of `total_bio` and `total_demo`.",
        f"  - **`limited_observations`** (`union 60–79` or one primary update source `< 60`): **`{tier_counts.get('limited_observations', 0)}` districts**. Include only in secondary sensitivity/global pooling checks.",
        f"  - **`highly_intermittent`** (`union 20–59`): **`{tier_counts.get('highly_intermittent', 0)}` districts**. High gap fraction breaks rolling features; exclude from primary evaluation.",
        f"  - **`insufficient_observations`** (`union < 20`): **`{tier_counts.get('insufficient_observations', 0)}` districts**. Excluded from time-series forecasting.",
        "",
        "## 3. Forecast Horizon Feasibility (Sep–Dec 2025)",
        "",
        "| Horizon | National `(t, t+h)` Pairs (`bio / demo / enroll`) | History & Missingness Impact | Weekly Pattern Evaluable? | Verdict |",
        "|---|---:|---|---|---|",
    ])
    t_nat = target_df[target_df["grain"] == "national"].set_index("target_name")
    for h_lbl, h_col, impact, wk_eval, verd in (
        ("1 day ahead (`h = 1`)", "valid_pairs_h1", "Direct 1-step transition; Phase 3 row lags align safely (`lag_1(t+1)=y(t)`), though clustered outages still drop `(t, t+1)` pairs.", "Yes (`day_of_week` + `lag_7` covariates)", "**Primary Horizon**"),
        ("7 days ahead (`h = 7`)", "valid_pairs_h7", "15–21 fewer pairs than `h=1`; `lag_1..lag_6` and 7-day rolling stats on row `t+7` MUST be masked or re-shifted to origin `<= t`.", "Yes (direct same-weekday lag `y(t) -> y(t+7)`)", "**Secondary Conditional Horizon**"),
        ("14 days ahead (`h = 14`)", "valid_pairs_h14", "Drops to `42–56` national pairs (~35–40% loss vs `observed_days`); after 14-day warmup too few independent origins remain.", "Weak (only ~2–4 non-overlapping 14-day blocks)", "Exploratory Only (Not Recommended)"),
        ("30 days ahead (`h = 30`)", "valid_pairs_h30", "Only `27–42` overlapping pairs inside 122 days (`<= 1–2` non-overlapping months); zero annual seasonality reference.", "No", "**Not Defensible — Reject**"),
    ):
        main_lines.append(
            f"| {h_lbl} | `{int(t_nat.loc['total_bio', h_col])}` / `{int(t_nat.loc['total_demo', h_col])}` / `{int(t_nat.loc['total_enroll', h_col])}` | {impact} | {wk_eval} | {verd} |"
        )

    n_leak = int(feat_df["leakage_risk_level"].str.contains("critical").sum())
    n_reshift = int(feat_df["requires_origin_reshift"].sum())
    main_lines.extend([
        "",
        "## 4. Leakage Audit Summary & Feature Policy",
        "",
        f"- Audited `{len(feat_df)}` distinct columns across all five Phase 3 feature-store tables (see [feature_availability_audit.csv](file:///C:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/forecasting/feature_availability_audit.csv)).",
        f"- Identified **`{n_leak}` critical leakage columns** (contemporaneous target-day volumes/shares/ratios/flags and full-study `Mar–Dec` static summaries like `district_reporting_days` and `district_summary_features` statistics) and **`{n_reshift}` columns requiring origin re-shifting** when predicting `h > 1`.",
        "- Key rule: `total_*_lag_1` and `total_*_rolling_mean_7`/`_14` on target row `t + h` are safe **only at `h = 1`**; multi-step `h = 7` models must compute all lags/rollings strictly relative to forecast origin `<= t`.",
        "",
        "## 5. Recommended Phase 5.2 Baseline Plan (No Complex Models Before Benchmarks)",
        "",
        "1. **Last-observation baseline (`Persistence / Naive`):** Last non-missing observation `y(t)` at origin `t` (with gap-mask awareness for `h=1`).",
        "2. **Historical median baseline (expanding within training window `<= t`):** Robust against outlier spikes (`skew ~ 3.1–4.4` across districts).",
        "3. **Historical mean baseline (expanding within `<= t`):** Included strictly as RMSE reference alongside MAE/median baseline.",
        "4. **Day-of-week historical median (`DOW-Median`):** Supported specifically for `total_demo` (`66` weekday / `24` weekend national days in Sep–Dec and significant `+111k` weekday effect in Phase 4.4); also test across `total_bio`.",
        "5. **Weekly seasonal naive (`Seasonal Naive, lag_7`):** Use `y(t)` when `h = 7` (or `y(t+1-7)` when `h = 1`) whenever `t-6` or `t` is observed, falling back cleanly without zero-imputation when missing.",
        "",
        "## 6. Final Decision Gate (Explicit Phase 5.1 Conclusions)",
        "",
        "| Decision Gate Question | Explicit Decision | Quantitative Justification |",
        "|---|---|---|",
        "| **1. Is national forecasting feasible?** | **Conditionally Yes (Baselines / Simple Linear Models Only)** | `84` bio and `90` demo days in Sep–Dec support baseline & light parametric comparison via rolling-origin evaluation; too short (`~50–70` post-warmup origins) for deep/complex tree architectures. |",
        "| **2. Is state-level forecasting feasible?** | **Yes (via Pooled State Panel)** | All `36` states have `77–84` bio and `85–90` demo days in Sep–Dec (`36 x ~80+` panel observations support pooled models benchmarked against state-level baselines). |",
        f"| **3. Is district-level forecasting feasible?** | **Restricted Yes ({tier_counts.get('sufficiently_observed', 0)} / {len(dist_geo)} Districts Tier 1)** | `{tier_counts.get('sufficiently_observed', 0)}` Tier 1 districts meet `union >= 80` and `bio/demo >= 60`; `{tier_counts.get('insufficient_observations', 0) + tier_counts.get('highly_intermittent', 0)}` intermittent/sparse districts lack usable continuity. Pooled global panel required. |",
        "| **4. Which target variables should proceed?** | **Primary: `total_bio`, `total_demo`. Conditional: `total_enroll` (non-Dec/rolling). Reject primary: `total_operations`, `age_18_greater`.** | `total_bio` & `total_demo` have `~0%` zeros and `26–28/31` Dec days; `total_enroll` misses `20/31` Dec days; `total_operations` is confounded by missing sources; `age_18_greater` has `73.96%` zeros at district grain. |",
        f"| **5. Which geographic units should proceed?** | **Primary: `36` States (pooled) & `{tier_counts.get('sufficiently_observed', 0)}` Tier-1 Districts + National baseline reference** | Excludes intermittent/sparse district tail from primary benchmark metrics while reporting excluded-tier share transparently. |",
        "| **6. Which forecast horizon should be primary?** | **Primary: `h = 1` day ahead; Secondary: `h = 7` days ahead** | `h=1` retains `76` bio / `84` demo national pairs (`>52k–64k` district `lag_1`); `h=7` preserves weekday cadence (`63–70` national pairs); `h=14`/`h=30` lack non-overlapping evaluation blocks. |",
        "| **7. What minimum history should be required?** | **Cohort eligibility: `>= 60` source days in Sep–Dec (`>= 80` union); Per-origin prediction history: `>= 14` observed days in `[t-29, t]` prior to origin `t`** | Prevents training/evaluating on March–July sparse snapshots and ensures rolling/DOW baselines have meaningful pre-origin history despite 1–2 week outages. |",
        "| **8. Is the available data sufficient for chronological evaluation?** | **Yes for short-horizon expanding/rolling-origin evaluation (`Oct 15–Dec 31` across `Sep–Dec`), NO for fixed long-horizon `h=30` splits or annual seasonality** | Post-`Oct 12` outage leaves dense daily coverage (`Oct 13–Dec 31`, ~`79` cal days) for `total_bio`/`total_demo` rolling origins; `total_enroll` remains severely constrained in Dec (`11` days). |",
    ])
    (reports_dir / "phase5_1_forecasting_feasibility_report.md").write_text("\n".join(main_lines) + "\n", encoding="utf-8")

    # 2. Target Design Report
    td_lines = [
        "# Phase 5.1 Forecast Target Design Report",
        "",
        f"- **Generated (UTC):** `{ts}`",
        "- **Schema Verification Note:** In `data/processed/feature_store/`, the three enrolment age-group columns are named `age_0_5`, `age_5_17`, and `age_18_greater` (mapped directly from `enrol_age_*` in Phase 5.1 design requirements).",
        "- **Missingness Principle:** Unobserved reporting days (`NaN`) are strictly separated from observed zero counts (`value == 0`). Zero-percentages below are computed **only over observed reporting records**.",
        "",
        "## 1. Candidate Target Evaluation (Sep–Dec 2025 Dense Window)",
        "",
        "| Target | Category | Grain | Observed (`missing %`) | Zeros (`%`) | Mean | Median | CV | Skewness | Pairs `h=1` / `h=7` | Tier |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in target_df.itertuples(index=False):
        td_lines.append(
            f"| `{r.target_name}` | `{r.category}` | `{r.grain}` | {r.n_valid_observations:,} ({r.missing_pct:.1f}%) | "
            f"{r.zero_count:,} ({r.zero_pct:.2f}%) | {r.mean:,.1f} | {r.median:,.1f} | {r.cv:.2f} | {r.skewness:.2f} | "
            f"{r.valid_pairs_h1:,} / {r.valid_pairs_h7:,} | `{r.feasibility_tier}` |"
        )
    td_lines.extend([
        "",
        "## 2. Target Selection Rationale",
        "",
        "- **Tier 1 Primary Targets (`total_bio`, `total_demo`):** Near-zero zero inflation (`0.00%`–`0.01%` at district grain), highest temporal continuity (`84` bio and `90` demo national days; `629` and `741` districts with `>= 80` days), and strong December test availability (`26–28/31` days).",
        "- **Tier 2 Secondary / Conditional Targets:** `bio_age_5_17`, `bio_age_17_`, and `demo_age_17_` track well alongside parent totals (`0.2%–2.6%` district zeros). `total_enroll` has `0.00%` zeros but `0` districts reach `>= 80` Sep–Dec days (`725` fall in `60–79`) and `20/31` December days are missing (`11` observed Dec days), so it must only be evaluated under missing-aware rolling origins and clearly flagged.",
        "- **Not Recommended as Primary Targets:**",
        "  - **`total_operations`:** Derived as `coalesce(bio, 0) + coalesce(demo, 0) + coalesce(enroll, 0)` when any source is observed. During `Sep 21–30` (`bio`/`demo` absent) or `Dec 1–20` (`enroll` absent), `total_operations` drops mechanically due to missing exports rather than real demand.",
        "  - **`age_18_greater` (district level):** `73.96%` observed district-days equal `0` (median `0.0`, skew `41.15`). Standard continuous regression (MAE/RMSE) is inappropriate at district scale.",
    ])
    (reports_dir / "phase5_1_target_design.md").write_text("\n".join(td_lines) + "\n", encoding="utf-8")

    # 3. Validation Strategy & Leakage Guardrails Report
    vs_lines = [
        "# Phase 5.1 Chronological Validation Strategy & Baseline Plan",
        "",
        f"- **Generated (UTC):** `{ts}`",
        "",
        "## 1. Why Random Splits and March–August Data Are Excluded",
        "",
        "1. **No random splitting:** Time-series autocorrelation (`acf1 = 0.21–0.60`) causes random splits to leak adjacent calendar days into training.",
        "2. **March–July 2025 excluded from continuous daily training:** Contains only `14` snapshot reporting dates across `153` days (`1` date/month in biometric/demographic) followed by **`0` dates in August (`31`-day blackout)**. Mixing snapshot batches with Sep–Dec daily logs breaks lag scale and stationarity.",
        "",
        "## 2. Recommended Evaluation Architecture (`Sep–Dec 2025` Dense Regime)",
        "",
        "- **Primary Evaluation Protocol (Expanding-Window Rolling-Origin Evaluation):**",
        "  - **Warmup / Initial Train Window:** `2025-09-01` through `2025-11-09` (`70` calendar days: covers Sep `1–20`, absorbs the `Sep 21–Oct 12` bio/demo outage, and includes `Oct 13–Nov 09` dense post-outage history).",
        "  - **Validation Fold (Hyperparameter & Feature Selection):** Rolling origins across `2025-11-10` through `2025-11-29` (`20` calendar days; `15` observed bio / `19` observed demo days).",
        "  - **Final Held-Out Chronological Test Fold (`Unseen Final Benchmark`):** Rolling origins across `2025-12-01` through `2025-12-31` (`31` calendar days; `26` observed bio / `28` observed demo days; `total_enroll` restricted to sensitivity reporting due to only `11` late-Dec days).",
        "  - **Minimum Pre-Origin History Gate:** At any origin `t`, score/emit a forecast only when the unit has `>= 14` observed source days in the preceding `30` calendar days (`[t-29, t]`) AND the target `y(t+h)` is observed (`notna()`).",
        "  - **Missing-Target Evaluation Rule:** Never treat missing `t+h` dates as `y=0` in loss calculation; evaluate metrics strictly over observed targets and report evaluated-coverage rate (`n_scored / n_calendar_targets`) alongside MAE, RMSE, sMAPE/WAPE, and Bias.",
        "",
        "## 3. Baseline Benchmark Suite for Phase 5.2",
        "",
        "| Baseline | Formula at Origin `t` -> Target `t+h` | Minimum Requirement | When Appropriate |",
        "|---|---|---|---|",
        "| **Last Observation (Persistence)** | Last observed value on `<= t` (exact `y(t)` when `t` observed) | `>= 1` prior observation | Primary benchmark for `h = 1` autocorrelation |",
        "| **Expanding Historical Median** | `median(y[s <= t])` within training history | `>= 7` observed days `<= t` | Robust benchmark against skewed spikes |",
        "| **Expanding Historical Mean** | `mean(y[s <= t])` within training history | `>= 7` observed days `<= t` | Reference for RMSE-optimizing models |",
        "| **Day-of-Week Historical Median** | `median(y[s <= t, dow(s) == dow(t+h)])` | `>= 3` prior matching weekdays `<= t` | Supported for `total_demo` (and tested on `total_bio`) |",
        "| **Weekly Seasonal Naive (`lag_7`)** | `y(t+h-7)` if `h <= 7` (falls back cleanly when `NaN`) | Direct observation at `t+h-7` | Primary benchmark for `h = 7` weekly cycle |",
        "",
        "## 4. Strict Leakage Guardrails for Phase 5.2 Feature Builders",
        "",
        "1. **Never pass row-aligned `*_lag_1` or `*_rolling_*_7`/`_14` to `h > 1` models:** Phase 3 lags are relative to row date `t+h`, so `lag_1(t+7) = y(t+6)` leaks future data; always re-anchor features at `<= origin t`.",
        "2. **Never pass `district_summary_features.parquet`, `district_reporting_days`, or `district_active_days`:** All encode full-period `Mar–Dec` totals/coverage.",
        "3. **Exclude contemporaneous covariates on target date `t+h`:** `active_pincodes`, ratios, age shares, and cross-source observed flags on `t+h` must be dropped or lagged `>= h` from origin `t`.",
        "4. **Fit all scalers, target encoders, and summary priors strictly inside `<= t` / training window.**",
    ]
    (reports_dir / "phase5_1_validation_strategy.md").write_text("\n".join(vs_lines) + "\n", encoding="utf-8")


def run_phase5_1_pipeline(
    feature_store_dir: Path,
    processed_dir: Path,
    output_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Execute Phase 5.1 forecasting feasibility assessment without training any predictive models."""
    t0 = time.perf_counter()
    tracemalloc.start()
    ts = datetime.now(timezone.utc).isoformat()

    logger.info("Verifying Phase 3 feature-store integrity...")
    input_audit = verify_phase3_inputs(feature_store_dir, processed_dir=processed_dir)

    logger.info("Reading Phase 3 Parquets selectively...")
    nat_df = pd.read_parquet(feature_store_dir / "national_daily_features.parquet")
    st_df = pd.read_parquet(feature_store_dir / "state_daily_features.parquet")
    dist_cols = [
        "date",
        "state",
        "district",
        "bio_age_5_17",
        "bio_age_17_",
        "total_bio",
        "demo_age_5_17",
        "demo_age_17_",
        "total_demo",
        "age_0_5",
        "age_5_17",
        "age_18_greater",
        "total_enroll",
        "total_operations",
        "biometric_observed",
        "demographic_observed",
        "enrolment_observed",
        "all_sources_observed",
    ]
    dist_df = pd.read_parquet(feature_store_dir / "district_daily_features.parquet", columns=dist_cols)
    dist_sum_df = pd.read_parquet(feature_store_dir / "district_summary_features.parquet")

    for df in (nat_df, st_df, dist_df):
        df["date"] = pd.to_datetime(df["date"])

    logger.info("Analyzing temporal coverage across regimes and grains...")
    cov_df = analyze_temporal_coverage(nat_df, st_df, dist_df)

    logger.info("Evaluating all 11 candidate targets across grains...")
    target_df = analyze_candidate_targets(nat_df, st_df, dist_df)

    logger.info("Assessing national, state, and district forecasting feasibility tiers...")
    geo_df = analyze_geographic_feasibility(nat_df, st_df, dist_df, dist_sum_df)

    logger.info("Auditing Phase 3 feature availability and horizon leakage risks...")
    feat_df = audit_feature_availability(feature_store_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    cov_df.to_csv(output_dir / "temporal_coverage_summary.csv", index=False)
    target_df.to_csv(output_dir / "target_feasibility_summary.csv", index=False)
    geo_df.to_csv(output_dir / "geographic_feasibility_summary.csv", index=False)
    feat_df.to_csv(output_dir / "feature_availability_audit.csv", index=False)

    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 * 1024)

    _write_phase5_reports(
        reports_dir=reports_dir,
        cov_df=cov_df,
        target_df=target_df,
        geo_df=geo_df,
        feat_df=feat_df,
        runtime_seconds=elapsed,
        peak_memory_mb=peak_mb,
        ts=ts,
    )
    logger.info("Phase 5.1 feasibility assessment complete in %.2fs (peak traced memory %.2f MB)", elapsed, peak_mb)
    return {
        "input_audit": input_audit,
        "temporal_coverage_df": cov_df,
        "target_feasibility_df": target_df,
        "geographic_feasibility_df": geo_df,
        "feature_availability_df": feat_df,
        "runtime_seconds": elapsed,
        "peak_memory_mb": peak_mb,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UIDAI Phase 5.1 Forecasting Feasibility Assessment")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--feature-store-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase5"))
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    fs_dir = args.feature_store_dir or (args.processed_dir / "feature_store")
    out_dir = args.output_dir or (args.processed_dir / "forecasting")
    try:
        run_phase5_1_pipeline(
            feature_store_dir=fs_dir,
            processed_dir=args.processed_dir,
            output_dir=out_dir,
            reports_dir=args.reports_dir,
        )
    except Exception:
        logger.exception("Phase 5.1 feasibility pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
