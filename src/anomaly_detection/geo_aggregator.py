"""Explainable geographic and source-conditioned alert aggregation (Phase 6.5).

Summarizes district alerts, direct state-grain alerts, multi-district concurrent state
events (using cohort membership—never fabricating unverified physical adjacency),
persistent regional shifts, and source-conditioned alert rates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.anomaly_detection.calibration import validate_pre_december_dates
from src.anomaly_detection.severity import INTERPRETATION_CAVEAT


@dataclass(frozen=True)
class GeoAggregationConfig:
    """Rules for multi-district concurrent events and regional persistence."""

    min_concurrent_districts: int = 3
    min_concurrent_district_share: float = 0.25
    min_persistent_days: int = 3
    allow_december: bool = False


def aggregate_district_alerts(
    district_severity_df: pd.DataFrame,
    *,
    allow_december: bool = False,
) -> pd.DataFrame:
    """Summarize total alerts, peak scores, and persistent streaks per district and target."""
    validate_pre_december_dates(district_severity_df, date_col="observation_date", allow_december=allow_december)
    df = district_severity_df.loc[district_severity_df["geography_level"].astype(str) == "district"].copy()
    if df.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for (gid, pstate, tgt), grp in df.groupby(["geography_id", "parent_state", "target_name"], sort=True):
        sc = grp["combined_scorability_status"] == "SCORABLE"
        tier = grp["severity_tier"]
        rows.append(
            {
                "geography_id": gid,
                "parent_state": pstate,
                "target_name": tgt,
                "total_rows": int(len(grp)),
                "scorable_rows": int(sc.sum()),
                "not_scorable_rows": int((tier == "NOT_SCORABLE").sum()),
                "watch_count": int((tier == "WATCH").sum()),
                "high_count": int((tier == "HIGH").sum()),
                "critical_count": int((tier == "CRITICAL").sum()),
                "high_or_critical_count": int(tier.isin(["HIGH", "CRITICAL"]).sum()),
                "high_critical_rate_pct": round(
                    100.0 * float(tier.isin(["HIGH", "CRITICAL"]).sum()) / max(1, int(sc.sum())), 2
                ),
                "max_combined_score": round(float(grp.loc[sc, "combined_anomaly_score"].max()), 4) if sc.any() else np.nan,
                "max_persistence_streak_days": int(grp["persistence_streak_days"].max()),
                "low_volume_district": bool(grp["low_volume_flag"].mode().iloc[0]) if len(grp) else False,
            }
        )
    return pd.DataFrame(rows).sort_values(["high_or_critical_count", "watch_count", "max_combined_score"], ascending=False).reset_index(drop=True)


def aggregate_state_alerts_and_regional_events(
    district_severity_df: pd.DataFrame,
    state_severity_df: pd.DataFrame | None = None,
    *,
    config: GeoAggregationConfig = GeoAggregationConfig(),
) -> pd.DataFrame:
    """Roll up district alerts to parent states per `(date, state, target)` and join state-grain alerts cleanly."""
    validate_pre_december_dates(district_severity_df, date_col="observation_date", allow_december=config.allow_december)
    dist_df = district_severity_df.loc[district_severity_df["geography_level"].astype(str) == "district"].copy()
    if dist_df.empty:
        return pd.DataFrame()
    dist_df["observation_date"] = pd.to_datetime(dist_df["observation_date"]).dt.normalize()

    rows: list[dict[str, object]] = []
    for (obs_dt, pstate, tgt), grp in dist_df.groupby(["observation_date", "parent_state", "target_name"], sort=True):
        sc_n = int((grp["combined_scorability_status"] == "SCORABLE").sum())
        tier = grp["severity_tier"]
        w_n = int((tier == "WATCH").sum())
        h_n = int((tier == "HIGH").sum())
        c_n = int((tier == "CRITICAL").sum())
        hc_n = h_n + c_n
        share = float(hc_n / sc_n) if sc_n > 0 else 0.0
        multi_dist = (hc_n >= int(config.min_concurrent_districts)) and (
            share >= float(config.min_concurrent_district_share)
        )
        max_streak = int(grp["persistence_streak_days"].max())
        rows.append(
            {
                "observation_date": obs_dt,
                "state": pstate,
                "target_name": tgt,
                "total_cohort_districts": int(len(grp)),
                "scorable_district_count": sc_n,
                "not_scorable_district_count": int((tier == "NOT_SCORABLE").sum()),
                "watch_district_count": w_n,
                "high_district_count": h_n,
                "critical_district_count": c_n,
                "high_or_critical_district_count": hc_n,
                "high_critical_district_share": round(share, 4),
                "multi_district_state_event": bool(multi_dist),
                "max_district_persistence_days": max_streak,
                "interpretation_caveat": INTERPRETATION_CAVEAT,
            }
        )

    out = pd.DataFrame(rows)
    if state_severity_df is not None and not state_severity_df.empty:
        validate_pre_december_dates(state_severity_df, date_col="observation_date", allow_december=config.allow_december)
        st_sub = state_severity_df.loc[
            state_severity_df["geography_level"].astype(str) == "state",
            [
                "observation_date",
                "geography_id",
                "target_name",
                "severity_tier",
                "combined_anomaly_score",
                "iforest_binary_flag",
                "persistence_streak_days",
            ],
        ].rename(
            columns={
                "geography_id": "state",
                "severity_tier": "state_direct_severity_tier",
                "combined_anomaly_score": "state_direct_combined_score",
                "iforest_binary_flag": "state_iforest_binary_flag",
                "persistence_streak_days": "state_persistence_streak_days",
            }
        )
        st_sub["observation_date"] = pd.to_datetime(st_sub["observation_date"]).dt.normalize()
        out = out.merge(st_sub, on=["observation_date", "state", "target_name"], how="left", validate="one_to_one")

    out = out.sort_values(["state", "target_name", "observation_date"], kind="mergesort").reset_index(drop=True)
    # Mark persistent regional shift when either multi_district_state_event persists or state streak >= min_persistent_days
    state_streak = out.get("state_persistence_streak_days", pd.Series(0, index=out.index)).fillna(0).to_numpy()
    out["persistent_regional_shift_flag"] = (
        (out["multi_district_state_event"].to_numpy(dtype=bool) & (out["max_district_persistence_days"].to_numpy() >= int(config.min_persistent_days)))
        | (state_streak >= int(config.min_persistent_days))
    )
    return out


def aggregate_source_conditioned_summary(severity_df: pd.DataFrame, *, allow_december: bool = False) -> pd.DataFrame:
    """Summarize scorable & severity breakdowns grouped strictly by `(geography_level, target_name)`."""
    validate_pre_december_dates(severity_df, date_col="observation_date", allow_december=allow_december)
    if severity_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for (grain, tgt), grp in severity_df.groupby(["geography_level", "target_name"], sort=True):
        sc = grp["combined_scorability_status"] == "SCORABLE"
        sc_n = int(sc.sum())
        tier = grp["severity_tier"]
        rows.append(
            {
                "geography_level": grain,
                "target_name": tgt,
                "total_rows": int(len(grp)),
                "scorable_rows": sc_n,
                "scorable_pct": round(100.0 * sc_n / max(1, len(grp)), 2),
                "not_scorable_rows": int((tier == "NOT_SCORABLE").sum()),
                "normal_count": int((tier == "NORMAL").sum()),
                "watch_count": int((tier == "WATCH").sum()),
                "high_count": int((tier == "HIGH").sum()),
                "critical_count": int((tier == "CRITICAL").sum()),
                "high_critical_combined_count": int(tier.isin(["HIGH", "CRITICAL"]).sum()),
                "high_critical_rate_pct": round(
                    100.0 * float(tier.isin(["HIGH", "CRITICAL"]).sum()) / max(1, sc_n), 2
                ),
            }
        )
    return pd.DataFrame(rows)
