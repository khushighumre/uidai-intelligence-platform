"""Deterministic operational severity classification for UIDAI anomaly alerts (Phase 6.5).

Implements five canonical severity tiers:
  - `NOT_SCORABLE`: Missing source, insufficient historical observations, or zero-MAD window.
  - `NORMAL`: Scorable observation within calibrated operational variation.
  - `WATCH`: Single-detector elevation, mild multi-pillar elevation, or directional conflict.
  - `HIGH`: Strong corroborated deviation across distinct pillars or multi-detector agreement.
  - `CRITICAL`: Extreme multi-pillar corroborated operational anomaly with verified history.

Enforces two core safety guarantees:
  1. Never assigns severity from missing or unscorable evidence.
  2. Never promotes a single extreme raw score automatically to `CRITICAL`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.anomaly_detection.calibration import validate_pre_december_dates

SEVERITY_TIERS: tuple[str, ...] = ("NORMAL", "WATCH", "HIGH", "CRITICAL", "NOT_SCORABLE")
INTERPRETATION_CAVEAT = "OPERATIONAL_ANOMALY_INDICATOR_NOT_FRAUD_OR_DEMAND"


@dataclass(frozen=True)
class SeverityConfig:
    """Explicit calibrated decision rules mapping combined & pillar evidence to severity tiers."""

    watch_combined_threshold: float = 0.93
    high_combined_threshold: float = 0.96
    high_single_pillar_combined_threshold: float = 0.985
    critical_combined_threshold: float = 0.98
    critical_min_corroborating_pillars: int = 2
    critical_min_history_days: int = 14
    low_volume_median_floor: float = 100.0
    allow_december: bool = False


def _compute_alert_persistence_streak(
    work: pd.DataFrame,
    is_elevated: np.ndarray,
) -> np.ndarray:
    """Count consecutive elevated scorable calendar observations per geography_id (breaks on missing gaps)."""
    n = len(work)
    streaks = np.zeros(n, dtype=np.int16)
    gids = work["geography_id"].astype(str).to_numpy()
    dates = work["observation_date"].to_numpy(dtype="datetime64[D]")

    prev_gid: str | None = None
    prev_date: np.datetime64 | None = None
    cur_streak = 0
    for i in range(n):
        gid = gids[i]
        d = dates[i]
        if gid != prev_gid:
            cur_streak = 0
            prev_gid = gid
            prev_date = None

        if not bool(is_elevated[i]):
            cur_streak = 0
            streaks[i] = 0
            prev_date = d
            continue

        if prev_date is not None and int((d - prev_date) / np.timedelta64(1, "D")) <= 2:
            cur_streak += 1
        else:
            cur_streak = 1
        streaks[i] = cur_streak
        prev_date = d
    return streaks


def classify_operational_severity(
    scored_df: pd.DataFrame,
    *,
    config: SeverityConfig = SeverityConfig(),
) -> pd.DataFrame:
    """Assign deterministic `NOT_SCORABLE` / `NORMAL` / `WATCH` / `HIGH` / `CRITICAL` tiers with provenance."""
    req = [
        "geography_level",
        "geography_id",
        "parent_state",
        "observation_date",
        "target_name",
        "raw_observed_value",
        "source_observed",
        "trailing_28d_median",
        "trailing_28d_obs_count",
        "hist_sufficiency_flag",
        "combined_anomaly_score",
        "combined_scorability_status",
        "combined_unscorable_reason",
        "corroborating_pillar_count",
        "triggered_watch_count",
        "triggered_high_count",
        "triggered_critical_count",
        "triggered_detectors",
        "directional_conflict_flag",
        "dominant_direction",
    ]
    missing = [c for c in req if c not in scored_df.columns]
    if missing:
        raise ValueError(f"scored_df missing required columns for severity classification: {missing}")

    work = validate_pre_december_dates(
        scored_df,
        date_col="observation_date",
        allow_december=config.allow_december,
    )
    work = work.sort_values(["geography_id", "target_name", "observation_date"], kind="mergesort").reset_index(drop=True)
    n = len(work)

    src_obs = work["source_observed"].astype(bool).to_numpy(dtype=bool)
    scorable = (work["combined_scorability_status"].astype(str) == "SCORABLE").to_numpy(dtype=bool) & src_obs
    comb = pd.to_numeric(work["combined_anomaly_score"], errors="coerce").to_numpy(dtype=np.float64)
    scorable = scorable & np.isfinite(comb)

    pillars = pd.to_numeric(work["corroborating_pillar_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    trig_watch = pd.to_numeric(work["triggered_watch_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    trig_high = pd.to_numeric(work["triggered_high_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    trig_crit = pd.to_numeric(work["triggered_critical_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    conflict = work["directional_conflict_flag"].astype(bool).to_numpy(dtype=bool)
    hist_cnt = pd.to_numeric(work["trailing_28d_obs_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    med28 = pd.to_numeric(work["trailing_28d_median"], errors="coerce").to_numpy(dtype=np.float64)

    # Critical requires >= 2 corroborating pillars + extreme combined percentile or multi-detector high/critical evidence + >=14d history
    is_critical = (
        scorable
        & (pillars >= int(config.critical_min_corroborating_pillars))
        & (hist_cnt >= int(config.critical_min_history_days))
        & ((comb >= float(config.critical_combined_threshold)) | ((trig_crit >= 2) & (trig_high >= 2)))
    )

    # High requires either multi-pillar corroboration above high threshold, OR multi-detector convergence (e.g. rolling + weekday/cusum) at extreme percentile
    is_high = (
        scorable
        & (~is_critical)
        & (
            ((pillars >= 2) & (comb >= float(config.high_combined_threshold)) & (trig_high >= 1))
            | ((comb >= float(config.high_single_pillar_combined_threshold)) & (trig_high >= 2))
            | ((pillars >= 2) & (trig_high >= 2))
        )
    )

    # Watch catches elevated combined score, single-detector triggers (never promoted blindly to CRITICAL), or conflicting directional signals
    is_watch = (
        scorable
        & (~is_critical)
        & (~is_high)
        & ((comb >= float(config.watch_combined_threshold)) | (trig_watch >= 1) | conflict)
    )

    severity = np.full(n, "NORMAL", dtype=object)
    severity[~scorable] = "NOT_SCORABLE"
    severity[is_watch] = "WATCH"
    severity[is_high] = "HIGH"
    severity[is_critical] = "CRITICAL"

    elevated = is_watch | is_high | is_critical
    streaks = _compute_alert_persistence_streak(work, elevated)

    # Primary reason & human-readable guardrail notes
    reasons = np.full(n, "WITHIN_CALIBRATED_BASELINE", dtype=object)
    reasons[~scorable] = work["combined_unscorable_reason"].where(~scorable, "UNSCORABLE").to_numpy()[~scorable]
    reasons[is_watch & conflict] = "CONFLICTING_DETECTOR_SIGNALS"
    reasons[is_watch & (~conflict) & (trig_watch == 1)] = "SINGLE_DETECTOR_ELEVATION"
    reasons[is_watch & (~conflict) & (trig_watch != 1)] = "MODERATE_COMBINED_ELEVATION"
    reasons[is_high] = "MULTI_DETECTOR_HIGH_DEVIATION"
    reasons[is_critical] = "MULTI_PILLAR_CRITICAL_CORROBORATION"

    low_vol = np.isfinite(med28) & (med28 < float(config.low_volume_median_floor))
    multi_state_pc = (
        pd.to_numeric(work.get("pincode_multi_state_count", 0), errors="coerce").fillna(0).to_numpy(dtype=np.int32) > 0
    )

    src_quality_note = np.where(
        ~src_obs,
        "UNOBSERVED_SOURCE_EXCLUDED",
        np.where(
            work["all_sources_observed"].astype(bool).to_numpy() if "all_sources_observed" in work.columns else True,
            "ALL_THREE_SOURCES_OBSERVED",
            "PARTIAL_SOURCE_COVERAGE_OBSERVED",
        ),
    )

    out = work.copy()
    out["severity_tier"] = severity
    out["severity_rank"] = (
        pd.Series(severity).map({"NOT_SCORABLE": -1, "NORMAL": 0, "WATCH": 1, "HIGH": 2, "CRITICAL": 3}).astype(np.int8)
    )
    out["primary_severity_reason"] = reasons
    out["persistence_streak_days"] = streaks
    out["low_volume_flag"] = low_vol
    out["multi_state_pincode_flag"] = multi_state_pc
    out["source_quality_note"] = src_quality_note
    out["interpretation_caveat"] = INTERPRETATION_CAVEAT
    return out
