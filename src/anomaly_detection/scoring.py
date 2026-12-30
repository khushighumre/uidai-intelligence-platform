"""Detector score normalization, non-redundant pillar fusion, and agreement evaluation (Phase 6.5).

Preserves every detector's raw signed/undirected score alongside empirical
calibration-fold CDF percentiles (`[0, 1]`), combines non-redundant pillars
without double-counting correlated point detectors, and never infers or
fabricates scores on unobserved/insufficient-history inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.anomaly_detection.calibration import (
    CANONICAL_STAT_DETECTORS,
    interpolate_empirical_percentile,
    validate_pre_december_dates,
)
from src.anomaly_detection.feature_builder import (
    APPLICABLE_ANOMALY_TARGETS,
    TARGET_OBSERVED_COL_MAP,
    TARGET_PREFIX_MAP,
)

# Default non-redundant pillar weights (sum = 1.0 when all 3 pillars are scorable)
DEFAULT_PILLAR_WEIGHTS: dict[str, float] = {
    "point": 0.40,
    "shift": 0.30,
    "multivariate": 0.30,
}


@dataclass(frozen=True)
class ScoringConfig:
    """Configuration for calibrated empirical percentile scoring & pillar aggregation."""

    weight_point: float = 0.40
    weight_shift: float = 0.30
    weight_multivariate: float = 0.30
    point_subweight_rolling: float = 0.70
    point_subweight_weekday: float = 0.30
    shift_subweight_cusum: float = 0.65
    shift_subweight_two_window: float = 0.35
    pillar_trigger_percentile: float = 0.95
    detector_watch_percentile: float = 0.95
    detector_high_percentile: float = 0.98
    detector_critical_percentile: float = 0.99
    detector_watch_min_abs: Mapping[str, float] | None = None
    detector_high_min_abs: Mapping[str, float] | None = None
    detector_critical_min_abs: Mapping[str, float] | None = None
    allow_december: bool = False


DEFAULT_WATCH_MIN_ABS: dict[str, float] = {
    "rolling_median_mad": 3.0,
    "weekday_stratified_mad": 5.0,
    "cusum_persistent_shift": 4.5,
    "two_window_median_shift": 1.25,
}
DEFAULT_HIGH_MIN_ABS: dict[str, float] = {
    "rolling_median_mad": 4.0,
    "weekday_stratified_mad": 10.0,
    "cusum_persistent_shift": 7.0,
    "two_window_median_shift": 1.65,
}
DEFAULT_CRITICAL_MIN_ABS: dict[str, float] = {
    "rolling_median_mad": 5.5,
    "weekday_stratified_mad": 20.0,
    "cusum_persistent_shift": 12.0,
    "two_window_median_shift": 2.25,
}


def _weighted_pair(
    a: np.ndarray,
    b: np.ndarray,
    wa: float,
    wb: float,
) -> np.ndarray:
    """Weighted average over finite elements of (a, b), returning NaN if both are NaN."""
    ok_a = np.isfinite(a)
    ok_b = np.isfinite(b)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    both = ok_a & ok_b
    only_a = ok_a & (~ok_b)
    only_b = (~ok_a) & ok_b
    denom = float(wa + wb)
    out[both] = (wa * a[both] + wb * b[both]) / denom
    out[only_a] = a[only_a]
    out[only_b] = b[only_b]
    return out


def _weighted_pillars(
    p_point: np.ndarray,
    p_shift: np.ndarray,
    p_multi: np.ndarray,
    *,
    w_point: float,
    w_shift: float,
    w_multi: float,
) -> np.ndarray:
    """Renormalized weighted sum over scorable non-redundant pillars; NaN when 0 pillars are scorable."""
    stacks = [p_point, p_shift, p_multi]
    weights = [float(w_point), float(w_shift), float(w_multi)]
    num = np.zeros_like(p_point, dtype=np.float64)
    den = np.zeros_like(p_point, dtype=np.float64)
    for arr, w in zip(stacks, weights):
        ok = np.isfinite(arr)
        num[ok] += w * arr[ok]
        den[ok] += w
    out = np.full_like(p_point, np.nan, dtype=np.float64)
    has_any = den > 0.0
    out[has_any] = num[has_any] / den[has_any]
    return out


def _calibrated_detector_flag(
    scores: np.ndarray,
    pcts: np.ndarray,
    scorable: np.ndarray,
    *,
    pct_thr: float,
    min_abs: float,
) -> np.ndarray:
    return scorable & np.isfinite(scores) & np.isfinite(pcts) & (pcts >= float(pct_thr)) & (np.abs(scores) >= float(min_abs))


def score_target_with_calibration(
    feature_df: pd.DataFrame,
    stat_df: pd.DataFrame,
    iforest_df: pd.DataFrame | None,
    calibration_ref: Mapping[str, Any],
    *,
    target_name: str,
    config: ScoringConfig = ScoringConfig(),
) -> pd.DataFrame:
    """Align statistical detectors + Isolation Forest for one target & grain using frozen calibration CDFs."""
    if target_name not in APPLICABLE_ANOMALY_TARGETS:
        raise ValueError(f"Unsupported target_name {target_name!r}; expected {APPLICABLE_ANOMALY_TARGETS}.")
    if feature_df.empty:
        raise ValueError("feature_df cannot be empty.")

    work_feat = validate_pre_december_dates(feature_df, date_col="date", allow_december=config.allow_december)
    validate_pre_december_dates(stat_df, date_col="observation_date", allow_december=config.allow_december)
    if iforest_df is not None:
        validate_pre_december_dates(iforest_df, date_col="observation_date", allow_december=config.allow_december)

    grains = work_feat["geography_level"].astype(str).unique().tolist()
    if len(grains) != 1:
        raise ValueError(f"Input feature_df must contain exactly one geography_level; got {grains}.")
    grain = grains[0]

    obs_col = TARGET_OBSERVED_COL_MAP[target_name]
    pref = TARGET_PREFIX_MAP[target_name]
    base_cols = [
        "geography_level",
        "geography_id",
        "parent_state",
        "date",
        target_name,
        obs_col,
        f"{pref}_trailing_28d_median",
        f"{pref}_trailing_28d_obs_count",
        f"{pref}_hist_sufficiency_flag",
        "all_sources_observed",
        "observed_source_count",
        "pincode_multi_state_count",
    ]
    missing_cols = [c for c in base_cols if c not in work_feat.columns]
    if missing_cols:
        raise ValueError(f"feature_df missing required columns for scoring: {missing_cols}")

    panel = (
        work_feat.loc[:, base_cols]
        .rename(
            columns={
                "date": "observation_date",
                target_name: "raw_observed_value",
                obs_col: "source_observed",
                f"{pref}_trailing_28d_median": "trailing_28d_median",
                f"{pref}_trailing_28d_obs_count": "trailing_28d_obs_count",
                f"{pref}_hist_sufficiency_flag": "hist_sufficiency_flag",
            }
        )
        .sort_values(["geography_id", "observation_date"], kind="mergesort")
        .reset_index(drop=True)
    )
    panel["target_name"] = target_name
    panel["source_observed"] = panel["source_observed"].astype(bool)
    panel["hist_sufficiency_flag"] = panel["hist_sufficiency_flag"].astype(bool)

    st_sub = stat_df.loc[
        (stat_df["geography_level"].astype(str) == grain) & (stat_df["target_name"].astype(str) == target_name)
    ].copy()
    st_sub["observation_date"] = pd.to_datetime(st_sub["observation_date"]).dt.normalize()

    watch_floors = dict(DEFAULT_WATCH_MIN_ABS if config.detector_watch_min_abs is None else config.detector_watch_min_abs)
    high_floors = dict(DEFAULT_HIGH_MIN_ABS if config.detector_high_min_abs is None else config.detector_high_min_abs)
    crit_floors = dict(DEFAULT_CRITICAL_MIN_ABS if config.detector_critical_min_abs is None else config.detector_critical_min_abs)

    stat_cdfs_grain = calibration_ref.get("statistical_cdfs", {}).get(grain, {})
    det_short = {
        "rolling_median_mad": "rolling_mad",
        "weekday_stratified_mad": "weekday_mad",
        "cusum_persistent_shift": "cusum",
        "two_window_median_shift": "two_window",
    }

    n = len(panel)
    key_cols = ["geography_id", "observation_date"]

    pct_arrays: dict[str, np.ndarray] = {}
    score_arrays: dict[str, np.ndarray] = {}
    scorable_arrays: dict[str, np.ndarray] = {}
    watch_flags: dict[str, np.ndarray] = {}
    high_flags: dict[str, np.ndarray] = {}
    crit_flags: dict[str, np.ndarray] = {}
    reason_series: list[pd.Series] = []

    for det_name in CANONICAL_STAT_DETECTORS:
        short = det_short[det_name]
        cdf_key = f"{target_name}::{det_name}"
        if cdf_key not in stat_cdfs_grain:
            raise ValueError(f"Calibration reference missing key {cdf_key!r} for grain={grain!r}.")
        cdf_knots = stat_cdfs_grain[cdf_key]["cdf_knots"]

        det_rows = st_sub.loc[
            st_sub["detector_name"] == det_name,
            ["geography_id", "observation_date", "signed_anomaly_score", "scorability_status", "unscorable_reason"],
        ]
        merged = panel[key_cols].merge(det_rows, on=key_cols, how="left", validate="one_to_one")
        scorable = (merged["scorability_status"].fillna("NOT_SCORABLE") == "SCORABLE").to_numpy(dtype=bool)
        # Missing source guarantees NOT_SCORABLE
        scorable = scorable & panel["source_observed"].to_numpy(dtype=bool)
        raw_s = pd.to_numeric(merged["signed_anomaly_score"], errors="coerce").to_numpy(dtype=np.float64)
        raw_s[~scorable] = np.nan

        pct = interpolate_empirical_percentile(np.abs(raw_s), cdf_knots)
        pct[~scorable] = np.nan

        w_flag = _calibrated_detector_flag(
            raw_s,
            pct,
            scorable,
            pct_thr=config.detector_watch_percentile,
            min_abs=watch_floors[det_name],
        )
        h_flag = _calibrated_detector_flag(
            raw_s,
            pct,
            scorable,
            pct_thr=config.detector_high_percentile,
            min_abs=high_floors[det_name],
        )
        c_flag = _calibrated_detector_flag(
            raw_s,
            pct,
            scorable,
            pct_thr=config.detector_critical_percentile,
            min_abs=crit_floors[det_name],
        )

        dir_arr = np.full(n, "NOT_SCORABLE", dtype=object)
        dir_arr[scorable] = "NONE"
        dir_arr[w_flag & (raw_s > 0.0)] = "HIGH"
        dir_arr[w_flag & (raw_s < 0.0)] = "LOW"

        panel[f"{short}_score"] = raw_s.astype(np.float32)
        panel[f"{short}_percentile"] = pct.astype(np.float32)
        panel[f"{short}_scorable"] = scorable
        panel[f"{short}_direction"] = dir_arr
        panel[f"{short}_unscorable_reason"] = merged["unscorable_reason"].where(~scorable, None)

        pct_arrays[short] = pct
        score_arrays[short] = raw_s
        scorable_arrays[short] = scorable
        watch_flags[short] = w_flag
        high_flags[short] = h_flag
        crit_flags[short] = c_flag
        reason_series.append(merged["unscorable_reason"])

    # Isolation Forest applies ONLY to bio & demo dual-update scope when both required sources are observed
    if_scorable = np.zeros(n, dtype=bool)
    if_anom = np.full(n, np.nan, dtype=np.float64)
    if_dec = np.full(n, np.nan, dtype=np.float64)
    if_pct = np.full(n, np.nan, dtype=np.float64)
    if_dir = np.full(n, "NOT_APPLICABLE_TARGET", dtype=object)
    if_watch = np.zeros(n, dtype=bool)
    if_high = np.zeros(n, dtype=bool)
    if_crit = np.zeros(n, dtype=bool)
    if_bin = np.zeros(n, dtype=bool)

    if target_name in ("total_bio", "total_demo") and iforest_df is not None:
        if_cdfs_grain = calibration_ref.get("iforest_cdfs", {}).get(grain)
        if if_cdfs_grain is None:
            raise ValueError(f"Calibration reference missing Isolation Forest CDF for grain={grain!r}.")
        if_cdf_knots = if_cdfs_grain["cdf_knots"]
        if_sub = iforest_df.loc[
            iforest_df["geography_level"].astype(str) == grain,
            [
                "geography_id",
                "observation_date",
                "anomaly_score",
                "decision_function_score",
                "binary_anomaly_indicator",
                "raw_iforest_direction",
                "scoring_status",
            ],
        ].copy()
        if_sub["observation_date"] = pd.to_datetime(if_sub["observation_date"]).dt.normalize()
        m_if = panel[key_cols].merge(if_sub, on=key_cols, how="left", validate="one_to_one")

        if_scorable = (
            (m_if["scoring_status"].fillna("NOT_SCORABLE") == "SCORABLE").to_numpy(dtype=bool)
            & panel["source_observed"].to_numpy(dtype=bool)
        )
        if_anom = pd.to_numeric(m_if["anomaly_score"], errors="coerce").to_numpy(dtype=np.float64)
        if_dec = pd.to_numeric(m_if["decision_function_score"], errors="coerce").to_numpy(dtype=np.float64)
        if_bin = m_if["binary_anomaly_indicator"].fillna(False).to_numpy(dtype=bool) & if_scorable
        if_anom[~if_scorable] = np.nan
        if_dec[~if_scorable] = np.nan

        if_pct = interpolate_empirical_percentile(if_anom, if_cdf_knots)
        if_pct[~if_scorable] = np.nan

        if_watch = if_scorable & np.isfinite(if_pct) & (if_pct >= float(config.detector_watch_percentile))
        # Preserve frozen contamination threshold (binary_anomaly_indicator OR >= 98th training quantile)
        if_high = if_scorable & (if_bin | (np.isfinite(if_pct) & (if_pct >= float(config.detector_high_percentile))))
        if_crit = if_scorable & np.isfinite(if_pct) & (if_pct >= float(config.detector_critical_percentile))
        if_dir = np.where(if_scorable, "UNDIRECTED_MULTIVARIATE", "NOT_SCORABLE")

    panel["iforest_anomaly_score"] = if_anom.astype(np.float32)
    panel["iforest_decision_score"] = if_dec.astype(np.float32)
    panel["iforest_percentile"] = if_pct.astype(np.float32)
    panel["iforest_scorable"] = if_scorable
    panel["iforest_binary_flag"] = if_bin
    panel["iforest_direction"] = if_dir

    # Compute non-redundant pillars
    p_point = _weighted_pair(
        pct_arrays["rolling_mad"],
        pct_arrays["weekday_mad"],
        config.point_subweight_rolling,
        config.point_subweight_weekday,
    )
    p_shift = _weighted_pair(
        pct_arrays["cusum"],
        pct_arrays["two_window"],
        config.shift_subweight_cusum,
        config.shift_subweight_two_window,
    )
    p_multi = if_pct.copy()

    obs_mask = panel["source_observed"].to_numpy(dtype=bool)
    p_point[~obs_mask] = np.nan
    p_shift[~obs_mask] = np.nan
    p_multi[~obs_mask] = np.nan

    combined = _weighted_pillars(
        p_point,
        p_shift,
        p_multi,
        w_point=config.weight_point,
        w_shift=config.weight_shift,
        w_multi=config.weight_multivariate,
    )
    combined_scorable = obs_mask & np.isfinite(combined)

    # Corroborating pillar count (distinct pillars >= pillar_trigger_percentile)
    pt = float(config.pillar_trigger_percentile)
    pillar_point_trig = obs_mask & np.isfinite(p_point) & (p_point >= pt)
    pillar_shift_trig = obs_mask & np.isfinite(p_shift) & (p_shift >= pt)
    pillar_multi_trig = obs_mask & np.isfinite(p_multi) & (p_multi >= pt)
    corroborating_pillars = (
        pillar_point_trig.astype(np.int8)
        + pillar_shift_trig.astype(np.int8)
        + pillar_multi_trig.astype(np.int8)
    )

    triggered_watch_count = (
        watch_flags["rolling_mad"].astype(np.int8)
        + watch_flags["weekday_mad"].astype(np.int8)
        + watch_flags["cusum"].astype(np.int8)
        + watch_flags["two_window"].astype(np.int8)
        + if_watch.astype(np.int8)
    )
    triggered_high_count = (
        high_flags["rolling_mad"].astype(np.int8)
        + high_flags["weekday_mad"].astype(np.int8)
        + high_flags["cusum"].astype(np.int8)
        + high_flags["two_window"].astype(np.int8)
        + if_high.astype(np.int8)
    )
    triggered_crit_count = (
        crit_flags["rolling_mad"].astype(np.int8)
        + crit_flags["weekday_mad"].astype(np.int8)
        + crit_flags["cusum"].astype(np.int8)
        + crit_flags["two_window"].astype(np.int8)
        + if_crit.astype(np.int8)
    )

    # Directional tally across the 4 signed statistical detectors
    high_votes = np.zeros(n, dtype=np.int8)
    low_votes = np.zeros(n, dtype=np.int8)
    for short in ("rolling_mad", "weekday_mad", "cusum", "two_window"):
        w = watch_flags[short]
        s = score_arrays[short]
        high_votes += (w & (s > 0.0)).astype(np.int8)
        low_votes += (w & (s < 0.0)).astype(np.int8)

    conflict_flag = (high_votes > 0) & (low_votes > 0)
    dominant_dir = np.full(n, "NONE", dtype=object)
    dominant_dir[~combined_scorable] = "NOT_SCORABLE"
    dominant_dir[combined_scorable & conflict_flag] = "MIXED_CONFLICT"
    dominant_dir[combined_scorable & (~conflict_flag) & (high_votes > 0)] = "HIGH"
    dominant_dir[combined_scorable & (~conflict_flag) & (low_votes > 0)] = "LOW"
    dominant_dir[
        combined_scorable & (~conflict_flag) & (high_votes == 0) & (low_votes == 0) & if_watch
    ] = "UNDIRECTED_MULTIVARIATE"

    # Explicit combined unscorable reason
    unscorable_reason = np.full(n, None, dtype=object)
    unscorable_reason[~obs_mask] = "SOURCE_UNOBSERVED"
    un_hist = obs_mask & (~combined_scorable) & (~panel["hist_sufficiency_flag"].to_numpy(dtype=bool))
    unscorable_reason[un_hist] = "INSUFFICIENT_HISTORICAL_OBSERVATIONS"
    un_other = obs_mask & (~combined_scorable) & panel["hist_sufficiency_flag"].to_numpy(dtype=bool)
    unscorable_reason[un_other] = "ZERO_HISTORICAL_MAD_OR_NO_SCORABLE_PILLAR"

    # Store compact triggered-detector list per row
    trig_labels = np.full(n, "none", dtype=object)
    check_list = (
        ("rolling_mad", watch_flags["rolling_mad"]),
        ("weekday_mad", watch_flags["weekday_mad"]),
        ("cusum", watch_flags["cusum"]),
        ("two_window", watch_flags["two_window"]),
        ("iforest", if_watch),
    )
    any_trig = triggered_watch_count > 0
    if any_trig.any():
        for idx in np.flatnonzero(any_trig):
            names = [nm for nm, arr in check_list if arr[idx]]
            trig_labels[idx] = "|".join(names)

    panel["point_pillar_score"] = p_point.astype(np.float32)
    panel["shift_pillar_score"] = p_shift.astype(np.float32)
    panel["multivariate_pillar_score"] = p_multi.astype(np.float32)
    panel["combined_anomaly_score"] = combined.astype(np.float32)
    panel["combined_scorability_status"] = np.where(combined_scorable, "SCORABLE", "NOT_SCORABLE")
    panel["combined_unscorable_reason"] = unscorable_reason
    panel["corroborating_pillar_count"] = corroborating_pillars
    panel["triggered_watch_count"] = triggered_watch_count
    panel["triggered_high_count"] = triggered_high_count
    panel["triggered_critical_count"] = triggered_crit_count
    panel["triggered_detectors"] = trig_labels
    panel["directional_high_votes"] = high_votes
    panel["directional_low_votes"] = low_votes
    panel["directional_conflict_flag"] = conflict_flag
    panel["dominant_direction"] = dominant_dir
    return panel
