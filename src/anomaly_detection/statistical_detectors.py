"""Causal, explainable statistical anomaly detectors for Phase 6.3 (non-ML).

Implements four independent statistical detectors consuming Phase 6.2 causal features:
  A. Rolling Median + MAD (`score_rolling_median_mad`, raw & causal log1p scales)
  B. Weekday-Stratified MAD (`score_weekday_stratified_mad`, raw & causal log1p scales)
  C. CUSUM Persistent-Shift (`score_cusum_persistent_shift`, causal log1p MAD scale with gap decay/reset)
  D. Two-Window Median Shift (`score_two_window_median_shift`, strictly [t-7, t-1] vs [t-28, t-1])

Zero ML training, zero severity tiers, zero probability calibration, zero December access.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from src.anomaly_detection.data_prep import DataPreparationError, HELD_OUT_DECEMBER_START
from src.anomaly_detection.feature_builder import (
    APPLICABLE_ANOMALY_TARGETS,
    TARGET_OBSERVED_COL_MAP,
    TARGET_PREFIX_MAP,
    _build_contiguous_2d_panel,
    _compute_causal_dow_for_matrix,
    _compute_causal_rolling_for_matrix,
)

DETECTOR_OUTPUT_COLUMNS: tuple[str, ...] = (
    "geography_level",
    "geography_id",
    "observation_date",
    "target_name",
    "detector_name",
    "raw_observed_value",
    "historical_reference_value",
    "deviation",
    "signed_anomaly_score",
    "anomaly_direction",
    "scorability_status",
    "unscorable_reason",
    "historical_observation_count",
    "detector_config_version",
)

ALLOWED_DIRECTIONS: frozenset[str] = frozenset({"HIGH", "LOW", "NONE", "NOT_SCORABLE"})
ALLOWED_SCORABILITY: frozenset[str] = frozenset({"SCORABLE", "NOT_SCORABLE"})
_MAD_CONSISTENCY_CONST: float = 0.6745


@dataclass(frozen=True)
class RollingMADConfig:
    """Configuration for Rolling 28-Day Median + MAD detector."""

    scale: Literal["raw", "log1p"] = "raw"
    upper_threshold: float = 3.5
    lower_threshold: float = -3.5
    min_obs_28d: int = 10
    window_days: int = 28

    @property
    def version_tag(self) -> str:
        return (
            f"rolling_mad_v1|scale={self.scale}|w={self.window_days}"
            f"|min_obs={self.min_obs_28d}|thr=[{self.lower_threshold},{self.upper_threshold}]"
        )


@dataclass(frozen=True)
class WeekdayMADConfig:
    """Configuration for Weekday-Stratified Median + MAD detector."""

    scale: Literal["raw", "log1p"] = "raw"
    upper_threshold: float = 3.5
    lower_threshold: float = -3.5
    min_obs_dow: int = 2
    lookback_weeks: int = 8

    @property
    def version_tag(self) -> str:
        return (
            f"weekday_mad_v1|scale={self.scale}|weeks={self.lookback_weeks}"
            f"|min_obs={self.min_obs_dow}|thr=[{self.lower_threshold},{self.upper_threshold}]"
        )


@dataclass(frozen=True)
class CUSUMConfig:
    """Configuration for Causal Two-Sided CUSUM Persistent-Shift detector."""

    allowance_k: float = 0.5
    decision_h: float = 4.0
    gap_attenuation_gamma: float = 0.5
    reset_gap_days: int = 4
    min_obs_28d: int = 10
    window_days: int = 28

    @property
    def version_tag(self) -> str:
        return (
            f"cusum_log1p_v1|k={self.allowance_k}|h={self.decision_h}"
            f"|gamma={self.gap_attenuation_gamma}|reset_gap={self.reset_gap_days}|min_obs={self.min_obs_28d}"
        )


@dataclass(frozen=True)
class TwoWindowShiftConfig:
    """Configuration for Causal Short-vs-Long Two-Window Median Shift detector."""

    upper_threshold: float = 2.0
    lower_threshold: float = -2.0
    min_obs_7d: int = 3
    min_obs_28d: int = 10

    @property
    def version_tag(self) -> str:
        return (
            f"two_window_shift_v1|short=7|long=28|min7={self.min_obs_7d}"
            f"|min28={self.min_obs_28d}|thr=[{self.lower_threshold},{self.upper_threshold}]"
        )


def _validate_target_and_base_columns(
    feature_df: pd.DataFrame,
    target_name: str,
    required_cols: Sequence[str],
    *,
    allow_december: bool = False,
) -> tuple[pd.DataFrame, str, str]:
    if target_name not in APPLICABLE_ANOMALY_TARGETS:
        raise ValueError(f"Unsupported target_name {target_name!r}; expected one of {APPLICABLE_ANOMALY_TARGETS}.")

    base_req = ("geography_level", "geography_id", "date", target_name, TARGET_OBSERVED_COL_MAP[target_name])
    all_req = [*base_req, *required_cols]
    missing = [c for c in all_req if c not in feature_df.columns]
    if missing:
        raise ValueError(f"Input feature DataFrame missing required columns for {target_name!r}: {missing}")

    work = feature_df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise").dt.normalize()
    if not allow_december and not work.empty and (work["date"] >= pd.Timestamp(HELD_OUT_DECEMBER_START)).any():
        raise DataPreparationError("December 2025 rows forbidden in Phase 6.3 development detection.")
    if not work.empty and (work["date"] < pd.Timestamp("2025-09-01")).any():
        raise DataPreparationError("Pre-September 2025 rows forbidden in Phase 6.3 (regime boundary protection).")

    if work["geography_level"].nunique() > 1:
        raise ValueError("Input feature_df must isolate a single geography_level ('district' or 'state') per detector call.")

    obs_col = TARGET_OBSERVED_COL_MAP[target_name]
    obs_mask = work[obs_col].astype(bool).to_numpy(dtype=bool)
    vals = pd.to_numeric(work[target_name], errors="raise").to_numpy(dtype=np.float64)

    if np.isinf(vals).any():
        raise ValueError(f"Non-finite +/-inf values detected in target column {target_name!r}.")
    if (obs_mask & np.isnan(vals)).any():
        raise ValueError(f"Observed rows ({obs_col}==True) contain NaN values in {target_name!r}.")
    if (obs_mask & (vals < 0.0)).any():
        raise ValueError(f"Negative operational values detected in observed rows of {target_name!r}.")
    if ((~obs_mask) & (~np.isnan(vals))).any():
        raise ValueError(f"Unobserved rows ({obs_col}==False) must remain NaN in {target_name!r}.")

    for col in required_cols:
        arr = pd.to_numeric(work[col], errors="raise").to_numpy(dtype=np.float64)
        if np.isinf(arr).any():
            raise ValueError(f"Non-finite +/-inf values detected in causal reference column {col!r}.")

    work = work.sort_values(["geography_id", "date"], kind="mergesort").reset_index(drop=True)
    return work, TARGET_PREFIX_MAP[target_name], obs_col


def _classify_directions(
    scores: np.ndarray,
    scorable_mask: np.ndarray,
    upper_threshold: float,
    lower_threshold: float,
) -> np.ndarray:
    dirs = np.full(len(scores), "NOT_SCORABLE", dtype=object)
    dirs[scorable_mask] = "NONE"
    hi = scorable_mask & (scores > float(upper_threshold))
    lo = scorable_mask & (scores < float(lower_threshold))
    dirs[hi] = "HIGH"
    dirs[lo] = "LOW"
    return dirs


def _assemble_output_df(
    work: pd.DataFrame,
    *,
    target_name: str,
    detector_name: str,
    raw_vals: np.ndarray,
    ref_vals: np.ndarray,
    deviations: np.ndarray,
    scores: np.ndarray,
    directions: np.ndarray,
    scorable_mask: np.ndarray,
    reasons: np.ndarray,
    hist_counts: np.ndarray,
    version_tag: str,
) -> pd.DataFrame:
    scorable_str = np.where(scorable_mask, "SCORABLE", "NOT_SCORABLE")
    out = pd.DataFrame(
        {
            "geography_level": work["geography_level"].astype(str).to_numpy(),
            "geography_id": work["geography_id"].astype(str).to_numpy(),
            "observation_date": work["date"].to_numpy(),
            "target_name": target_name,
            "detector_name": detector_name,
            "raw_observed_value": raw_vals.astype(np.float32),
            "historical_reference_value": ref_vals.astype(np.float32),
            "deviation": deviations.astype(np.float32),
            "signed_anomaly_score": scores.astype(np.float32),
            "anomaly_direction": directions,
            "scorability_status": scorable_str,
            "unscorable_reason": reasons,
            "historical_observation_count": hist_counts.astype(np.int16),
            "detector_config_version": version_tag,
        }
    )
    return out.loc[:, list(DETECTOR_OUTPUT_COLUMNS)]


def _compute_log1p_rolling_refs(work: pd.DataFrame, target_name: str, window_days: int, min_periods: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if work.empty:
        empty_f = np.empty(0, dtype=np.float64)
        return empty_f, empty_f, np.empty(0, dtype=np.int16)
    unit_ids = sorted(work["geography_id"].unique().tolist())
    all_dates = pd.date_range(start=work["date"].min(), end=work["date"].max(), freq="D")
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    row_u, row_t, mats = _build_contiguous_2d_panel(
        work,
        value_cols=[target_name],
        unit_ids=unit_ids,
        all_dates=all_dates,
        date_to_idx=date_to_idx,
    )
    raw_mat = mats[target_name]
    log_mat = np.full_like(raw_mat, np.nan, dtype=np.float64)
    valid = ~np.isnan(raw_mat)
    log_mat[valid] = np.log1p(raw_mat[valid])
    med, mad, cnt = _compute_causal_rolling_for_matrix(log_mat, window_days=window_days, min_periods=min_periods)
    return med[row_u, row_t], mad[row_u, row_t], cnt[row_u, row_t]


def _compute_log1p_dow_refs(work: pd.DataFrame, target_name: str, lookback_weeks: int, min_periods: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if work.empty:
        empty_f = np.empty(0, dtype=np.float64)
        return empty_f, empty_f, np.empty(0, dtype=np.int16)
    unit_ids = sorted(work["geography_id"].unique().tolist())
    all_dates = pd.date_range(start=work["date"].min(), end=work["date"].max(), freq="D")
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    row_u, row_t, mats = _build_contiguous_2d_panel(
        work,
        value_cols=[target_name],
        unit_ids=unit_ids,
        all_dates=all_dates,
        date_to_idx=date_to_idx,
    )
    raw_mat = mats[target_name]
    log_mat = np.full_like(raw_mat, np.nan, dtype=np.float64)
    valid = ~np.isnan(raw_mat)
    log_mat[valid] = np.log1p(raw_mat[valid])
    med, mad, cnt = _compute_causal_dow_for_matrix(
        log_mat,
        all_dates,
        lookback_weeks=lookback_weeks,
        min_periods=min_periods,
    )
    return med[row_u, row_t], mad[row_u, row_t], cnt[row_u, row_t]


def _evaluate_mad_detector(
    *,
    work: pd.DataFrame,
    target_name: str,
    obs_col: str,
    detector_name: str,
    raw_obs: np.ndarray,
    eval_obs: np.ndarray,
    eval_med: np.ndarray,
    eval_mad: np.ndarray,
    hist_cnt: np.ndarray,
    raw_ref_for_report: np.ndarray,
    min_obs_required: int,
    upper_threshold: float,
    lower_threshold: float,
    version_tag: str,
) -> pd.DataFrame:
    n = len(work)
    obs_mask = work[obs_col].astype(bool).to_numpy(dtype=bool) & (~np.isnan(raw_obs))
    suff_mask = obs_mask & (hist_cnt >= int(min_obs_required)) & (~np.isnan(eval_med)) & (~np.isnan(eval_mad))
    zero_mad = suff_mask & (eval_mad == 0.0)
    scorable = suff_mask & (eval_mad > 0.0)

    deviations = np.full(n, np.nan, dtype=np.float64)
    dev_ok = obs_mask & (~np.isnan(raw_ref_for_report))
    deviations[dev_ok] = raw_obs[dev_ok] - raw_ref_for_report[dev_ok]

    scores = np.full(n, np.nan, dtype=np.float64)
    scores[scorable] = _MAD_CONSISTENCY_CONST * (eval_obs[scorable] - eval_med[scorable]) / eval_mad[scorable]

    reasons = np.full(n, None, dtype=object)
    reasons[~obs_mask] = "SOURCE_UNOBSERVED"
    reasons[obs_mask & (~suff_mask)] = "INSUFFICIENT_HISTORICAL_OBSERVATIONS"
    reasons[zero_mad & (eval_med == 0.0)] = "ZERO_HISTORICAL_MAD_ALL_ZERO_WINDOW"
    reasons[zero_mad & (eval_med != 0.0)] = "ZERO_HISTORICAL_MAD"

    directions = _classify_directions(scores, scorable, upper_threshold, lower_threshold)
    return _assemble_output_df(
        work,
        target_name=target_name,
        detector_name=detector_name,
        raw_vals=raw_obs,
        ref_vals=raw_ref_for_report,
        deviations=deviations,
        scores=scores,
        directions=directions,
        scorable_mask=scorable,
        reasons=reasons,
        hist_counts=hist_cnt,
        version_tag=version_tag,
    )


def score_rolling_median_mad(
    feature_df: pd.DataFrame,
    target_name: str,
    *,
    config: RollingMADConfig | None = None,
    allow_december: bool = False,
) -> pd.DataFrame:
    """Detector A: Rolling 28-Day Median + MAD Modified Z-Score (`raw` or causal `log1p`)."""
    cfg = config or RollingMADConfig()
    if cfg.scale not in {"raw", "log1p"}:
        raise ValueError(f"Unsupported scale {cfg.scale!r}; expected 'raw' or 'log1p'.")

    pref = TARGET_PREFIX_MAP.get(target_name, "")
    req_cols = [
        f"{pref}_trailing_28d_median",
        f"{pref}_trailing_28d_mad",
        f"{pref}_trailing_28d_obs_count",
    ]
    work, pref, obs_col = _validate_target_and_base_columns(
        feature_df, target_name, req_cols, allow_december=allow_december
    )

    raw_obs = pd.to_numeric(work[target_name], errors="coerce").to_numpy(dtype=np.float64)
    raw_med28 = pd.to_numeric(work[f"{pref}_trailing_28d_median"], errors="coerce").to_numpy(dtype=np.float64)
    raw_mad28 = pd.to_numeric(work[f"{pref}_trailing_28d_mad"], errors="coerce").to_numpy(dtype=np.float64)
    cnt28 = pd.to_numeric(work[f"{pref}_trailing_28d_obs_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)

    if cfg.scale == "raw":
        eval_obs = raw_obs
        eval_med = raw_med28
        eval_mad = raw_mad28
        detector_name = "rolling_median_mad"
    else:
        eval_obs = np.where(~np.isnan(raw_obs), np.log1p(raw_obs), np.nan)
        eval_med, eval_mad, cnt28 = _compute_log1p_rolling_refs(
            work, target_name, window_days=cfg.window_days, min_periods=cfg.min_obs_28d
        )
        detector_name = "rolling_median_mad_log1p"

    return _evaluate_mad_detector(
        work=work,
        target_name=target_name,
        obs_col=obs_col,
        detector_name=detector_name,
        raw_obs=raw_obs,
        eval_obs=eval_obs,
        eval_med=eval_med,
        eval_mad=eval_mad,
        hist_cnt=cnt28,
        raw_ref_for_report=raw_med28,
        min_obs_required=cfg.min_obs_28d,
        upper_threshold=cfg.upper_threshold,
        lower_threshold=cfg.lower_threshold,
        version_tag=cfg.version_tag,
    )


def score_weekday_stratified_mad(
    feature_df: pd.DataFrame,
    target_name: str,
    *,
    config: WeekdayMADConfig | None = None,
    allow_december: bool = False,
) -> pd.DataFrame:
    """Detector B: Causal Matching-Weekday Median + MAD detector."""
    cfg = config or WeekdayMADConfig()
    if cfg.scale not in {"raw", "log1p"}:
        raise ValueError(f"Unsupported scale {cfg.scale!r}; expected 'raw' or 'log1p'.")

    pref = TARGET_PREFIX_MAP.get(target_name, "")
    req_cols = [
        f"{pref}_dow_hist_median",
        f"{pref}_dow_hist_mad",
        f"{pref}_dow_hist_obs_count",
    ]
    work, pref, obs_col = _validate_target_and_base_columns(
        feature_df, target_name, req_cols, allow_december=allow_december
    )

    raw_obs = pd.to_numeric(work[target_name], errors="coerce").to_numpy(dtype=np.float64)
    raw_dm = pd.to_numeric(work[f"{pref}_dow_hist_median"], errors="coerce").to_numpy(dtype=np.float64)
    raw_dmd = pd.to_numeric(work[f"{pref}_dow_hist_mad"], errors="coerce").to_numpy(dtype=np.float64)
    dcnt = pd.to_numeric(work[f"{pref}_dow_hist_obs_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)

    if cfg.scale == "raw":
        eval_obs = raw_obs
        eval_med = raw_dm
        eval_mad = raw_dmd
        detector_name = "weekday_stratified_mad"
    else:
        eval_obs = np.where(~np.isnan(raw_obs), np.log1p(raw_obs), np.nan)
        eval_med, eval_mad, dcnt = _compute_log1p_dow_refs(
            work, target_name, lookback_weeks=cfg.lookback_weeks, min_periods=cfg.min_obs_dow
        )
        detector_name = "weekday_stratified_mad_log1p"

    return _evaluate_mad_detector(
        work=work,
        target_name=target_name,
        obs_col=obs_col,
        detector_name=detector_name,
        raw_obs=raw_obs,
        eval_obs=eval_obs,
        eval_med=eval_med,
        eval_mad=eval_mad,
        hist_cnt=dcnt,
        raw_ref_for_report=raw_dm,
        min_obs_required=cfg.min_obs_dow,
        upper_threshold=cfg.upper_threshold,
        lower_threshold=cfg.lower_threshold,
        version_tag=cfg.version_tag,
    )


def score_cusum_persistent_shift(
    feature_df: pd.DataFrame,
    target_name: str,
    *,
    config: CUSUMConfig | None = None,
    allow_december: bool = False,
) -> pd.DataFrame:
    """Detector C: Causal Two-Sided CUSUM Persistent-Shift detector on scaled log1p residuals."""
    cfg = config or CUSUMConfig()
    pref = TARGET_PREFIX_MAP.get(target_name, "")
    req_cols = [
        f"{pref}_trailing_28d_median",
        f"{pref}_trailing_28d_obs_count",
    ]
    work, pref, obs_col = _validate_target_and_base_columns(
        feature_df, target_name, req_cols, allow_december=allow_december
    )

    n = len(work)
    raw_obs = pd.to_numeric(work[target_name], errors="coerce").to_numpy(dtype=np.float64)
    raw_med28 = pd.to_numeric(work[f"{pref}_trailing_28d_median"], errors="coerce").to_numpy(dtype=np.float64)
    log_med28, log_mad28, cnt28 = _compute_log1p_rolling_refs(
        work, target_name, window_days=cfg.window_days, min_periods=cfg.min_obs_28d
    )

    obs_mask = work[obs_col].astype(bool).to_numpy(dtype=bool) & (~np.isnan(raw_obs))
    suff_mask = obs_mask & (cnt28 >= int(cfg.min_obs_28d)) & (~np.isnan(log_med28)) & (~np.isnan(log_mad28))
    zero_scale = suff_mask & (log_mad28 == 0.0)
    scorable = suff_mask & (log_mad28 > 0.0)

    # Standardized causal log1p step residual z_t; non-scorable rows remain NaN and never bias accumulators
    z_arr = np.full(n, np.nan, dtype=np.float64)
    sigma_t = log_mad28[scorable] / _MAD_CONSISTENCY_CONST
    z_arr[scorable] = (np.log1p(raw_obs[scorable]) - log_med28[scorable]) / sigma_t

    scores = np.full(n, np.nan, dtype=np.float64)
    geo_ids = work["geography_id"].astype(str).to_numpy()
    dates_ns = work["date"].to_numpy(dtype="datetime64[D]")

    s_pos = 0.0
    s_neg = 0.0
    prev_geo: str | None = None
    prev_valid_date: np.datetime64 | None = None

    k = float(cfg.allowance_k)
    gamma_base = float(cfg.gap_attenuation_gamma)
    reset_days = int(cfg.reset_gap_days)

    for i in range(n):
        gid = geo_ids[i]
        d_cur = dates_ns[i]
        if gid != prev_geo:
            s_pos = 0.0
            s_neg = 0.0
            prev_geo = gid
            prev_valid_date = None

        if not scorable[i]:
            continue

        if prev_valid_date is None:
            decay = 0.0
        else:
            gap_days = int((d_cur - prev_valid_date) / np.timedelta64(1, "D"))
            if gap_days >= reset_days:
                decay = 0.0
            elif gap_days <= 1:
                decay = 1.0
            else:
                decay = gamma_base ** (gap_days - 1)

        z_val = z_arr[i]
        s_pos = max(0.0, decay * s_pos + (z_val - k))
        s_neg = max(0.0, decay * s_neg + (-z_val - k))
        prev_valid_date = d_cur

        scores[i] = s_pos if s_pos >= s_neg else -s_neg

    deviations = np.full(n, np.nan, dtype=np.float64)
    dev_ok = obs_mask & (~np.isnan(raw_med28))
    deviations[dev_ok] = raw_obs[dev_ok] - raw_med28[dev_ok]

    reasons = np.full(n, None, dtype=object)
    reasons[~obs_mask] = "SOURCE_UNOBSERVED"
    reasons[obs_mask & (~suff_mask)] = "INSUFFICIENT_HISTORICAL_OBSERVATIONS"
    reasons[zero_scale] = "ZERO_HISTORICAL_SCALE"

    directions = _classify_directions(scores, scorable, cfg.decision_h, -cfg.decision_h)
    return _assemble_output_df(
        work,
        target_name=target_name,
        detector_name="cusum_persistent_shift",
        raw_vals=raw_obs,
        ref_vals=raw_med28,
        deviations=deviations,
        scores=scores,
        directions=directions,
        scorable_mask=scorable,
        reasons=reasons,
        hist_counts=cnt28,
        version_tag=cfg.version_tag,
    )


def score_two_window_median_shift(
    feature_df: pd.DataFrame,
    target_name: str,
    *,
    config: TwoWindowShiftConfig | None = None,
    allow_december: bool = False,
) -> pd.DataFrame:
    """Detector D: Strictly Historical Short-vs-Long Window ([t-7, t-1] vs [t-28, t-1]) Shift Detector."""
    cfg = config or TwoWindowShiftConfig()
    pref = TARGET_PREFIX_MAP.get(target_name, "")
    req_cols = [
        f"{pref}_trailing_7d_median",
        f"{pref}_trailing_28d_median",
        f"{pref}_trailing_28d_mad",
        f"{pref}_trailing_7d_obs_count",
        f"{pref}_trailing_28d_obs_count",
        f"{pref}_short_vs_long_median_diff",
    ]
    work, pref, obs_col = _validate_target_and_base_columns(
        feature_df, target_name, req_cols, allow_december=allow_december
    )

    n = len(work)
    raw_obs = pd.to_numeric(work[target_name], errors="coerce").to_numpy(dtype=np.float64)
    m7 = pd.to_numeric(work[f"{pref}_trailing_7d_median"], errors="coerce").to_numpy(dtype=np.float64)
    m28 = pd.to_numeric(work[f"{pref}_trailing_28d_median"], errors="coerce").to_numpy(dtype=np.float64)
    mad28 = pd.to_numeric(work[f"{pref}_trailing_28d_mad"], errors="coerce").to_numpy(dtype=np.float64)
    c7 = pd.to_numeric(work[f"{pref}_trailing_7d_obs_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    c28 = pd.to_numeric(work[f"{pref}_trailing_28d_obs_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    diff_arr = pd.to_numeric(work[f"{pref}_short_vs_long_median_diff"], errors="coerce").to_numpy(dtype=np.float64)

    obs_mask = work[obs_col].astype(bool).to_numpy(dtype=bool) & (~np.isnan(raw_obs))
    suff_mask = (
        obs_mask
        & (c7 >= int(cfg.min_obs_7d))
        & (c28 >= int(cfg.min_obs_28d))
        & (~np.isnan(m7))
        & (~np.isnan(m28))
        & (~np.isnan(mad28))
    )
    zero_mad = suff_mask & (mad28 == 0.0)
    scorable = suff_mask & (mad28 > 0.0)

    scores = np.full(n, np.nan, dtype=np.float64)
    scores[scorable] = _MAD_CONSISTENCY_CONST * diff_arr[scorable] / mad28[scorable]

    reasons = np.full(n, None, dtype=object)
    reasons[~obs_mask] = "SOURCE_UNOBSERVED"
    reasons[obs_mask & (~suff_mask)] = "INSUFFICIENT_HISTORICAL_OBSERVATIONS"
    reasons[zero_mad & (m28 == 0.0)] = "ZERO_HISTORICAL_MAD_ALL_ZERO_WINDOW"
    reasons[zero_mad & (m28 != 0.0)] = "ZERO_HISTORICAL_MAD"

    directions = _classify_directions(scores, scorable, cfg.upper_threshold, cfg.lower_threshold)
    return _assemble_output_df(
        work,
        target_name=target_name,
        detector_name="two_window_median_shift",
        raw_vals=raw_obs,
        ref_vals=m28,
        deviations=diff_arr,
        scores=scores,
        directions=directions,
        scorable_mask=scorable,
        reasons=reasons,
        hist_counts=c28,
        version_tag=cfg.version_tag,
    )


def run_statistical_detectors(
    feature_df: pd.DataFrame,
    targets: Sequence[str] = ("total_bio", "total_demo"),
    *,
    rolling_config: RollingMADConfig | None = None,
    weekday_config: WeekdayMADConfig | None = None,
    cusum_config: CUSUMConfig | None = None,
    two_window_config: TwoWindowShiftConfig | None = None,
    allow_december: bool = False,
) -> pd.DataFrame:
    """Execute all four independent statistical detectors and concatenate canonical outputs."""
    frames: list[pd.DataFrame] = []
    for target in targets:
        frames.append(score_rolling_median_mad(feature_df, target, config=rolling_config, allow_december=allow_december))
        frames.append(score_weekday_stratified_mad(feature_df, target, config=weekday_config, allow_december=allow_december))
        frames.append(score_cusum_persistent_shift(feature_df, target, config=cusum_config, allow_december=allow_december))
        frames.append(score_two_window_median_shift(feature_df, target, config=two_window_config, allow_december=allow_december))
    if not frames:
        return pd.DataFrame(columns=list(DETECTOR_OUTPUT_COLUMNS))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        combined = pd.concat(frames, ignore_index=True)
    return combined.loc[:, list(DETECTOR_OUTPUT_COLUMNS)]
