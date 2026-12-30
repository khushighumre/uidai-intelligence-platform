"""Vectorized, strictly causal anomaly feature engineering (Phase 6.2).

Constructs rolling historical reference statistics ending strictly at `t - 1` calendar days,
day-of-week historical references, change/trend features, source-quality flags, guarded
cross-category log-ratios (`all_sources_observed` / pairwise observed only), per-active-pincode
intensity, and district-relative-to-parent-state peer features—all without statistical
detectors, ML training, population denominators, or December data access.
"""

from __future__ import annotations

import gc
import time
import tracemalloc
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.anomaly_detection.data_prep import DataPreparationError

APPLICABLE_ANOMALY_TARGETS: tuple[str, ...] = ("total_bio", "total_demo", "total_enroll")

TARGET_PREFIX_MAP: dict[str, str] = {
    "total_bio": "bio",
    "total_demo": "demo",
    "total_enroll": "enroll",
}

TARGET_OBSERVED_COL_MAP: dict[str, str] = {
    "total_bio": "biometric_observed",
    "total_demo": "demographic_observed",
    "total_enroll": "enrolment_observed",
}

TARGET_DISTRICT_PINCODE_COL_MAP: dict[str, str] = {
    "total_bio": "active_pincodes_bio",
    "total_demo": "active_pincodes_demo",
    "total_enroll": "active_pincodes_enroll",
}


@dataclass(frozen=True)
class CausalFeatureConfig:
    """Explicit lookback and minimum-observation rules for causal anomaly features."""

    short_window_days: int = 7
    mid_window_days: int = 14
    long_window_days: int = 28
    dow_lookback_weeks: int = 8
    min_obs_7d: int = 3
    min_obs_14d: int = 5
    min_obs_28d: int = 10
    min_obs_dow: int = 2
    min_obs_share_28d: int = 10
    min_obs_cross_28d: int = 10


@dataclass(frozen=True)
class CausalFeatureResult:
    """Container pairing engineered district and state causal feature DataFrames with telemetry."""

    district_features: pd.DataFrame
    state_features: pd.DataFrame
    feature_columns_district: tuple[str, ...]
    feature_columns_state: tuple[str, ...]
    metadata: Mapping[str, Any]


def _masked_nanmedian_and_mad(win: np.ndarray, min_periods: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal median, MAD, and valid count along axis=2 of a 3D sliding view."""
    valid_mask = ~np.isnan(win)
    cnt = valid_mask.sum(axis=2, dtype=np.int16)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        med = np.nanmedian(win, axis=2)
        mad = np.nanmedian(np.abs(win - med[:, :, None]), axis=2)

    insufficient = cnt < int(min_periods)
    if insufficient.any():
        med = np.where(insufficient, np.nan, med)
        mad = np.where(insufficient, np.nan, mad)
    return med, mad, cnt


def _build_contiguous_2d_panel(
    df: pd.DataFrame,
    value_cols: Sequence[str],
    *,
    unit_ids: Sequence[str],
    all_dates: pd.DatetimeIndex,
    date_to_idx: Mapping[pd.Timestamp, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Map sparse/irregular DataFrame observations onto dense `(N_units, T_days)` float64 arrays."""
    n_units = len(unit_ids)
    n_days = len(all_dates)
    unit_to_idx = {u: i for i, u in enumerate(unit_ids)}

    row_u = df["geography_id"].map(unit_to_idx).to_numpy(dtype=np.int64)
    row_t = df["date"].map(date_to_idx).to_numpy(dtype=np.int64)

    matrices: dict[str, np.ndarray] = {}
    for col in value_cols:
        mat = np.full((n_units, n_days), np.nan, dtype=np.float64)
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        mat[row_u, row_t] = vals
        matrices[col] = mat
    return row_u, row_t, matrices


def _compute_causal_rolling_for_matrix(
    mat: np.ndarray,
    *,
    window_days: int,
    min_periods: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly backward `[t - window_days, t - 1]` median, MAD, and count (`O(N * W)`).

    Current observation at `t` NEVER enters its own `[t - window_days, t - 1]` reference window.
    """
    n_units, n_days = mat.shape
    if n_days <= 1:
        nan_out = np.full((n_units, n_days), np.nan, dtype=np.float64)
        zero_cnt = np.zeros((n_units, n_days), dtype=np.int16)
        return nan_out, nan_out.copy(), zero_cnt

    # Left-pad by `window_days` NaNs and exclude current column `t` by shifting right by 1 calendar day:
    # slice for calendar index t reads padded[..., t : t + window_days], corresponding strictly to [t-W, t-1].
    pad = np.full((n_units, window_days), np.nan, dtype=np.float64)
    hist_only = np.concatenate([pad, mat[:, :-1]], axis=1)
    win = sliding_window_view(hist_only, window_shape=window_days, axis=1)
    return _masked_nanmedian_and_mad(win, min_periods=min_periods)


def _compute_causal_dow_for_matrix(
    mat: np.ndarray,
    all_dates: pd.DatetimeIndex,
    *,
    lookback_weeks: int,
    min_periods: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal `[t - 7*lookback_weeks, t - 7]` same-weekday median, MAD, and count."""
    n_units, n_days = mat.shape
    med_out = np.full((n_units, n_days), np.nan, dtype=np.float64)
    mad_out = np.full((n_units, n_days), np.nan, dtype=np.float64)
    cnt_out = np.zeros((n_units, n_days), dtype=np.int16)

    dow_arr = all_dates.dayofweek.to_numpy(dtype=np.int8)
    for dow in range(7):
        cols = np.flatnonzero(dow_arr == dow)
        if cols.size == 0:
            continue
        sub = mat[:, cols]
        for j, t_idx in enumerate(cols):
            lo = max(0, j - int(lookback_weeks))
            if j == 0:
                continue
            hist_slice = sub[:, lo:j]
            cnt = (~np.isnan(hist_slice)).sum(axis=1, dtype=np.int16)
            cnt_out[:, t_idx] = cnt
            if not (cnt >= int(min_periods)).any():
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
                m = np.nanmedian(hist_slice, axis=1)
                md = np.nanmedian(np.abs(hist_slice - m[:, None]), axis=1)
            ok = cnt >= int(min_periods)
            med_out[ok, t_idx] = m[ok]
            mad_out[ok, t_idx] = md[ok]

    return med_out, mad_out, cnt_out


def _safe_relative_deviation(observed: np.ndarray, ref_median: np.ndarray) -> np.ndarray:
    """Compute `(y - m) / (m + 1.0)` safely preserving `NaN` when either input is missing."""
    valid = (~np.isnan(observed)) & (~np.isnan(ref_median)) & (ref_median >= 0.0)
    out = np.full(observed.shape, np.nan, dtype=np.float64)
    out[valid] = (observed[valid] - ref_median[valid]) / (ref_median[valid] + 1.0)
    return out


def _safe_log1p_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute `log1p(a) - log1p(b)` preserving `NaN` without coercing gaps to zero."""
    valid = (~np.isnan(a)) & (~np.isnan(b)) & (a >= 0.0) & (b >= 0.0)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    out[valid] = np.log1p(a[valid]) - np.log1p(b[valid])
    return out


def _build_per_unit_causal_features(
    df: pd.DataFrame,
    *,
    is_district: bool,
    config: CausalFeatureConfig,
    state_df_for_shares: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build all causal temporal, calendar, source-quality, cross-category, and geo features for one grain."""
    if df.empty:
        return df.copy()

    out = df.sort_values(["geography_id", "date"], kind="mergesort").reset_index(drop=True)
    unit_ids = sorted(out["geography_id"].unique().tolist())
    min_d = pd.Timestamp(out["date"].min())
    max_d = pd.Timestamp(out["date"].max())
    all_dates = pd.date_range(start=min_d, end=max_d, freq="D")
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    # Ensure deterministic weekday columns exist even on synthetic inputs
    out["day_of_week"] = out["date"].dt.dayofweek.astype(np.int8)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(bool)
    out["any_source_missing"] = (~out["all_sources_observed"].astype(bool)).astype(bool)

    value_cols = list(APPLICABLE_ANOMALY_TARGETS)
    # Build per-active-pincode series strictly guarded by *_observed and active_pincodes > 0
    for target in APPLICABLE_ANOMALY_TARGETS:
        pref = TARGET_PREFIX_MAP[target]
        obs_col = TARGET_OBSERVED_COL_MAP[target]
        pin_col = TARGET_DISTRICT_PINCODE_COL_MAP[target] if is_district else "active_pincodes"
        rate_col = f"{pref}_per_active_pincode"
        obs_mask = out[obs_col].to_numpy(dtype=bool)
        raw_val = pd.to_numeric(out[target], errors="coerce").to_numpy(dtype=np.float64)
        if pin_col in out.columns:
            pins = pd.to_numeric(out[pin_col], errors="coerce").to_numpy(dtype=np.float64)
            valid_pin = obs_mask & (~np.isnan(pins)) & (pins > 0.0) & (~np.isnan(raw_val))
            rate_arr = np.full(len(out), np.nan, dtype=np.float64)
            rate_arr[valid_pin] = raw_val[valid_pin] / pins[valid_pin]
        else:
            rate_arr = np.full(len(out), np.nan, dtype=np.float64)
        out[rate_col] = rate_arr.astype(np.float32)
        value_cols.append(rate_col)

    # Guarded cross-category log ratios (ONLY when both sources are simultaneously observed)
    bio_v = pd.to_numeric(out["total_bio"], errors="coerce").to_numpy(dtype=np.float64)
    demo_v = pd.to_numeric(out["total_demo"], errors="coerce").to_numpy(dtype=np.float64)
    enroll_v = pd.to_numeric(out["total_enroll"], errors="coerce").to_numpy(dtype=np.float64)
    bio_obs = out["biometric_observed"].to_numpy(dtype=bool)
    demo_obs = out["demographic_observed"].to_numpy(dtype=bool)
    enroll_obs = out["enrolment_observed"].to_numpy(dtype=bool)
    all_obs = out["all_sources_observed"].to_numpy(dtype=bool)

    bd_mask = bio_obs & demo_obs
    be_mask = all_obs & bio_obs & enroll_obs
    de_mask = all_obs & demo_obs & enroll_obs

    cross_bd = np.full(len(out), np.nan, dtype=np.float64)
    cross_bd[bd_mask] = np.log1p(bio_v[bd_mask]) - np.log1p(demo_v[bd_mask])
    cross_be = np.full(len(out), np.nan, dtype=np.float64)
    cross_be[be_mask] = np.log1p(bio_v[be_mask]) - np.log1p(enroll_v[be_mask])
    cross_de = np.full(len(out), np.nan, dtype=np.float64)
    cross_de[de_mask] = np.log1p(demo_v[de_mask]) - np.log1p(enroll_v[de_mask])

    out["cross_bio_to_demo_log_ratio"] = cross_bd.astype(np.float32)
    out["cross_bio_to_enroll_log_ratio"] = cross_be.astype(np.float32)
    out["cross_demo_to_enroll_log_ratio"] = cross_de.astype(np.float32)
    cross_cols = ("cross_bio_to_demo_log_ratio", "cross_bio_to_enroll_log_ratio", "cross_demo_to_enroll_log_ratio")
    value_cols.extend(cross_cols)

    # District-relative-to-parent-state contemporaneous share features (causal <= t for state aggregate)
    share_cols: list[str] = []
    if is_district and state_df_for_shares is not None and not state_df_for_shares.empty:
        st_cols = [
            "date",
            "state",
            "total_bio",
            "total_demo",
            "total_enroll",
            "biometric_observed",
            "demographic_observed",
            "enrolment_observed",
        ]
        st_lookup = state_df_for_shares[st_cols].rename(
            columns={
                "total_bio": "_st_total_bio",
                "total_demo": "_st_total_demo",
                "total_enroll": "_st_total_enroll",
                "biometric_observed": "_st_bio_obs",
                "demographic_observed": "_st_demo_obs",
                "enrolment_observed": "_st_enroll_obs",
            }
        )
        out = out.merge(st_lookup, on=["date", "state"], how="left", validate="many_to_one")
        for target in APPLICABLE_ANOMALY_TARGETS:
            pref = TARGET_PREFIX_MAP[target]
            obs_col = TARGET_OBSERVED_COL_MAP[target]
            st_val_col = f"_st_{target}"
            st_obs_col = f"_st_{pref}_obs"
            parent_col = f"{pref}_parent_state_val"
            share_col = f"{pref}_district_share_of_state"

            d_vals = pd.to_numeric(out[target], errors="coerce").to_numpy(dtype=np.float64)
            d_obs = out[obs_col].to_numpy(dtype=bool)
            s_vals = pd.to_numeric(out[st_val_col], errors="coerce").to_numpy(dtype=np.float64)
            s_obs = out[st_obs_col].fillna(False).to_numpy(dtype=bool)

            parent_arr = np.where(s_obs, s_vals, np.nan)
            share_ok = d_obs & s_obs & (~np.isnan(d_vals)) & (~np.isnan(s_vals)) & (s_vals > 0.0)
            share_arr = np.full(len(out), np.nan, dtype=np.float64)
            share_arr[share_ok] = d_vals[share_ok] / s_vals[share_ok]

            out[parent_col] = parent_arr.astype(np.float32)
            out[share_col] = share_arr.astype(np.float32)
            share_cols.append(share_col)
            value_cols.append(share_col)

        out = out.drop(columns=[f"_st_{t}" for t in APPLICABLE_ANOMALY_TARGETS] + [f"_st_{TARGET_PREFIX_MAP[t]}_obs" for t in APPLICABLE_ANOMALY_TARGETS])

    # Build contiguous (N_units, T_days) panel once, compute vectorized t-1 rolling & DOW statistics
    row_u, row_t, matrices = _build_contiguous_2d_panel(
        out,
        value_cols=value_cols,
        unit_ids=unit_ids,
        all_dates=all_dates,
        date_to_idx=date_to_idx,
    )

    for target in APPLICABLE_ANOMALY_TARGETS:
        pref = TARGET_PREFIX_MAP[target]
        mat = matrices[target]
        obs_vec = pd.to_numeric(out[target], errors="coerce").to_numpy(dtype=np.float64)

        med7, _, cnt7 = _compute_causal_rolling_for_matrix(
            mat, window_days=config.short_window_days, min_periods=config.min_obs_7d
        )
        med14, mad14, cnt14 = _compute_causal_rolling_for_matrix(
            mat, window_days=config.mid_window_days, min_periods=config.min_obs_14d
        )
        med28, mad28, cnt28 = _compute_causal_rolling_for_matrix(
            mat, window_days=config.long_window_days, min_periods=config.min_obs_28d
        )
        dow_med, dow_mad, dow_cnt = _compute_causal_dow_for_matrix(
            mat, all_dates, lookback_weeks=config.dow_lookback_weeks, min_periods=config.min_obs_dow
        )

        m7 = med7[row_u, row_t]
        m14 = med14[row_u, row_t]
        m28 = med28[row_u, row_t]
        md14 = mad14[row_u, row_t]
        md28 = mad28[row_u, row_t]
        c7 = cnt7[row_u, row_t]
        c14 = cnt14[row_u, row_t]
        c28 = cnt28[row_u, row_t]
        dm = dow_med[row_u, row_t]
        dmd = dow_mad[row_u, row_t]
        dc = dow_cnt[row_u, row_t]

        out[f"{pref}_trailing_7d_median"] = m7.astype(np.float32)
        out[f"{pref}_trailing_14d_median"] = m14.astype(np.float32)
        out[f"{pref}_trailing_28d_median"] = m28.astype(np.float32)
        out[f"{pref}_trailing_14d_mad"] = md14.astype(np.float32)
        out[f"{pref}_trailing_28d_mad"] = md28.astype(np.float32)
        out[f"{pref}_trailing_7d_obs_count"] = c7.astype(np.int16)
        out[f"{pref}_trailing_14d_obs_count"] = c14.astype(np.int16)
        out[f"{pref}_trailing_28d_obs_count"] = c28.astype(np.int16)
        out[f"{pref}_hist_sufficiency_flag"] = (c28 >= int(config.min_obs_28d)).astype(bool)

        out[f"{pref}_dow_hist_median"] = dm.astype(np.float32)
        out[f"{pref}_dow_hist_mad"] = dmd.astype(np.float32)
        out[f"{pref}_dow_hist_obs_count"] = dc.astype(np.int16)

        # Deviations of current observation y_t from strictly causal references ending <= t-1
        out[f"{pref}_abs_dev_28d"] = (obs_vec - m28).astype(np.float32)
        out[f"{pref}_rel_dev_28d"] = _safe_relative_deviation(obs_vec, m28).astype(np.float32)
        out[f"{pref}_log1p_dev_28d"] = _safe_log1p_diff(obs_vec, m28).astype(np.float32)
        out[f"{pref}_abs_dev_dow"] = (obs_vec - dm).astype(np.float32)
        out[f"{pref}_log1p_dev_dow"] = _safe_log1p_diff(obs_vec, dm).astype(np.float32)

        # Strictly historical short-vs-long trend indicators (both windows end at t-1)
        out[f"{pref}_short_vs_long_median_diff"] = (m7 - m28).astype(np.float32)
        out[f"{pref}_short_vs_long_log1p_trend"] = _safe_log1p_diff(m7, m28).astype(np.float32)

        # Per-active-pincode causal intensity median & deviation
        rate_col = f"{pref}_per_active_pincode"
        rate_mat = matrices[rate_col]
        rate_obs = pd.to_numeric(out[rate_col], errors="coerce").to_numpy(dtype=np.float64)
        rmed28, _, _ = _compute_causal_rolling_for_matrix(
            rate_mat, window_days=config.long_window_days, min_periods=config.min_obs_28d
        )
        rm28 = rmed28[row_u, row_t]
        out[f"{pref}_per_active_pincode_28d_median"] = rm28.astype(np.float32)
        out[f"{pref}_per_active_pincode_log1p_dev_28d"] = _safe_log1p_diff(rate_obs, rm28).astype(np.float32)

    # Causal baseline deviations for source-gated cross-category log-ratios
    for c_col in cross_cols:
        c_mat = matrices[c_col]
        c_obs = pd.to_numeric(out[c_col], errors="coerce").to_numpy(dtype=np.float64)
        cmed, cmad, _ = _compute_causal_rolling_for_matrix(
            c_mat, window_days=config.long_window_days, min_periods=config.min_obs_cross_28d
        )
        cm = cmed[row_u, row_t]
        cmd = cmad[row_u, row_t]
        out[f"{c_col}_28d_median"] = cm.astype(np.float32)
        out[f"{c_col}_28d_mad"] = cmd.astype(np.float32)
        out[f"{c_col}_dev_28d"] = (c_obs - cm).astype(np.float32)

    # District historical share causal baseline & deviations
    for share_col in share_cols:
        pref = share_col.split("_")[0]
        s_mat = matrices[share_col]
        s_obs = pd.to_numeric(out[share_col], errors="coerce").to_numpy(dtype=np.float64)
        smed, smad, _ = _compute_causal_rolling_for_matrix(
            s_mat, window_days=config.long_window_days, min_periods=config.min_obs_share_28d
        )
        sm = smed[row_u, row_t]
        smd = smad[row_u, row_t]
        out[f"{pref}_district_hist_share_28d_median"] = sm.astype(np.float32)
        out[f"{pref}_district_hist_share_28d_mad"] = smd.astype(np.float32)
        out[f"{pref}_district_share_rel_dev_28d"] = _safe_relative_deviation(s_obs, sm).astype(np.float32)
        out[f"{pref}_district_share_log1p_dev_28d"] = _safe_log1p_diff(s_obs, sm).astype(np.float32)

    del matrices
    gc.collect()
    return out


def get_causal_feature_names(*, include_district_shares: bool = True) -> tuple[str, ...]:
    """Return deterministic ordered list of derived Phase 6.2 causal features."""
    names: list[str] = ["day_of_week", "is_weekend", "any_source_missing"]
    for target in APPLICABLE_ANOMALY_TARGETS:
        p = TARGET_PREFIX_MAP[target]
        names.extend(
            [
                f"{p}_trailing_7d_median",
                f"{p}_trailing_14d_median",
                f"{p}_trailing_28d_median",
                f"{p}_trailing_14d_mad",
                f"{p}_trailing_28d_mad",
                f"{p}_trailing_7d_obs_count",
                f"{p}_trailing_14d_obs_count",
                f"{p}_trailing_28d_obs_count",
                f"{p}_hist_sufficiency_flag",
                f"{p}_dow_hist_median",
                f"{p}_dow_hist_mad",
                f"{p}_dow_hist_obs_count",
                f"{p}_abs_dev_28d",
                f"{p}_rel_dev_28d",
                f"{p}_log1p_dev_28d",
                f"{p}_abs_dev_dow",
                f"{p}_log1p_dev_dow",
                f"{p}_short_vs_long_median_diff",
                f"{p}_short_vs_long_log1p_trend",
                f"{p}_per_active_pincode",
                f"{p}_per_active_pincode_28d_median",
                f"{p}_per_active_pincode_log1p_dev_28d",
            ]
        )
    for c_col in ("cross_bio_to_demo_log_ratio", "cross_bio_to_enroll_log_ratio", "cross_demo_to_enroll_log_ratio"):
        names.extend([c_col, f"{c_col}_28d_median", f"{c_col}_28d_mad", f"{c_col}_dev_28d"])
    if include_district_shares:
        for target in APPLICABLE_ANOMALY_TARGETS:
            p = TARGET_PREFIX_MAP[target]
            names.extend(
                [
                    f"{p}_parent_state_val",
                    f"{p}_district_share_of_state",
                    f"{p}_district_hist_share_28d_median",
                    f"{p}_district_hist_share_28d_mad",
                    f"{p}_district_share_rel_dev_28d",
                    f"{p}_district_share_log1p_dev_28d",
                ]
            )
    return tuple(names)


def build_causal_anomaly_features(
    district_df: pd.DataFrame,
    state_df: pd.DataFrame,
    *,
    config: CausalFeatureConfig | None = None,
) -> CausalFeatureResult:
    """Build causal anomaly features separately for state and district grains without cross-grain mixing."""
    cfg = config or CausalFeatureConfig()
    if not district_df.empty and (district_df["date"] >= pd.Timestamp("2025-12-01")).any():
        raise DataPreparationError("December 2025 rows forbidden in Phase 6.2 feature builder.")
    if not state_df.empty and (state_df["date"] >= pd.Timestamp("2025-12-01")).any():
        raise DataPreparationError("December 2025 rows forbidden in Phase 6.2 state feature builder.")

    t0 = time.perf_counter()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    try:
        state_feat = _build_per_unit_causal_features(
            state_df,
            is_district=False,
            config=cfg,
            state_df_for_shares=None,
        )
        district_feat = _build_per_unit_causal_features(
            district_df,
            is_district=True,
            config=cfg,
            state_df_for_shares=state_df,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    elapsed_sec = time.perf_counter() - t0
    f_dist = get_causal_feature_names(include_district_shares=True)
    f_state = get_causal_feature_names(include_district_shares=False)

    metadata = {
        "district_rows": int(len(district_feat)),
        "district_cols": int(district_feat.shape[1]),
        "state_rows": int(len(state_feat)),
        "state_cols": int(state_feat.shape[1]),
        "feature_build_seconds": round(elapsed_sec, 4),
        "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
        "district_features_memory_mb": round(float(district_feat.memory_usage(deep=False).sum()) / (1024 * 1024), 2),
        "state_features_memory_mb": round(float(state_feat.memory_usage(deep=False).sum()) / (1024 * 1024), 2),
        "december_data_accessed": False,
        "rolling_reference_upper_bound": "t-1",
    }
    return CausalFeatureResult(
        district_features=district_feat,
        state_features=state_feat,
        feature_columns_district=f_dist,
        feature_columns_state=f_state,
        metadata=metadata,
    )
