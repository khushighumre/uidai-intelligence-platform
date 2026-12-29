"""Origin-aware historical feature engineering for leakage-safe forecasting.

All lagged and rolling features are computed strictly up to and including forecast
origin date t (never using observations after t, and never zero-filling missing dates).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ORIGIN_FEATURE_COLUMNS: tuple[str, ...] = (
    "hist_at_t",
    "hist_at_t_minus_1",
    "hist_at_t_minus_7",
    "hist_at_t_minus_14",
    "trailing_7d_mean",
    "trailing_7d_median",
    "trailing_7d_std",
    "trailing_7d_obs_count",
    "trailing_14d_mean",
    "trailing_14d_median",
    "trailing_14d_obs_count",
    "trailing_30d_obs_count",
    "last_obs_value",
    "days_since_last_obs",
    "origin_day_of_week",
    "origin_month",
    "origin_is_weekend",
)

TARGET_CALENDAR_COLUMNS: tuple[str, ...] = (
    "target_day_of_week",
    "target_month",
    "target_is_weekend",
)


def build_origin_features(
    calendar_panel: pd.DataFrame,
    date_col: str = "forecast_origin_date",
    value_col: str = "obs_at_origin",
    group_cols: tuple[str, ...] = ("geography_level", "geography_id", "target_name"),
) -> pd.DataFrame:
    """Compute strictly backward-looking features from a complete contiguous daily panel.

    Expects `calendar_panel` to contain one row per calendar day within each group,
    with missing dates preserved as NaN in `value_col`. Returns a DataFrame sorted by
    `[*group_cols, date_col]` containing all ORIGIN_FEATURE_COLUMNS.
    """
    work = calendar_panel.copy()
    work[date_col] = pd.to_datetime(work[date_col])
    sort_cols = [*group_cols, date_col]
    work = work.sort_values(sort_cols).reset_index(drop=True)

    # Validate contiguous daily spacing inside every group so rolling/shift(k) == k calendar days
    if len(work) > 1:
        dt_diffs = work.groupby(list(group_cols), sort=False)[date_col].diff().dt.days.dropna()
        if not dt_diffs.empty and not (dt_diffs == 1).all():
            raise ValueError(
                "calendar_panel must contain contiguous daily calendar rows with step=1 day inside each group."
            )

    y = pd.to_numeric(work[value_col], errors="coerce").astype(np.float64)
    work["_y"] = y
    grp_list = list(group_cols)
    grp = work.groupby(grp_list, sort=False)["_y"]

    # Point lags anchored strictly at origin t
    work["hist_at_t"] = y.to_numpy(dtype=np.float64)
    work["hist_at_t_minus_1"] = grp.shift(1).to_numpy(dtype=np.float64)
    work["hist_at_t_minus_7"] = grp.shift(7).to_numpy(dtype=np.float64)
    work["hist_at_t_minus_14"] = grp.shift(14).to_numpy(dtype=np.float64)

    # Trailing rolling windows ending at origin t (includes t, excludes > t)
    def _roll(w: int, min_p: int, func: str) -> np.ndarray:
        r_obj = grp.rolling(window=w, min_periods=min_p)
        res = getattr(r_obj, func)()
        return res.reset_index(level=list(range(len(grp_list))), drop=True).to_numpy(dtype=np.float64)

    work["trailing_7d_mean"] = _roll(7, 1, "mean")
    work["trailing_7d_median"] = _roll(7, 1, "median")
    work["trailing_7d_std"] = _roll(7, 2, "std")
    work["trailing_7d_obs_count"] = _roll(7, 1, "count")

    work["trailing_14d_mean"] = _roll(14, 1, "mean")
    work["trailing_14d_median"] = _roll(14, 1, "median")
    work["trailing_14d_obs_count"] = _roll(14, 1, "count")

    # Used directly for per-origin 14-day history gate in [t-29, t]
    work["trailing_30d_obs_count"] = _roll(30, 1, "count")

    # Strictly causal last non-missing observation at or before t
    work["last_obs_value"] = grp.ffill().to_numpy(dtype=np.float64)
    work["_last_obs_date"] = work[date_col].where(y.notna())
    work["_last_obs_date"] = work.groupby(grp_list, sort=False)["_last_obs_date"].ffill()
    work["days_since_last_obs"] = (work[date_col] - work["_last_obs_date"]).dt.days.astype(np.float64)

    # Deterministic origin calendar descriptors
    work["origin_day_of_week"] = work[date_col].dt.dayofweek.astype(np.int8)
    work["origin_month"] = work[date_col].dt.month.astype(np.int8)
    work["origin_is_weekend"] = (work["origin_day_of_week"] >= 5).astype(bool)

    work.drop(columns=["_y", "_last_obs_date"], inplace=True)
    return work


def add_target_date_calendar_features(df: pd.DataFrame, target_date_col: str = "target_date") -> pd.DataFrame:
    """Attach deterministic calendar attributes for target_date (known at forecast origin t)."""
    out = df.copy()
    td = pd.to_datetime(out[target_date_col])
    out["target_day_of_week"] = td.dt.dayofweek.astype(np.int8)
    out["target_month"] = td.dt.month.astype(np.int8)
    out["target_is_weekend"] = (out["target_day_of_week"] >= 5).astype(bool)
    return out
