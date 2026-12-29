"""Calendar variables and strictly leakage-free historical lag and rolling features."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_LAG_DAYS: tuple[int, ...] = (1, 7, 14)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (7, 14)
DEFAULT_TEMPORAL_TARGETS: tuple[str, ...] = ("total_enroll", "total_bio", "total_demo")


def add_calendar_temporal_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """Derive non-leaking calendar descriptors directly from date."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    out["day_of_week"] = dt.dt.dayofweek.astype(np.int8)
    out["day_name"] = dt.dt.day_name().astype(str)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(bool)
    out["month"] = dt.dt.month.astype(np.int8)
    out["quarter"] = dt.dt.quarter.astype(np.int8)
    out["day_of_month"] = dt.dt.day.astype(np.int8)
    out["is_month_start"] = dt.dt.is_month_start.astype(bool)
    out["is_month_end"] = dt.dt.is_month_end.astype(bool)
    return out


def add_temporal_features(
    df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("state", "district"),
    target_cols: tuple[str, ...] = DEFAULT_TEMPORAL_TARGETS,
    lags: tuple[int, ...] = DEFAULT_LAG_DAYS,
    windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    calendar_complete: bool = False,
) -> pd.DataFrame:
    """Compute strictly historical calendar-day lags and shifted rolling features per group.

    If calendar_complete is False, temporarily reindexes each group onto contiguous daily dates
    so lag_1/lag_7/rolling_7 always correspond to true calendar days rather than observed row offsets.
    """
    out = add_calendar_temporal_attributes(df)
    key_cols = [*group_cols, "date"]

    if calendar_complete:
        work = out.sort_values(key_cols).reset_index(drop=True)
    else:
        min_d = pd.Timestamp(out["date"].min())
        max_d = pd.Timestamp(out["date"].max())
        all_dates = pd.date_range(start=min_d, end=max_d, freq="D", name="date")
        if group_cols:
            groups = out[list(group_cols)].drop_duplicates().sort_values(list(group_cols))
            scaffold = (
                groups.assign(_k=1)
                .merge(pd.DataFrame({"date": all_dates, "_k": 1}), on="_k", how="inner")
                .drop(columns=["_k"])
            )
            work = scaffold.merge(
                out[key_cols + [c for c in target_cols if c in out.columns]],
                on=key_cols,
                how="left",
                validate="one_to_one",
            )
        else:
            work = pd.DataFrame({"date": all_dates}).merge(
                out[["date", *[c for c in target_cols if c in out.columns]]],
                on="date",
                how="left",
                validate="one_to_one",
            )
        work = work.sort_values(key_cols).reset_index(drop=True)

    new_feature_cols: list[str] = []
    group_list = list(group_cols)

    for col in target_cols:
        if col not in work.columns:
            continue

        work["_tmp_val"] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)
        if group_list:
            grp = work.groupby(group_list, sort=False)["_tmp_val"]
            for lag in lags:
                fname = f"{col}_lag_{lag}"
                work[fname] = grp.shift(lag).to_numpy(dtype=np.float64)
                new_feature_cols.append(fname)

            work["_tmp_s1"] = grp.shift(1).to_numpy(dtype=np.float64)
            s1_grp = work.groupby(group_list, sort=False)["_tmp_s1"]
            for w in windows:
                m_name = f"{col}_rolling_mean_{w}"
                s_name = f"{col}_rolling_std_{w}"
                work[m_name] = s1_grp.rolling(window=w, min_periods=w).mean().reset_index(
                    level=list(range(len(group_list))), drop=True
                )
                work[s_name] = s1_grp.rolling(window=w, min_periods=w).std().reset_index(
                    level=list(range(len(group_list))), drop=True
                )
                new_feature_cols.extend([m_name, s_name])
        else:
            for lag in lags:
                fname = f"{col}_lag_{lag}"
                work[fname] = work["_tmp_val"].shift(lag)
                new_feature_cols.append(fname)

            s1 = work["_tmp_val"].shift(1)
            for w in windows:
                m_name = f"{col}_rolling_mean_{w}"
                s_name = f"{col}_rolling_std_{w}"
                work[m_name] = s1.rolling(window=w, min_periods=w).mean()
                work[s_name] = s1.rolling(window=w, min_periods=w).std()
                new_feature_cols.extend([m_name, s_name])

    work.drop(columns=[c for c in ("_tmp_val", "_tmp_s1") if c in work.columns], inplace=True)

    if calendar_complete:
        return work

    merged = out.merge(
        work[[*key_cols, *new_feature_cols]],
        on=key_cols,
        how="left",
        validate="one_to_one",
    )
    return merged.sort_values(key_cols).reset_index(drop=True)
