"""Complete daily calendar scaffold preserving observation vs. absent reporting."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("uidai.phase3.calendar")


def build_district_calendar_scaffold(
    district_daily: pd.DataFrame,
    min_date: pd.Timestamp | None = None,
    max_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Create a complete (date, state, district) daily calendar without zero-imputing absent days."""
    if district_daily.empty:
        raise ValueError("Cannot build calendar scaffold from empty district_daily DataFrame")

    start = pd.Timestamp(min_date if min_date is not None else district_daily["date"].min())
    end = pd.Timestamp(max_date if max_date is not None else district_daily["date"].max())
    all_dates = pd.date_range(start=start, end=end, freq="D", name="date")

    districts = (
        district_daily[["state", "district"]]
        .drop_duplicates()
        .sort_values(["state", "district"])
        .reset_index(drop=True)
    )

    # Cartesian product of observed districts x full calendar date range
    scaffold = (
        districts.assign(_key=1)
        .merge(pd.DataFrame({"date": all_dates, "_key": 1}), on="_key", how="inner")
        .drop(columns=["_key"])
    )
    scaffold = scaffold[["date", "state", "district"]]

    calendar_df = scaffold.merge(
        district_daily,
        on=["date", "state", "district"],
        how="left",
        validate="one_to_one",
    )

    for flag in ("biometric_observed", "demographic_observed", "enrolment_observed", "all_sources_observed"):
        if flag in calendar_df.columns:
            calendar_df[flag] = calendar_df[flag].eq(True)

    calendar_df["any_source_observed"] = (
        calendar_df["biometric_observed"]
        | calendar_df["demographic_observed"]
        | calendar_df["enrolment_observed"]
    )
    if "observed_source_count" in calendar_df.columns:
        calendar_df["observed_source_count"] = calendar_df["observed_source_count"].fillna(0).astype(np.int8)

    calendar_df = calendar_df.sort_values(["state", "district", "date"]).reset_index(drop=True)
    LOGGER.info(
        "Built calendar scaffold: %d districts x %d days = %d rows (%d observed)",
        len(districts),
        len(all_dates),
        len(calendar_df),
        int(calendar_df["any_source_observed"].sum()),
    )
    return calendar_df
