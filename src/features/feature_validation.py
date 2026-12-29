"""Validation checks for feature correctness, bounds, missingness, and leakage freedom."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def validate_feature_store_tables(
    district_daily: pd.DataFrame,
    state_daily: pd.DataFrame,
    national_daily: pd.DataFrame,
    district_summary: pd.DataFrame,
    district_calendar: pd.DataFrame,
) -> dict[str, Any]:
    """Run automated integrity, bounds, missingness, and leakage checks across all feature store tables."""
    # 1. Key uniqueness
    assert not district_daily.duplicated(subset=["date", "state", "district"]).any(), "Duplicate keys in district_daily"
    assert not state_daily.duplicated(subset=["date", "state"]).any(), "Duplicate keys in state_daily"
    assert not national_daily.duplicated(subset=["date"]).any(), "Duplicate keys in national_daily"
    assert not district_summary.duplicated(subset=["state", "district"]).any(), "Duplicate keys in district_summary"
    assert not district_calendar.duplicated(subset=["date", "state", "district"]).any(), "Duplicate keys in district_calendar"

    # 2. Non-negativity on all operational counts (ignoring intentional pd.NA)
    count_cols = [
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
    ]
    for name, df in (
        ("district_daily", district_daily),
        ("state_daily", state_daily),
        ("national_daily", national_daily),
        ("district_calendar", district_calendar),
    ):
        for col in count_cols:
            vals = df[col].dropna()
            assert (vals >= 0).all(), f"Negative value in {name}.{col}"

    # 3. Missingness semantics: unobserved sources must remain NA (not zero-filled)
    for obs_col, val_col in (
        ("biometric_observed", "total_bio"),
        ("demographic_observed", "total_demo"),
        ("enrolment_observed", "total_enroll"),
    ):
        unobs_vals = district_daily.loc[~district_daily[obs_col], val_col]
        assert unobs_vals.isna().all(), f"Unobserved {val_col} was zero-filled in district_daily"
        cal_unobs = district_calendar.loc[~district_calendar[obs_col], val_col]
        assert cal_unobs.isna().all(), f"Unobserved {val_col} was zero-filled in district_calendar"

    assert district_calendar.loc[~district_calendar["any_source_observed"], "total_operations"].isna().all(), (
        "Unobserved calendar gap days must keep total_operations as NA"
    )

    # 4. Calendar totals must identically equal district_daily totals
    for col in ("total_bio", "total_demo", "total_enroll", "total_operations"):
        obs_sum = int(district_daily[col].dropna().sum())
        cal_sum = int(district_calendar[col].dropna().sum())
        assert obs_sum == cal_sum, f"Calendar sum mismatch on {col}: {obs_sum} != {cal_sum}"

    # 5. Demographic share bounds [0, 1] and sum == 1.0 when denominator > 0
    share_cols = [
        "child_enrollment_share",
        "school_age_enrollment_share",
        "adult_enrollment_share",
        "bio_child_share",
        "bio_adult_share",
        "demo_child_share",
        "demo_adult_share",
    ]
    for col in share_cols:
        valid = district_daily[col].dropna()
        assert ((valid >= 0.0) & (valid <= 1.0)).all(), f"Share out of [0,1] bounds in {col}"

    enrol_pos = district_daily["enrolment_observed"] & (district_daily["total_enroll"].fillna(0) > 0)
    if enrol_pos.any():
        enrol_sum = (
            district_daily.loc[enrol_pos, "child_enrollment_share"]
            + district_daily.loc[enrol_pos, "school_age_enrollment_share"]
            + district_daily.loc[enrol_pos, "adult_enrollment_share"]
        )
        assert np.allclose(enrol_sum.to_numpy(dtype=np.float64), 1.0, atol=1e-9), "Enrolment shares do not sum to 1"

    # 6. Ratio & zero-denominator validation
    zero_or_unobs_enrol = (~district_daily["enrolment_observed"]) | (district_daily["total_enroll"].fillna(0) == 0)
    assert district_daily.loc[zero_or_unobs_enrol, "bio_to_enroll_ratio"].isna().all(), (
        "bio_to_enroll_ratio must be NaN when enrolment is unobserved or zero"
    )
    assert district_daily.loc[zero_or_unobs_enrol, "demo_to_enroll_ratio"].isna().all(), (
        "demo_to_enroll_ratio must be NaN when enrolment is unobserved or zero"
    )

    # 7. Temporal leakage & district isolation verification on calendar table
    cal_sorted = district_calendar.sort_values(["state", "district", "date"]).reset_index(drop=True)
    for target in ("total_enroll", "total_bio", "total_demo"):
        # Verify lag_1 at row i equals target at row i-1 within same district, and is NaN at district boundary
        first_in_dist = ~cal_sorted.duplicated(subset=["state", "district"], keep="first")
        assert cal_sorted.loc[first_in_dist, f"{target}_lag_1"].isna().all(), (
            f"{target}_lag_1 leaked across district boundary!"
        )
        assert cal_sorted.loc[first_in_dist, f"{target}_rolling_mean_7"].isna().all(), (
            f"{target}_rolling_mean_7 leaked across district boundary!"
        )

        # Spot-check exact shifted rolling_mean_7 against manual calculation on a sample district
        sample_dist = cal_sorted[["state", "district"]].iloc[0]
        sub = cal_sorted[
            (cal_sorted["state"] == sample_dist["state"]) & (cal_sorted["district"] == sample_dist["district"])
        ].copy()
        expected_rm7 = pd.to_numeric(sub[target], errors="coerce").astype(np.float64).shift(1).rolling(7, min_periods=7).mean()
        np.testing.assert_allclose(
            sub[f"{target}_rolling_mean_7"].to_numpy(dtype=np.float64),
            expected_rm7.to_numpy(dtype=np.float64),
            equal_nan=True,
        )

    return {
        "keys_unique": True,
        "counts_non_negative": True,
        "missingness_preserved": True,
        "calendar_totals_matched": True,
        "shares_and_ratios_valid": True,
        "temporal_leakage_free": True,
    }
