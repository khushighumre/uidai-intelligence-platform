"""Tests for Phase 6.2 causal anomaly data preparation and feature engineering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import (
    CausalFeatureConfig,
    DataPreparationError,
    build_causal_anomaly_features,
    get_causal_feature_names,
    prepare_anomaly_datasets,
    prepare_district_anomaly_frame,
    prepare_state_anomaly_frame,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_elig_df(states: list[str], dist_pairs: list[tuple[str, str]]) -> pd.DataFrame:
    rows = [
        {
            "geography_level": "state",
            "geography_id": s,
            "cohort_eligible": True,
            "cohort_tier": "eligible_state_pooled",
            "cohort_exclusion_reason": None,
        }
        for s in states
    ]
    for s, d in dist_pairs:
        rows.append(
            {
                "geography_level": "district",
                "geography_id": f"{s} | {d}",
                "cohort_eligible": True,
                "cohort_tier": "sufficiently_observed",
                "cohort_exclusion_reason": None,
            }
        )
    return pd.DataFrame(rows)


def _synth_row(
    date: str,
    state: str,
    bio: float | None,
    demo: float | None,
    enroll: float | None,
    *,
    district: str | None = None,
    pins_bio: float = 10.0,
    pins_demo: float = 10.0,
    pins_enroll: float = 10.0,
) -> dict:
    row = {
        "date": pd.Timestamp(date),
        "state": state,
        "total_bio": np.nan if bio is None else float(bio),
        "total_demo": np.nan if demo is None else float(demo),
        "total_enroll": np.nan if enroll is None else float(enroll),
        "biometric_observed": bio is not None,
        "demographic_observed": demo is not None,
        "enrolment_observed": enroll is not None,
        "active_pincodes": float(max(pins_bio, pins_demo, pins_enroll)),
        "pincode_multi_state_count": 0,
    }
    if district is not None:
        row["district"] = district
        row["active_pincodes_bio"] = np.nan if bio is None else float(pins_bio)
        row["active_pincodes_demo"] = np.nan if demo is None else float(pins_demo)
        row["active_pincodes_enroll"] = np.nan if enroll is None else float(pins_enroll)
    return row


def test_rolling_window_and_current_observation_isolation() -> None:
    dates = pd.date_range("2025-10-01", periods=8, freq="D")
    vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 999999.0]
    d_rows = [_synth_row(d.strftime("%Y-%m-%d"), "StateA", v, v * 2.0, v, district="Dist1") for d, v in zip(dates, vals)]
    s_rows = [_synth_row(d.strftime("%Y-%m-%d"), "StateA", v * 2.0, v * 4.0, v * 2.0) for d, v in zip(dates, vals)]
    elig = _make_elig_df(["StateA"], [("StateA", "Dist1")])

    dist_a, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows), eligibility_df=elig)
    state_a, _ = prepare_state_anomaly_frame(pd.DataFrame(s_rows), eligibility_df=elig)
    res_a = build_causal_anomaly_features(dist_a, state_a)

    last = res_a.district_features.iloc[-1]
    assert last["bio_trailing_7d_obs_count"] == 7
    assert last["bio_trailing_7d_median"] == pytest.approx(40.0)
    assert last["bio_trailing_14d_obs_count"] == 7
    assert last["bio_trailing_14d_median"] == pytest.approx(40.0)
    assert last["bio_trailing_14d_mad"] == pytest.approx(20.0)
    assert last["bio_abs_dev_28d"] != 0.0  # t=28d threshold requires >=10 obs -> NaN
    assert np.isnan(last["bio_trailing_28d_median"])

    # Mutate current observation at t=7 (999999 -> 5): causal historical references MUST stay identical
    d_rows[-1]["total_bio"] = 5.0
    dist_b, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows), eligibility_df=elig)
    res_b = build_causal_anomaly_features(dist_b, state_a)
    last_b = res_b.district_features.iloc[-1]
    for col in (
        "bio_trailing_7d_median",
        "bio_trailing_14d_median",
        "bio_trailing_14d_mad",
        "bio_trailing_7d_obs_count",
        "bio_trailing_14d_obs_count",
    ):
        assert last[col] == pytest.approx(last_b[col], nan_ok=True)


def test_no_future_data_leakage_and_exact_mad() -> None:
    # 12 consecutive days starting Sep 10; test exact MAD at t=5 from prior 5 values [10,20,20,40,60]
    dates = pd.date_range("2025-09-10", periods=12, freq="D")
    vals = [10.0, 20.0, 20.0, 40.0, 60.0, 100.0, 50.0, 60.0, 70.0, 80.0, 90.0, 120.0]
    d_rows = [_synth_row(d.strftime("%Y-%m-%d"), "StateA", v, v, v, district="Dist1") for d, v in zip(dates, vals)]
    s_rows = [_synth_row(d.strftime("%Y-%m-%d"), "StateA", v * 2.0, v * 2.0, v * 2.0) for d, v in zip(dates, vals)]
    elig = _make_elig_df(["StateA"], [("StateA", "Dist1")])
    cfg = CausalFeatureConfig(min_obs_28d=5, min_obs_share_28d=5, min_obs_cross_28d=5)

    dist_base, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows[:8]), eligibility_df=elig)
    st_base, _ = prepare_state_anomaly_frame(pd.DataFrame(s_rows[:8]), eligibility_df=elig)
    res_base = build_causal_anomaly_features(dist_base, st_base, config=cfg)

    # Append extreme future values on days 8..11
    d_rows_mut = [dict(r) for r in d_rows]
    s_rows_mut = [dict(r) for r in s_rows]
    for k in range(8, 12):
        d_rows_mut[k]["total_bio"] = 9_000_000.0
        s_rows_mut[k]["total_bio"] = 9_000_000.0
    dist_fut, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows_mut), eligibility_df=elig)
    st_fut, _ = prepare_state_anomaly_frame(pd.DataFrame(s_rows_mut), eligibility_df=elig)
    res_fut = build_causal_anomaly_features(dist_fut, st_fut, config=cfg)

    pd.testing.assert_frame_equal(
        res_base.district_features,
        res_fut.district_features.iloc[:8].reset_index(drop=True),
    )

    # Exact MAD on [10, 20, 20, 40, 60] at row index 5 (median=20, |x-m|=[10,0,0,20,40] -> MAD=10)
    row5 = res_base.district_features.iloc[5]
    assert row5["bio_trailing_14d_median"] == pytest.approx(20.0)
    assert row5["bio_trailing_14d_mad"] == pytest.approx(10.0)
    assert row5["bio_trailing_28d_median"] == pytest.approx(20.0)
    assert row5["bio_trailing_28d_mad"] == pytest.approx(10.0)
    assert row5["bio_rel_dev_28d"] == pytest.approx((100.0 - 20.0) / 21.0, rel=1e-5)


def test_causal_weekday_grouping() -> None:
    # 21 days Sep 1 (Mon) -> Sep 21 (Sun): Mondays=100, Sundays=20, other days=50
    dates = pd.date_range("2025-09-01", periods=21, freq="D")
    d_rows, s_rows = [], []
    for d in dates:
        v = 100.0 if d.dayofweek == 0 else (20.0 if d.dayofweek == 6 else 50.0)
        d_rows.append(_synth_row(d.strftime("%Y-%m-%d"), "StateA", v, v, v, district="Dist1"))
        s_rows.append(_synth_row(d.strftime("%Y-%m-%d"), "StateA", v * 2.0, v * 2.0, v * 2.0))
    elig = _make_elig_df(["StateA"], [("StateA", "Dist1")])

    dist_df, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows), eligibility_df=elig)
    state_df, _ = prepare_state_anomaly_frame(pd.DataFrame(s_rows), eligibility_df=elig)
    res = build_causal_anomaly_features(dist_df, state_df).district_features

    # First Monday (idx 0): 0 prior Mondays -> NaN; 2nd Monday (idx 7): 1 < 2 -> NaN; 3rd Monday (idx 14): 2 -> 100.0
    assert res.iloc[0]["bio_dow_hist_obs_count"] == 0 and np.isnan(res.iloc[0]["bio_dow_hist_median"])
    assert res.iloc[7]["bio_dow_hist_obs_count"] == 1 and np.isnan(res.iloc[7]["bio_dow_hist_median"])
    assert res.iloc[14]["bio_dow_hist_obs_count"] == 2
    assert res.iloc[14]["bio_dow_hist_median"] == pytest.approx(100.0)
    assert res.iloc[14]["bio_dow_hist_mad"] == pytest.approx(0.0)

    # 3rd Sunday (idx 20): 2 prior Sundays -> 20.0
    assert res.iloc[20]["bio_dow_hist_obs_count"] == 2
    assert res.iloc[20]["bio_dow_hist_median"] == pytest.approx(20.0)


def test_missing_source_handling_genuine_zero_preservation_and_gaps() -> None:
    # Genuine zero in total_bio + unobserved enrolment + 10-day calendar gap
    d_rows = [
        _synth_row("2025-09-01", "StateA", 0.0, 10.0, 5.0, district="Dist1"),
        _synth_row("2025-09-02", "StateA", 0.0, 12.0, None, district="Dist1"),  # partial source: enroll unobserved
        _synth_row("2025-09-03", "StateA", 0.0, 14.0, 6.0, district="Dist1"),
        _synth_row("2025-09-04", "StateA", 5.0, 16.0, None, district="Dist1"),
        # 12-day gap -> next row is Sep 17 (7d window [Sep 10..Sep 16] has 0 obs; 14d [Sep 3..Sep 16] has 2 obs!)
        _synth_row("2025-09-17", "StateA", 20.0, 20.0, 10.0, district="Dist1"),
    ]
    s_rows = [
        _synth_row("2025-09-01", "StateA", 0.0, 10.0, 5.0),
        _synth_row("2025-09-02", "StateA", 0.0, 12.0, None),
        _synth_row("2025-09-03", "StateA", 0.0, 14.0, 6.0),
        _synth_row("2025-09-04", "StateA", 5.0, 16.0, None),
        _synth_row("2025-09-17", "StateA", 20.0, 20.0, 10.0),
    ]
    elig = _make_elig_df(["StateA"], [("StateA", "Dist1")])
    dist_df, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows), eligibility_df=elig)
    state_df, _ = prepare_state_anomaly_frame(pd.DataFrame(s_rows), eligibility_df=elig)
    res = build_causal_anomaly_features(
        dist_df,
        state_df,
        config=CausalFeatureConfig(min_obs_7d=2, min_obs_14d=2, min_obs_28d=2),
    ).district_features

    # Unobserved enrolment rows keep cross_bio_to_enroll_log_ratio strictly NaN
    assert np.isnan(res.loc[1, "total_enroll"])
    assert np.isnan(res.loc[1, "cross_bio_to_enroll_log_ratio"])
    assert np.isnan(res.loc[1, "enroll_per_active_pincode"])

    # Genuine zeros preserved and safe relative deviation works cleanly on zero baseline
    assert float(res.loc[0, "total_bio"]) == 0.0
    assert float(res.loc[3, "bio_trailing_7d_median"]) == pytest.approx(0.0)
    assert float(res.loc[3, "bio_rel_dev_28d"]) == pytest.approx(5.0)

    # Gap isolation on Sep 17: 0 obs in [Sep 10..Sep 16], 2 obs in [Sep 3..Sep 16]
    sep17 = res.loc[res["date"] == pd.Timestamp("2025-09-17")].iloc[0]
    assert sep17["bio_trailing_7d_obs_count"] == 0
    assert np.isnan(sep17["bio_trailing_7d_median"])
    assert sep17["bio_trailing_14d_obs_count"] == 2
    assert float(sep17["bio_trailing_14d_median"]) == pytest.approx(2.5)  # median([0.0, 5.0])

    # Unobserved row containing numeric 0 instead of NaN must fail cleanly
    bad_rows = [_synth_row("2025-09-01", "StateA", 0.0, 10.0, 5.0, district="Dist1")]
    bad_rows[0]["enrolment_observed"] = False
    with pytest.raises(DataPreparationError, match="Missingness integrity violated"):
        prepare_district_anomaly_frame(pd.DataFrame(bad_rows), eligibility_df=elig)


def test_district_state_isolation_and_parent_state_shares() -> None:
    dates = pd.date_range("2025-10-01", periods=6, freq="D")
    d_rows, s_rows = [], []
    for d in dates:
        ds = d.strftime("%Y-%m-%d")
        d_rows.append(_synth_row(ds, "StateA", 30.0, 60.0, 10.0, district="DistA1", pins_bio=5.0))
        d_rows.append(_synth_row(ds, "StateA", 70.0, 40.0, 10.0, district="DistA2", pins_bio=10.0))
        d_rows.append(_synth_row(ds, "StateB", 500.0, 500.0, 100.0, district="DistB1", pins_bio=20.0))
        s_rows.append(_synth_row(ds, "StateA", 100.0, 100.0, 20.0))
        s_rows.append(_synth_row(ds, "StateB", 500.0, 500.0, 100.0))
    elig = _make_elig_df(["StateA", "StateB"], [("StateA", "DistA1"), ("StateA", "DistA2"), ("StateB", "DistB1")])

    dist_df, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows), eligibility_df=elig)
    state_df, _ = prepare_state_anomaly_frame(pd.DataFrame(s_rows), eligibility_df=elig)
    res = build_causal_anomaly_features(
        dist_df,
        state_df,
        config=CausalFeatureConfig(min_obs_share_28d=3, min_obs_28d=3),
    )

    a1 = res.district_features[res.district_features["geography_id"] == "StateA | DistA1"].iloc[-1]
    assert float(a1["bio_parent_state_val"]) == pytest.approx(100.0)
    assert float(a1["bio_district_share_of_state"]) == pytest.approx(0.30)
    assert float(a1["bio_district_hist_share_28d_median"]) == pytest.approx(0.30)
    assert float(a1["bio_per_active_pincode"]) == pytest.approx(6.0)
    # State frame remains strictly isolated (no district share columns injected)
    assert "bio_district_share_of_state" not in res.state_features.columns


def test_december_july_and_forbidden_columns_blocked() -> None:
    elig = _make_elig_df(["StateA"], [("StateA", "Dist1")])
    dec_row = pd.DataFrame([_synth_row("2025-12-01", "StateA", 10.0, 10.0, 10.0, district="Dist1")])
    with pytest.raises(DataPreparationError, match="December"):
        prepare_district_anomaly_frame(dec_row, eligibility_df=elig)

    jul_row = pd.DataFrame([_synth_row("2025-07-01", "StateA", 10.0, 10.0, 10.0, district="Dist1")])
    with pytest.raises(DataPreparationError, match="outside approved window"):
        prepare_district_anomaly_frame(jul_row, eligibility_df=elig)

    with pytest.raises(DataPreparationError, match="July-to-September"):
        prepare_district_anomaly_frame(jul_row, eligibility_df=elig, start_date="2025-07-01")

    leaky_row = pd.DataFrame([_synth_row("2025-10-01", "StateA", 10.0, 10.0, 10.0, district="Dist1")])
    leaky_row["district_reporting_days"] = 99
    with pytest.raises(DataPreparationError, match="Leaky full-period"):
        prepare_district_anomaly_frame(leaky_row, eligibility_df=elig)


def test_real_sep_nov_pipeline_memory_determinism_and_zero_december() -> None:
    prep1 = prepare_anomaly_datasets(project_root=PROJECT_ROOT)
    prep2 = prepare_anomaly_datasets(project_root=PROJECT_ROOT)

    assert prep1.metadata["december_data_accessed"] is False
    assert prep1.district_df["date"].max() <= pd.Timestamp("2025-11-30")
    assert prep1.state_df["date"].max() <= pd.Timestamp("2025-11-30")
    assert prep1.cohort_summary["district"]["eligible_tier1_districts_present"] == 759
    assert prep1.cohort_summary["district"]["excluded_districts_present"] == 44
    assert prep1.cohort_summary["district"]["unique_districts_dev"] == 803
    assert prep1.cohort_summary["state"]["unique_states_present"] == 36
    assert prep1.metadata["peak_traced_mb"] < 250.0

    feat1 = build_causal_anomaly_features(prep1.district_df, prep1.state_df)
    feat2 = build_causal_anomaly_features(prep2.district_df, prep2.state_df)

    assert feat1.metadata["december_data_accessed"] is False
    assert feat1.metadata["rolling_reference_upper_bound"] == "t-1"
    assert feat1.metadata["peak_traced_mb"] < 250.0
    assert set(get_causal_feature_names(include_district_shares=True)).issubset(feat1.district_features.columns)
    assert set(get_causal_feature_names(include_district_shares=False)).issubset(feat1.state_features.columns)

    pd.testing.assert_frame_equal(feat1.district_features, feat2.district_features)
    pd.testing.assert_frame_equal(feat1.state_features, feat2.state_features)
