"""Tests for Phase 6.3 causal statistical anomaly detectors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import (
    DETECTOR_OUTPUT_COLUMNS,
    CausalFeatureConfig,
    CUSUMConfig,
    DataPreparationError,
    RollingMADConfig,
    TwoWindowShiftConfig,
    WeekdayMADConfig,
    build_causal_anomaly_features,
    prepare_anomaly_datasets,
    prepare_district_anomaly_frame,
    prepare_state_anomaly_frame,
    run_statistical_detectors,
    score_cusum_persistent_shift,
    score_rolling_median_mad,
    score_two_window_median_shift,
    score_weekday_stratified_mad,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_elig(states: list[str], dist_pairs: list[tuple[str, str]]) -> pd.DataFrame:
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


def _synth_panel(
    dates: pd.DatetimeIndex,
    bio_vals: list[float | None],
    demo_vals: list[float | None] | None = None,
    enroll_vals: list[float | None] | None = None,
    *,
    state: str = "StateA",
    district: str = "Dist1",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    demo_v = bio_vals if demo_vals is None else demo_vals
    enroll_v = bio_vals if enroll_vals is None else enroll_vals
    d_rows, s_rows = [], []
    for d, b, dm, en in zip(dates, bio_vals, demo_v, enroll_v):
        d_rows.append(
            {
                "date": d,
                "state": state,
                "district": district,
                "total_bio": np.nan if b is None else float(b),
                "total_demo": np.nan if dm is None else float(dm),
                "total_enroll": np.nan if en is None else float(en),
                "biometric_observed": b is not None,
                "demographic_observed": dm is not None,
                "enrolment_observed": en is not None,
                "active_pincodes": 10.0,
                "active_pincodes_bio": np.nan if b is None else 10.0,
                "active_pincodes_demo": np.nan if dm is None else 10.0,
                "active_pincodes_enroll": np.nan if en is None else 10.0,
                "pincode_multi_state_count": 0,
            }
        )
        s_rows.append(
            {
                "date": d,
                "state": state,
                "total_bio": np.nan if b is None else float(b) * 2.0,
                "total_demo": np.nan if dm is None else float(dm) * 2.0,
                "total_enroll": np.nan if en is None else float(en) * 2.0,
                "biometric_observed": b is not None,
                "demographic_observed": dm is not None,
                "enrolment_observed": en is not None,
                "active_pincodes": 20.0,
                "pincode_multi_state_count": 0,
            }
        )
    elig = _make_elig([state], [(state, district)])
    dist_p, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows), eligibility_df=elig)
    st_p, _ = prepare_state_anomaly_frame(pd.DataFrame(s_rows), eligibility_df=elig)
    return dist_p, st_p


def test_rolling_mad_normal_hand_calculated_spike_drop_and_extreme() -> None:
    # 10-day baseline repeating [80, 90, 100, 110, 120, 80, 90, 100, 110, 120] -> median=100, MAD=10 exact!
    base = [80.0, 90.0, 100.0, 110.0, 120.0] * 2
    vals = [*base, 105.0, 200.0, 0.0, 1.0e8]
    dates = pd.date_range("2025-10-01", periods=len(vals), freq="D")
    dist_p, st_p = _synth_panel(dates, vals)
    feats = build_causal_anomaly_features(dist_p, st_p, config=CausalFeatureConfig(min_obs_28d=10)).district_features

    # Normal day (idx 10, val=105): MZ = 0.6745 * (105 - 100) / 10 = +0.33725 -> NONE
    res_raw = score_rolling_median_mad(feats, "total_bio", config=RollingMADConfig(scale="raw"))
    assert tuple(res_raw.columns) == DETECTOR_OUTPUT_COLUMNS

    r_norm = res_raw.iloc[10]
    assert (r_norm["scorability_status"], r_norm["anomaly_direction"], r_norm["unscorable_reason"]) == ("SCORABLE", "NONE", None)
    assert r_norm["historical_reference_value"] == pytest.approx(100.0)
    assert r_norm["deviation"] == pytest.approx(5.0)
    assert r_norm["signed_anomaly_score"] == pytest.approx(0.6745 * 5.0 / 10.0, rel=1e-5)

    # Positive spike (idx 11, val=200) -> HIGH
    r_hi = res_raw.iloc[11]
    assert r_hi["anomaly_direction"] == "HIGH"
    assert r_hi["signed_anomaly_score"] > 3.5

    # Large negative drop to 0.0 evaluated in log1p space (idx 12, val=0.0) -> LOW
    res_log = score_rolling_median_mad(feats, "total_bio", config=RollingMADConfig(scale="log1p"))
    r_drop = res_log.iloc[12]
    assert r_drop["anomaly_direction"] == "LOW"
    assert r_drop["signed_anomaly_score"] < -3.5

    # Extreme large finite count (1e8 at idx 13) scored safely without overflow/inf
    r_ext = res_raw.iloc[13]
    assert r_ext["scorability_status"] == "SCORABLE"
    assert r_ext["anomaly_direction"] == "HIGH"
    assert np.isfinite(r_ext["signed_anomaly_score"])


def test_zero_mad_all_zero_missing_source_and_insufficient_history() -> None:
    # 12 constant-100 baseline days + jump to 250 + missing source + all-zero history window
    vals_const = [100.0] * 10 + [100.0, 250.0, None]
    dates_const = pd.date_range("2025-10-01", periods=len(vals_const), freq="D")
    d1, s1 = _synth_panel(dates_const, vals_const)
    f1 = build_causal_anomaly_features(d1, s1, config=CausalFeatureConfig(min_obs_28d=10)).district_features
    out1 = score_rolling_median_mad(f1, "total_bio")

    # Insufficient 28d history (< 10 obs)
    assert (out1.iloc[4]["scorability_status"], out1.iloc[4]["unscorable_reason"]) == (
        "NOT_SCORABLE",
        "INSUFFICIENT_HISTORICAL_OBSERVATIONS",
    )
    # Zero MAD with 0 deviation AND Zero MAD with nonzero deviation (100 -> 250) never divide by 0 or fabricate score
    for idx in (10, 11):
        row = out1.iloc[idx]
        assert (row["scorability_status"], row["anomaly_direction"], row["unscorable_reason"]) == (
            "NOT_SCORABLE",
            "NOT_SCORABLE",
            "ZERO_HISTORICAL_MAD",
        )
        assert np.isnan(row["signed_anomaly_score"])
    assert out1.iloc[11]["deviation"] == pytest.approx(150.0)

    # Missing source flag -> SOURCE_UNOBSERVED
    assert (out1.iloc[12]["scorability_status"], out1.iloc[12]["unscorable_reason"]) == (
        "NOT_SCORABLE",
        "SOURCE_UNOBSERVED",
    )

    # All-zero historical window [0]*10 -> 0 and -> 50 both NOT_SCORABLE without score fabrication
    vals_zero = [0.0] * 10 + [0.0, 50.0]
    dates_zero = pd.date_range("2025-10-01", periods=len(vals_zero), freq="D")
    d2, s2 = _synth_panel(dates_zero, vals_zero)
    f2 = build_causal_anomaly_features(d2, s2, config=CausalFeatureConfig(min_obs_28d=10)).district_features
    out2 = score_rolling_median_mad(f2, "total_bio")
    assert out2.iloc[10]["unscorable_reason"] == "ZERO_HISTORICAL_MAD_ALL_ZERO_WINDOW"
    assert out2.iloc[10]["deviation"] == pytest.approx(0.0)
    assert np.isnan(out2.iloc[10]["signed_anomaly_score"])
    assert out2.iloc[11]["unscorable_reason"] == "ZERO_HISTORICAL_MAD_ALL_ZERO_WINDOW"
    assert out2.iloc[11]["deviation"] == pytest.approx(50.0)
    assert np.isnan(out2.iloc[11]["signed_anomaly_score"])


def test_weekday_stratified_sunday_dips_and_normal_weekday_variation() -> None:
    # 6 weeks Sep 1 (Mon) .. Oct 12 (Sun): Weekdays ~[970..1030] varying monotonically by week, Sundays ~[85..115],
    # final Sunday Oct 12 = 950 (unusual weekend spike relative to prior Sundays -> HIGH!)
    dates = pd.date_range("2025-09-01", "2025-10-12", freq="D")
    vals = []
    for i, d in enumerate(dates):
        week_idx = i // 7
        if d == pd.Timestamp("2025-10-12"):
            vals.append(950.0)
        elif d.dayofweek == 6:
            vals.append(85.0 + 10.0 * (week_idx % 4))  # 85, 95, 105, 115 -> MAD > 0 cleanly
        else:
            vals.append(970.0 + 20.0 * (week_idx % 4))  # 970, 990, 1010, 1030 -> MAD > 0 cleanly

    d_p, s_p = _synth_panel(dates, vals, demo_vals=vals)
    feats = build_causal_anomaly_features(d_p, s_p).district_features
    out_dow = score_weekday_stratified_mad(feats, "total_demo", config=WeekdayMADConfig(scale="raw"))

    # Normal Sunday Oct 5 (val ~100 vs prior Sundays med=100): NONE, not LOW!
    sun_norm = out_dow.loc[out_dow["observation_date"] == pd.Timestamp("2025-10-05")].iloc[0]
    assert (sun_norm["scorability_status"], sun_norm["anomaly_direction"]) == ("SCORABLE", "NONE")

    # Normal Monday Oct 6: NONE
    mon_norm = out_dow.loc[out_dow["observation_date"] == pd.Timestamp("2025-10-06")].iloc[0]
    assert (mon_norm["scorability_status"], mon_norm["anomaly_direction"]) == ("SCORABLE", "NONE")

    # Unusual Sunday Oct 12 (950 vs prior Sunday baseline ~100) -> HIGH
    sun_spike = out_dow.loc[out_dow["observation_date"] == pd.Timestamp("2025-10-12")].iloc[0]
    assert (sun_spike["scorability_status"], sun_spike["anomaly_direction"]) == ("SCORABLE", "HIGH")


def test_cusum_isolated_spike_vs_persistent_shift_and_gap_reset() -> None:
    # 15 baseline days cycling [94, 97, 100, 103, 106] -> median=100, MAD=3 -> log1p MAD > 0 cleanly
    # Scenario A: 1 moderate isolated spike (~+3 sigma, val=114) followed by normal days -> stays < h=4.0 and decays to 0
    base = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0] * 3
    iso_vals = [*base, 135.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    dates_iso = pd.date_range("2025-10-01", periods=len(iso_vals), freq="D")
    d_iso, s_iso = _synth_panel(dates_iso, iso_vals)
    f_iso = build_causal_anomaly_features(d_iso, s_iso).district_features
    out_iso = score_cusum_persistent_shift(f_iso, "total_bio", config=CUSUMConfig(allowance_k=0.5, decision_h=4.0))
    assert 0.0 < out_iso.iloc[21]["signed_anomaly_score"] < 4.0
    assert out_iso.iloc[-1]["signed_anomaly_score"] == pytest.approx(0.0)
    assert (out_iso["anomaly_direction"] != "HIGH").all()

    # Scenario B: gradual persistent ~+2.2 sigma shift (individual days stay < RollingMAD 3.5 threshold 151.89!)
    base_b = [90.0, 100.0, 110.0] * 6
    shift_vals = [*base_b, 135.0, 138.0, 140.0, 142.0, 144.0, 146.0]
    dates_b = pd.date_range("2025-10-01", periods=len(shift_vals), freq="D")
    d_b, s_b = _synth_panel(dates_b, shift_vals)
    f_b = build_causal_anomaly_features(d_b, s_b).district_features
    rm_b = score_rolling_median_mad(f_b, "total_bio")
    cu_b = score_cusum_persistent_shift(f_b, "total_bio", config=CUSUMConfig(allowance_k=0.5, decision_h=4.0))
    assert (rm_b.iloc[18:]["anomaly_direction"] == "NONE").all()
    assert (cu_b.iloc[20:]["anomaly_direction"] == "HIGH").any()

    # Scenario C: >=4 day gap resets CUSUM accumulator back to fresh state (ignoring prior accumulated drift)
    dates_gap = list(pd.date_range("2025-10-01", periods=21, freq="D")) + [
        pd.Timestamp("2025-10-27"),  # 6-day gap from Oct 21 -> reset_gap_days=4 triggers complete reset
        pd.Timestamp("2025-10-28"),
    ]
    vals_gap = [*base_b, 135.0, 138.0, 140.0, 115.0, 100.0]
    d_g, s_g = _synth_panel(pd.DatetimeIndex(dates_gap), vals_gap)
    f_g = build_causal_anomaly_features(d_g, s_g).district_features
    cu_g = score_cusum_persistent_shift(f_g, "total_bio", config=CUSUMConfig(allowance_k=0.5, decision_h=4.0, reset_gap_days=4))
    post_gap_row = cu_g.loc[cu_g["observation_date"] == pd.Timestamp("2025-10-27")].iloc[0]
    assert post_gap_row["signed_anomaly_score"] < 1.5


def test_two_window_shift_and_no_current_or_future_leakage() -> None:
    # Days 0..19 baseline [90, 110]; Days 20..26 elevated level [190, 210] (4x190, 3x210 -> median=190.0); Day 27 observed=50
    vals = [90.0 if i % 2 == 0 else 110.0 for i in range(20)] + [190.0 if i % 2 == 0 else 210.0 for i in range(7)] + [50.0]
    dates = pd.date_range("2025-10-01", periods=len(vals), freq="D")
    d_p, s_p = _synth_panel(dates, vals)
    f_a = build_causal_anomaly_features(d_p, s_p).district_features
    tw_a = score_two_window_median_shift(f_a, "total_bio", config=TwoWindowShiftConfig(upper_threshold=2.0))

    # At day 27: [t-7, t-1] = days 20..26 (median=190.0), [t-28, t-1] = days 0..26 (median=110.0) -> deviation=80.0
    last_a = tw_a.iloc[-1]
    assert (last_a["scorability_status"], last_a["anomaly_direction"]) == ("SCORABLE", "HIGH")
    assert last_a["deviation"] == pytest.approx(190.0 - 110.0)

    # Current-observation isolation: mutate day 27 (50 -> 999999): two-window score MUST NOT change!
    vals_cur = [*vals[:-1], 999999.0]
    d_c, s_c = _synth_panel(dates, vals_cur)
    f_c = build_causal_anomaly_features(d_c, s_c).district_features
    tw_c = score_two_window_median_shift(f_c, "total_bio", config=TwoWindowShiftConfig(upper_threshold=2.0))
    assert tw_a.iloc[-1]["signed_anomaly_score"] == pytest.approx(tw_c.iloc[-1]["signed_anomaly_score"])
    assert tw_a.iloc[-1]["deviation"] == pytest.approx(tw_c.iloc[-1]["deviation"])

    # Future-observation isolation: mutate days 25..27 -> days <= 24 untouched across ALL 4 detectors
    vals_fut = [*vals[:25], 888888.0, 888888.0, 888888.0]
    d_f, s_f = _synth_panel(dates, vals_fut)
    f_f = build_causal_anomaly_features(d_f, s_f).district_features
    all_a = run_statistical_detectors(f_a, targets=("total_bio",))
    all_f = run_statistical_detectors(f_f, targets=("total_bio",))
    cutoff = pd.Timestamp(dates[24])
    pd.testing.assert_frame_equal(
        all_a.loc[all_a["observation_date"] <= cutoff].reset_index(drop=True),
        all_f.loc[all_f["observation_date"] <= cutoff].reset_index(drop=True),
    )


def test_determinism_grain_isolation_and_nonfinite_rejection() -> None:
    vals = [90.0 if i % 2 == 0 else 110.0 for i in range(15)]
    dates = pd.date_range("2025-10-01", periods=15, freq="D")
    d_p, s_p = _synth_panel(dates, vals)
    built = build_causal_anomaly_features(d_p, s_p)

    # Determinism across repeated runs
    out1 = run_statistical_detectors(built.district_features, targets=("total_bio", "total_demo"))
    out2 = run_statistical_detectors(built.district_features, targets=("total_bio", "total_demo"))
    pd.testing.assert_frame_equal(out1, out2)

    # District / state isolation enforced cleanly
    mixed = pd.concat([built.district_features, built.state_features], ignore_index=True)
    with pytest.raises(ValueError, match="single geography_level"):
        score_rolling_median_mad(mixed, "total_bio")

    # Non-finite +inf/-inf rejection
    inf_df = built.district_features.copy()
    inf_df.loc[5, "total_bio"] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        score_rolling_median_mad(inf_df, "total_bio")

    inf_ref = built.district_features.copy()
    inf_ref.loc[12, "bio_trailing_28d_mad"] = -np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        score_rolling_median_mad(inf_ref, "total_bio")

    # Hold-out December date guard
    dec_df = built.district_features.iloc[[0]].copy()
    dec_df["date"] = pd.Timestamp("2025-12-01")
    with pytest.raises(DataPreparationError, match="December"):
        score_rolling_median_mad(dec_df, "total_bio")


def test_real_sep_nov_statistical_detectors_coverage_and_contracts() -> None:
    prep = prepare_anomaly_datasets(project_root=PROJECT_ROOT)
    feats = build_causal_anomaly_features(prep.district_df, prep.state_df)

    # Run all 4 statistical detectors on development Sep-Nov district & state panels
    dist_scores = run_statistical_detectors(feats.district_features, targets=("total_bio", "total_demo"))
    state_scores = run_statistical_detectors(feats.state_features, targets=("total_bio", "total_demo", "total_enroll"))

    assert tuple(dist_scores.columns) == DETECTOR_OUTPUT_COLUMNS
    assert tuple(state_scores.columns) == DETECTOR_OUTPUT_COLUMNS
    assert dist_scores["observation_date"].max() <= pd.Timestamp("2025-11-30")
    assert state_scores["observation_date"].max() <= pd.Timestamp("2025-11-30")

    # Verify contract invariants: NOT_SCORABLE has NaN score & non-null reason; SCORABLE has finite score & None reason
    for df_out in (dist_scores, state_scores):
        scorable_m = df_out["scorability_status"] == "SCORABLE"
        assert df_out.loc[scorable_m, "signed_anomaly_score"].isna().sum() == 0
        assert df_out.loc[scorable_m, "unscorable_reason"].isna().all()
        assert df_out.loc[~scorable_m, "signed_anomaly_score"].isna().all()
        assert df_out.loc[~scorable_m, "unscorable_reason"].notna().all()
        assert set(df_out["anomaly_direction"].unique()).issubset({"HIGH", "LOW", "NONE", "NOT_SCORABLE"})
