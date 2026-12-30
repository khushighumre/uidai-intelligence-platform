"""Tests for Phase 6.5 calibration, score fusion, deterministic severity, and geographic aggregation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.anomaly_detection import (
    INTERPRETATION_CAVEAT,
    SEVERITY_TIERS,
    CalibrationConfig,
    CausalFeatureConfig,
    DataPreparationError,
    GeoAggregationConfig,
    IsolationForestModelConfig,
    ScoringConfig,
    SeverityConfig,
    aggregate_district_alerts,
    aggregate_source_conditioned_summary,
    aggregate_state_alerts_and_regional_events,
    build_causal_anomaly_features,
    classify_operational_severity,
    compute_detector_agreement_matrix,
    compute_empirical_cdf_knots,
    fit_detector_calibration_reference,
    interpolate_empirical_percentile,
    load_phase6_5_calibration_reference,
    prepare_district_anomaly_frame,
    prepare_state_anomaly_frame,
    run_statistical_detectors,
    score_isolation_forest,
    score_target_with_calibration,
    train_isolation_forest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "phase6" / "phase6_5_anomaly_calibration.yaml"
CAL_DIR = PROJECT_ROOT / "experiments" / "phase6" / "calibration"


def _make_eligibility(states: list[str], dist_pairs: list[tuple[str, str]]) -> pd.DataFrame:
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


def _build_synth_pipeline_inputs(
    *,
    n_days: int = 90,
    zero_day: str | None = None,
    unobserved_day: str | None = None,
    spike_days: tuple[str, ...] = (),
    drop_day: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic Sep-Nov panel spanning cal [Sep 1..Nov 9] & val [Nov 10..Nov 29]."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-09-01", periods=n_days, freq="D")
    states = ["StateA"]
    dist_pairs = [("StateA", "Dist1"), ("StateA", "Dist2"), ("StateA", "Dist3"), ("StateA", "Dist4")]
    elig = _make_eligibility(states, dist_pairs)

    d_rows, s_rows = [], []
    for dt in dates:
        d_str = dt.strftime("%Y-%m-%d")
        dow_f = 0.70 if dt.dayofweek == 6 else 1.0
        s_bio = s_demo = s_en = 0.0
        for j, (_, dist) in enumerate(dist_pairs):
            b_val = float(round((1000 + 150 * j) * dow_f * np.exp(rng.normal(0.0, 0.06))))
            dm_val = float(round((1500 + 150 * j) * dow_f * np.exp(rng.normal(0.0, 0.06))))
            en_val = float(round((400 + 40 * j) * dow_f * np.exp(rng.normal(0.0, 0.06))))
            bio_obs = True
            if unobserved_day == d_str and dist == "Dist2":
                bio_obs = False
                b_val = np.nan
            elif zero_day == d_str and dist == "Dist1":
                b_val = 0.0
            elif d_str in spike_days and dist in ("Dist1", "Dist2", "Dist3"):
                b_val = round(b_val * 6.0)
            elif drop_day == d_str and dist == "Dist1":
                b_val = round(b_val * 0.08)

            if bio_obs:
                s_bio += b_val
            s_demo += dm_val
            s_en += en_val
            d_rows.append(
                {
                    "date": dt,
                    "state": "StateA",
                    "district": dist,
                    "total_bio": b_val,
                    "total_demo": dm_val,
                    "total_enroll": en_val,
                    "biometric_observed": bio_obs,
                    "demographic_observed": True,
                    "enrolment_observed": True,
                    "active_pincodes": 20.0,
                    "active_pincodes_bio": 18.0 if bio_obs else np.nan,
                    "active_pincodes_demo": 20.0,
                    "active_pincodes_enroll": 15.0,
                    "pincode_multi_state_count": 0,
                }
            )
        s_rows.append(
            {
                "date": dt,
                "state": "StateA",
                "total_bio": s_bio,
                "total_demo": s_demo,
                "total_enroll": s_en,
                "biometric_observed": True,
                "demographic_observed": True,
                "enrolment_observed": True,
                "active_pincodes": 60.0,
                "pincode_multi_state_count": 0,
            }
        )

    st_panel, _ = prepare_state_anomaly_frame(pd.DataFrame(s_rows), eligibility_df=elig)
    di_panel, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows), eligibility_df=elig)
    feats = build_causal_anomaly_features(di_panel, st_panel, config=CausalFeatureConfig())
    d_df, s_df = feats.district_features, feats.state_features

    d_stat = run_statistical_detectors(d_df, targets=("total_bio", "total_demo", "total_enroll"))
    s_stat = run_statistical_detectors(s_df, targets=("total_bio", "total_demo", "total_enroll"))
    d_bundle = train_isolation_forest(
        d_df,
        config=IsolationForestModelConfig(feature_configuration="dual_update_core", geography_level="district"),
    )
    s_bundle = train_isolation_forest(
        s_df,
        config=IsolationForestModelConfig(feature_configuration="state_dual_update", geography_level="state"),
    )
    d_if = score_isolation_forest(d_df, d_bundle)
    s_if = score_isolation_forest(s_df, s_bundle)
    return d_df, s_df, d_stat, s_stat, d_if, s_if


@pytest.fixture(scope="module")
def synth_bundle() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    d_df, s_df, d_stat, s_stat, d_if, s_if = _build_synth_pipeline_inputs(
        zero_day="2025-11-12",
        unobserved_day="2025-11-14",
        spike_days=("2025-11-18", "2025-11-19", "2025-11-20"),
        drop_day="2025-11-25",
    )
    cal_ref = fit_detector_calibration_reference({"district": d_stat, "state": s_stat}, {"district": d_if, "state": s_if})
    return d_df, s_df, d_stat, s_stat, d_if, s_if, cal_ref


def test_empirical_cdf_knots_and_percentile_interpolation() -> None:
    arr = np.linspace(0.0, 10.0, 101)
    knots = compute_empirical_cdf_knots(arr)
    assert knots["values"][0] == pytest.approx(0.0)
    assert knots["values"][-1] == pytest.approx(10.0)

    pct = interpolate_empirical_percentile(np.array([-1.0, 0.0, 5.0, 10.0, 25.0, np.nan]), knots)
    assert pct[0] == pytest.approx(0.0)
    assert pct[1] == pytest.approx(0.0)
    assert pct[2] == pytest.approx(0.50, abs=1e-4)
    assert pct[3] == pytest.approx(1.0)
    assert pct[4] == pytest.approx(1.0)
    assert np.isnan(pct[5])


def test_calibration_reproducibility_and_no_future_leakage(synth_bundle) -> None:
    d_df, s_df, d_stat, s_stat, d_if, s_if, cal_1 = synth_bundle
    cal_2 = fit_detector_calibration_reference({"district": d_stat, "state": s_stat}, {"district": d_if, "state": s_if})
    assert json.dumps(cal_1["statistical_cdfs"], sort_keys=True) == json.dumps(cal_2["statistical_cdfs"], sort_keys=True)
    assert json.dumps(cal_1["iforest_cdfs"], sort_keys=True) == json.dumps(cal_2["iforest_cdfs"], sort_keys=True)

    # Perturb validation window scores strictly after cal_end (Nov 10..Nov 29) -> calibration CDFs must stay identical
    d_stat_pert = d_stat.copy()
    val_m = pd.to_datetime(d_stat_pert["observation_date"]) >= pd.Timestamp("2025-11-10")
    d_stat_pert.loc[val_m, "signed_anomaly_score"] = 999.0
    d_if_pert = d_if.copy()
    val_im = pd.to_datetime(d_if_pert["observation_date"]) >= pd.Timestamp("2025-11-10")
    d_if_pert.loc[val_im, "anomaly_score"] = 0.99

    cal_pert = fit_detector_calibration_reference({"district": d_stat_pert, "state": s_stat}, {"district": d_if_pert, "state": s_if})
    assert json.dumps(cal_1["statistical_cdfs"], sort_keys=True) == json.dumps(cal_pert["statistical_cdfs"], sort_keys=True)
    assert json.dumps(cal_1["iforest_cdfs"], sort_keys=True) == json.dumps(cal_pert["iforest_cdfs"], sort_keys=True)


def test_quantile_sensitivity_and_alert_budget_monotonicity(synth_bundle) -> None:
    d_df, _, d_stat, _, d_if, _, cal_ref = synth_bundle
    scored = score_target_with_calibration(d_df, d_stat, d_if, cal_ref, target_name="total_bio")
    val_sub = scored[scored["observation_date"] >= pd.Timestamp("2025-11-10")].copy()

    sev_cons = classify_operational_severity(
        val_sub,
        config=SeverityConfig(watch_combined_threshold=0.96, high_combined_threshold=0.98, high_single_pillar_combined_threshold=0.995, critical_combined_threshold=0.99),
    )
    sev_sel = classify_operational_severity(val_sub, config=SeverityConfig())
    sev_perm = classify_operational_severity(
        val_sub,
        config=SeverityConfig(watch_combined_threshold=0.80, high_combined_threshold=0.88, high_single_pillar_combined_threshold=0.93, critical_combined_threshold=0.93),
    )

    def _elevated(df: pd.DataFrame) -> int:
        return int(df["severity_tier"].isin(["WATCH", "HIGH", "CRITICAL"]).sum())

    assert _elevated(sev_cons) <= _elevated(sev_sel) <= _elevated(sev_perm)


def test_normal_high_low_and_persistent_anomalies(synth_bundle) -> None:
    d_df, _, d_stat, _, d_if, _, cal_ref = synth_bundle
    scored = score_target_with_calibration(d_df, d_stat, d_if, cal_ref, target_name="total_bio")
    sev = classify_operational_severity(scored)

    assert set(sev["severity_tier"].unique()).issubset(set(SEVERITY_TIERS))
    assert (sev["interpretation_caveat"] == INTERPRETATION_CAVEAT).all()

    # Normal baseline day
    norm_row = sev[(sev["geography_id"] == "StateA | Dist4") & (sev["observation_date"] == pd.Timestamp("2025-11-15"))]
    assert norm_row.iloc[0]["severity_tier"] == "NORMAL"
    assert norm_row.iloc[0]["persistence_streak_days"] == 0

    # Persistent 3-day spike on Dist1 (Nov 18..20)
    sp_rows = sev[(sev["geography_id"] == "StateA | Dist1") & (sev["observation_date"].isin(pd.to_datetime(["2025-11-18", "2025-11-19", "2025-11-20"])))]
    assert (sp_rows["severity_tier"].isin(["HIGH", "CRITICAL", "WATCH"])).all()
    assert sp_rows.iloc[-1]["dominant_direction"] == "HIGH"
    assert int(sp_rows.iloc[-1]["persistence_streak_days"]) >= 2

    # Drop day on Dist1 (Nov 25) -> LOW direction
    drop_row = sev[(sev["geography_id"] == "StateA | Dist1") & (sev["observation_date"] == pd.Timestamp("2025-11-25"))]
    assert drop_row.iloc[0]["dominant_direction"] in ("LOW", "MIXED_CONFLICT")


def test_anti_single_detector_critical_and_conflict_handling(synth_bundle) -> None:
    d_df, _, d_stat, _, d_if, _, cal_ref = synth_bundle
    scored = score_target_with_calibration(d_df, d_stat, d_if, cal_ref, target_name="total_bio")
    row_base = scored[(scored["combined_scorability_status"] == "SCORABLE")].iloc[:3].copy().reset_index(drop=True)

    # Row 0: Single extreme detector with zero corroboration -> NEVER CRITICAL
    row_base.loc[0, "corroborating_pillar_count"] = 1
    row_base.loc[0, "triggered_watch_count"] = 1
    row_base.loc[0, "triggered_high_count"] = 1
    row_base.loc[0, "triggered_critical_count"] = 1
    row_base.loc[0, "combined_anomaly_score"] = 0.999
    row_base.loc[0, "directional_conflict_flag"] = False

    # Row 1: Conflicting HIGH and LOW detector signals -> WATCH with MIXED_CONFLICT / CONFLICTING_DETECTOR_SIGNALS
    row_base.loc[1, "corroborating_pillar_count"] = 1
    row_base.loc[1, "triggered_watch_count"] = 2
    row_base.loc[1, "triggered_high_count"] = 0
    row_base.loc[1, "triggered_critical_count"] = 0
    row_base.loc[1, "combined_anomaly_score"] = 0.85
    row_base.loc[1, "directional_conflict_flag"] = True
    row_base.loc[1, "dominant_direction"] = "MIXED_CONFLICT"

    # Row 2: Unscorable missing row -> must remain NOT_SCORABLE even if numbers were injected
    row_base.loc[2, "source_observed"] = False
    row_base.loc[2, "combined_scorability_status"] = "NOT_SCORABLE"
    row_base.loc[2, "combined_unscorable_reason"] = "SOURCE_UNOBSERVED"

    res = classify_operational_severity(row_base)
    r0 = res.iloc[0]
    r1 = res.iloc[1]
    r2 = res.iloc[2]
    assert r0["severity_tier"] != "CRITICAL"
    assert r1["severity_tier"] == "WATCH"
    assert r1["primary_severity_reason"] == "CONFLICTING_DETECTOR_SIGNALS"
    assert r2["severity_tier"] == "NOT_SCORABLE"


def test_missing_source_unscorable_and_genuine_zero_preservation(synth_bundle) -> None:
    d_df, _, d_stat, _, d_if, _, cal_ref = synth_bundle
    scored = score_target_with_calibration(d_df, d_stat, d_if, cal_ref, target_name="total_bio")
    sev = classify_operational_severity(scored)

    # Unobserved biometric day on Dist2 (Nov 14) -> NOT_SCORABLE, NaN combined score
    unobs_row = sev[(sev["geography_id"] == "StateA | Dist2") & (sev["observation_date"] == pd.Timestamp("2025-11-14"))]
    assert len(unobs_row) == 1
    assert unobs_row.iloc[0]["combined_scorability_status"] == "NOT_SCORABLE"
    assert unobs_row.iloc[0]["severity_tier"] == "NOT_SCORABLE"
    assert unobs_row.iloc[0]["combined_unscorable_reason"] == "SOURCE_UNOBSERVED"
    assert pd.isna(unobs_row.iloc[0]["combined_anomaly_score"])

    # Genuine observed zero on Dist1 (Nov 12) -> SCORABLE!
    zero_row = sev[(sev["geography_id"] == "StateA | Dist1") & (sev["observation_date"] == pd.Timestamp("2025-11-12"))]
    assert len(zero_row) == 1
    assert bool(zero_row.iloc[0]["source_observed"]) is True
    assert float(zero_row.iloc[0]["raw_observed_value"]) == 0.0
    assert zero_row.iloc[0]["combined_scorability_status"] == "SCORABLE"
    assert zero_row.iloc[0]["severity_tier"] != "NOT_SCORABLE"


def test_detector_agreement_and_state_district_separation(synth_bundle) -> None:
    d_df, s_df, d_stat, s_stat, d_if, s_if, cal_ref = synth_bundle
    corr = compute_detector_agreement_matrix(d_stat, d_if, target_name="total_bio")
    assert "rolling_median_mad" in corr.columns and "isolation_forest" in corr.columns

    # District data vs state grain mismatch rejected
    with pytest.raises(ValueError, match="Grain|grain"):
        fit_detector_calibration_reference({"state": d_stat}, {"district": d_if})

    # Re-running scoring is deterministic
    s1 = score_target_with_calibration(s_df, s_stat, s_if, cal_ref, target_name="total_demo")
    s2 = score_target_with_calibration(s_df, s_stat, s_if, cal_ref, target_name="total_demo")
    pd.testing.assert_frame_equal(classify_operational_severity(s1), classify_operational_severity(s2))


def test_geographic_aggregation_multi_district_and_source_conditioned(synth_bundle) -> None:
    d_df, s_df, d_stat, s_stat, d_if, s_if, cal_ref = synth_bundle
    d_sev = classify_operational_severity(score_target_with_calibration(d_df, d_stat, d_if, cal_ref, target_name="total_bio"))
    s_sev = classify_operational_severity(score_target_with_calibration(s_df, s_stat, s_if, cal_ref, target_name="total_bio"))

    dist_agg = aggregate_district_alerts(d_sev)
    state_agg = aggregate_state_alerts_and_regional_events(d_sev, s_sev, config=GeoAggregationConfig(min_concurrent_districts=3, min_concurrent_district_share=0.5))
    src_sum = aggregate_source_conditioned_summary(pd.concat([d_sev, s_sev], ignore_index=True))

    assert not dist_agg.empty
    assert not state_agg.empty
    assert set(src_sum["geography_level"].unique()) == {"district", "state"}
    assert "state_direct_severity_tier" in state_agg.columns
    assert "persistent_regional_shift_flag" in state_agg.columns


def test_december_blocking_across_all_phase6_5_modules(synth_bundle) -> None:
    d_df, s_df, d_stat, s_stat, d_if, s_if, cal_ref = synth_bundle
    d_dec = d_df.tail(2).copy()
    d_dec["date"] = pd.Timestamp("2025-12-01")
    d_stat_dec = d_stat.tail(2).copy()
    d_stat_dec["observation_date"] = pd.Timestamp("2025-12-01")

    with pytest.raises(DataPreparationError, match="December"):
        fit_detector_calibration_reference({"district": d_stat_dec}, {"district": d_if})

    with pytest.raises(DataPreparationError, match="December"):
        score_target_with_calibration(d_dec, d_stat, d_if, cal_ref, target_name="total_bio")

    d_sev_dec = classify_operational_severity(score_target_with_calibration(d_df, d_stat, d_if, cal_ref, target_name="total_bio")).tail(2).copy()
    d_sev_dec["observation_date"] = pd.Timestamp("2025-12-01")
    with pytest.raises(DataPreparationError, match="December"):
        classify_operational_severity(d_sev_dec)
    with pytest.raises(DataPreparationError, match="December"):
        aggregate_district_alerts(d_sev_dec)


def test_saved_phase6_5_artifacts_and_config_integrity() -> None:
    assert CONFIG_PATH.is_file()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["phase"] == "6.5"
    assert cfg["december_data_accessed"] is False
    assert cfg["severity_rules"]["anti_single_detector_critical_rule"] is True

    cal_ref = load_phase6_5_calibration_reference(CAL_DIR / "phase6_5_calibration_reference.json")
    assert cal_ref["december_data_accessed"] is False
    expected_cfg_sha = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    assert cal_ref["config_sha256"] == expected_cfg_sha

    for req_file in (
        "phase6_5_detector_evaluation_summary.csv",
        "phase6_5_validation_severity_summary.csv",
        "phase6_5_validation_state_geo_rollup.csv",
        "phase6_5_district_bio_detector_spearman.csv",
        "phase6_5_district_demo_detector_spearman.csv",
        "phase6_5_state_iforest_investigation.json",
    ):
        assert (CAL_DIR / req_file).is_file(), f"Missing saved calibration artifact: {req_file}"
