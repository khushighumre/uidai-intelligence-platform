"""Tests for Phase 6.6 locked December 2025 anomaly evaluation & preservation."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.anomaly_detection import (
    INTERPRETATION_CAVEAT,
    SEVERITY_TIERS,
    DataPreparationError,
    aggregate_district_alerts,
    aggregate_source_conditioned_summary,
    aggregate_state_alerts_and_regional_events,
)
from src.anomaly_detection.december_evaluation import (
    score_locked_horizon_pipeline,
    validate_and_normalize_locked_frame,
    verify_frozen_phase6_preflight,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEC_OUT_DIR = PROJECT_ROOT / "experiments" / "phase6" / "december_evaluation"
CAL_CONFIG_PATH = PROJECT_ROOT / "configs" / "phase6" / "phase6_5_anomaly_calibration.yaml"


def _make_locked_synthetic_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build causal Sep 1-Dec 15 district and state panel with missing Dec enrolment days & zero days."""
    rng = np.random.default_rng(123)
    dates = pd.date_range("2025-09-01", "2025-12-15", freq="D")
    states = ["StateA"]
    dists = ["Dist1", "Dist2", "Dist3", "Dist4"]

    d_rows, s_rows = [], []
    for dt in dates:
        d_str = dt.strftime("%Y-%m-%d")
        is_dec = dt >= pd.Timestamp("2025-12-01")
        # Simulate missing enrolment on Dec 2, 4, 6..14
        enroll_obs = not (is_dec and dt.day in {2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14})
        dow_f = 0.7 if dt.dayofweek == 6 else 1.0
        s_bio = s_demo = 0.0
        s_en = 0.0 if enroll_obs else np.nan
        for j, dist in enumerate(dists):
            b = float(round((900 + 100 * j) * dow_f * np.exp(rng.normal(0.0, 0.05))))
            dm = float(round((1400 + 100 * j) * dow_f * np.exp(rng.normal(0.0, 0.05))))
            en = float(round((300 + 30 * j) * dow_f * np.exp(rng.normal(0.0, 0.05)))) if enroll_obs else np.nan
            if d_str == "2025-12-05" and dist in ("Dist1", "Dist2", "Dist3"):
                b = round(b * 6.0)
            if d_str == "2025-12-03" and dist == "Dist1":
                b = 0.0  # genuine observed zero
            s_bio += b
            s_demo += dm
            if enroll_obs:
                s_en += en
            d_rows.append(
                {
                    "date": dt,
                    "state": "StateA",
                    "district": dist,
                    "geography_id": f"StateA | {dist}",
                    "parent_state": "StateA",
                    "geography_level": "district",
                    "total_bio": b,
                    "total_demo": dm,
                    "total_enroll": en,
                    "biometric_observed": True,
                    "demographic_observed": True,
                    "enrolment_observed": enroll_obs,
                    "observed_source_count": np.int8(3 if enroll_obs else 2),
                    "all_sources_observed": bool(enroll_obs),
                    "active_pincodes": 20.0,
                    "active_pincodes_bio": 20.0,
                    "active_pincodes_demo": 20.0,
                    "active_pincodes_enroll": 15.0 if enroll_obs else np.nan,
                    "pincode_multi_state_count": 0,
                    "cohort_eligible": True,
                    "cohort_tier": "sufficiently_observed",
                    "cohort_exclusion_reason": None,
                }
            )
        s_rows.append(
            {
                "date": dt,
                "state": "StateA",
                "geography_id": "StateA",
                "parent_state": "StateA",
                "geography_level": "state",
                "total_bio": s_bio,
                "total_demo": s_demo,
                "total_enroll": s_en,
                "biometric_observed": True,
                "demographic_observed": True,
                "enrolment_observed": enroll_obs,
                "observed_source_count": np.int8(3 if enroll_obs else 2),
                "all_sources_observed": bool(enroll_obs),
                "active_pincodes": 60.0,
                "pincode_multi_state_count": 0,
                "cohort_eligible": True,
                "cohort_tier": "eligible_state_pooled",
                "cohort_exclusion_reason": None,
            }
        )
    d_df = validate_and_normalize_locked_frame(pd.DataFrame(d_rows), geography_level="district")
    s_df = validate_and_normalize_locked_frame(pd.DataFrame(s_rows), geography_level="state")
    return d_df, s_df


def test_preflight_frozen_hash_verification_and_tamper_block(tmp_path: Path) -> None:
    assets = verify_frozen_phase6_preflight(project_root=PROJECT_ROOT)
    m = assets.integrity_manifest
    assert m["preflight_status"] == "PASSED"
    assert m["no_refit_verified"] is True

    # Policy hash must match calibration reference
    cfg_sha = hashlib.sha256(CAL_CONFIG_PATH.read_bytes()).hexdigest()
    assert m["artifact_checksums"]["configs/phase6/phase6_5_anomaly_calibration.yaml"] == cfg_sha

    # Tampered calibration config must halt preflight
    tampered_cfg = tmp_path / "tampered_cal.yaml"
    shutil.copy2(CAL_CONFIG_PATH, tampered_cfg)
    raw = yaml.safe_load(tampered_cfg.read_text(encoding="utf-8"))
    raw["severity_rules"]["watch_combined_threshold"] = 0.50
    tampered_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        verify_frozen_phase6_preflight(project_root=PROJECT_ROOT, config_path=tampered_cfg)


def test_frozen_config_loaded_without_threshold_mutation() -> None:
    assets = verify_frozen_phase6_preflight(project_root=PROJECT_ROOT)
    yaml_cfg = yaml.safe_load(CAL_CONFIG_PATH.read_text(encoding="utf-8"))

    assert assets.scoring_config.allow_december is True
    assert assets.scoring_config.detector_watch_percentile == yaml_cfg["detector_thresholds"]["watch_percentile"]
    assert assets.scoring_config.detector_high_percentile == yaml_cfg["detector_thresholds"]["high_percentile"]
    assert assets.scoring_config.weight_point == yaml_cfg["pillar_fusion"]["weights"]["point"]
    assert assets.severity_config.watch_combined_threshold == yaml_cfg["severity_rules"]["watch_combined_threshold"]
    assert assets.severity_config.critical_combined_threshold == yaml_cfg["severity_rules"]["critical_combined_threshold"]
    assert assets.geo_config.min_concurrent_districts == yaml_cfg["geographic_aggregation"]["min_concurrent_districts"]


def test_december_missing_enrolment_never_zero_coerced_or_flagged() -> None:
    # Coercing unobserved enrolment to 0.0 must be rejected immediately
    bad_df = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2025-12-02"),
                "state": "StateA",
                "district": "Dist1",
                "total_bio": 100.0,
                "total_demo": 200.0,
                "total_enroll": 0.0,
                "biometric_observed": True,
                "demographic_observed": True,
                "enrolment_observed": False,
            }
        ]
    )
    with pytest.raises(DataPreparationError, match="Missing-to-zero|unobserved"):
        validate_and_normalize_locked_frame(bad_df, geography_level="district")

    assets = verify_frozen_phase6_preflight(project_root=PROJECT_ROOT)
    d_df, s_df = _make_locked_synthetic_panels()
    res = score_locked_horizon_pipeline(d_df, s_df, assets)

    d_feat_dec = res["district_features"][res["district_features"]["date"] >= pd.Timestamp("2025-12-01")]
    unobs_mask = ~d_feat_dec["enrolment_observed"]
    assert unobs_mask.any()
    assert d_feat_dec.loc[unobs_mask, "cross_bio_to_enroll_log_ratio"].isna().all()
    assert d_feat_dec.loc[unobs_mask, "cross_demo_to_enroll_log_ratio"].isna().all()

    d_sev_enroll = res["district_severity"][
        (res["district_severity"]["observation_date"] >= pd.Timestamp("2025-12-01"))
        & (res["district_severity"]["target_name"] == "total_enroll")
    ]
    unobs_enroll_sev = d_sev_enroll[~d_sev_enroll["source_observed"]]
    assert (unobs_enroll_sev["severity_tier"] == "NOT_SCORABLE").all()
    assert (unobs_enroll_sev["combined_scorability_status"] == "NOT_SCORABLE").all()
    assert unobs_enroll_sev["combined_anomaly_score"].isna().all()


def test_deterministic_scoring_severity_contract_and_geo_rollup() -> None:
    assets = verify_frozen_phase6_preflight(project_root=PROJECT_ROOT)
    d_df, s_df = _make_locked_synthetic_panels()

    r1 = score_locked_horizon_pipeline(d_df, s_df, assets)
    r2 = score_locked_horizon_pipeline(d_df, s_df, assets)

    pd.testing.assert_frame_equal(r1["district_severity"], r2["district_severity"])
    pd.testing.assert_frame_equal(r1["state_severity"], r2["state_severity"])

    d_dec = r1["district_severity"][r1["district_severity"]["observation_date"] >= pd.Timestamp("2025-12-01")]
    s_dec = r1["state_severity"][r1["state_severity"]["observation_date"] >= pd.Timestamp("2025-12-01")]

    assert set(d_dec["severity_tier"].unique()).issubset(set(SEVERITY_TIERS))
    assert (d_dec["interpretation_caveat"] == INTERPRETATION_CAVEAT).all()
    assert set(d_dec["geography_level"].unique()) == {"district"}
    assert set(s_dec["geography_level"].unique()) == {"state"}

    # Observed genuine zero day (Dec 3 on Dist1) must stay SCORABLE
    z_row = d_dec[
        (d_dec["geography_id"] == "StateA | Dist1")
        & (d_dec["observation_date"] == pd.Timestamp("2025-12-03"))
        & (d_dec["target_name"] == "total_bio")
    ]
    assert z_row.iloc[0]["combined_scorability_status"] == "SCORABLE"
    assert z_row.iloc[0]["severity_tier"] != "NOT_SCORABLE"

    # Multi-district Dec 5 event rollup
    dist_geo = aggregate_district_alerts(d_dec, allow_december=True)
    state_geo = aggregate_state_alerts_and_regional_events(d_dec, s_dec, config=assets.geo_config)
    src_sum = aggregate_source_conditioned_summary(pd.concat([d_dec, s_dec], ignore_index=True), allow_december=True)
    assert not dist_geo.empty and not state_geo.empty and not src_sum.empty


def test_saved_phase6_6_december_evaluation_artifacts_integrity() -> None:
    manifest_p = DEC_OUT_DIR / "phase6_6_integrity_manifest.json"
    assert manifest_p.is_file()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["preflight_status"] == "PASSED"
    assert manifest["no_refit_verified"] is True
    assert manifest["production_active"] is False
    assert manifest["ground_truth_labels_available"] is False
    assert manifest["evaluation_window"] == ["2025-12-01", "2025-12-31"]

    for fname in (
        "phase6_6_source_coverage.csv",
        "phase6_6_detector_summary.csv",
        "phase6_6_severity_summary.csv",
        "phase6_6_geographic_rollup.csv",
        "phase6_6_special_investigations.json",
    ):
        assert (DEC_OUT_DIR / fname).is_file(), f"Missing Phase 6.6 artifact: {fname}"

    inv = json.loads((DEC_OUT_DIR / "phase6_6_special_investigations.json").read_text(encoding="utf-8"))
    assert inv["inv1_missing_enrolment_20_days"]["state_dec_missing_enrolment_calendar_days"] == 20
    assert inv["inv1_missing_enrolment_20_days"]["district_dec_enrolment_false_alerts"] == 0
    assert inv["inv1_missing_enrolment_20_days"]["district_dec_enrolment_zero_coercions"] == 0
