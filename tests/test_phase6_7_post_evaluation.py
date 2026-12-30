"""Tests for Phase 6.7 post-evaluation diagnostic utilities, robustness suite, and integrity audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import INTERPRETATION_CAVEAT
from src.anomaly_detection.december_evaluation import verify_frozen_phase6_preflight
from src.anomaly_detection.post_evaluation_audit import (
    analyze_december_23_alerts,
    analyze_december_reporting_breadth,
    evaluate_source_quality_robustness,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POST_EVAL_DIR = PROJECT_ROOT / "experiments" / "phase6" / "post_evaluation"


def test_source_quality_robustness_suite_passes_all_7_conditions() -> None:
    assets = verify_frozen_phase6_preflight(project_root=PROJECT_ROOT)
    df = evaluate_source_quality_robustness(assets)
    assert len(df) == 7
    assert df["passed"].all()
    assert set(df["condition"]) == {
        "unobserved_source",
        "insufficient_history",
        "low_volume_district",
        "directional_disagreement",
        "single_pillar_scorable_extreme",
        "multi_pillar_corroboration",
        "regional_reporting_cluster_no_adjacency",
    }


def test_december_23_diagnostic_categorization_preserves_severity() -> None:
    assets = verify_frozen_phase6_preflight(project_root=PROJECT_ROOT)
    dates = pd.date_range("2025-12-01", "2025-12-25", freq="D")
    panel_rows = []
    for dt in dates:
        for dist in ("D_Strong", "D_LowVol", "D_SrcQual", "D_StatOnly", "D_MultiOnly"):
            obs = not (dist == "D_SrcQual" and dt < pd.Timestamp("2025-12-18"))
            panel_rows.append(
                {
                    "date": dt,
                    "state": "StateX",
                    "district": dist,
                    "geography_id": f"StateX | {dist}",
                    "biometric_observed": obs,
                    "demographic_observed": True,
                    "enrolment_observed": True,
                }
            )
    d_panel = pd.DataFrame(panel_rows)

    def _alert_row(dist: str, tier: str, pillars: int, rm: str, if_fl: bool, if_p: float, lv: bool, hist: int, conf: bool) -> dict:
        return {
            "geography_level": "district",
            "geography_id": f"StateX | {dist}",
            "parent_state": "StateX",
            "observation_date": pd.Timestamp("2025-12-23"),
            "target_name": "total_bio",
            "severity_tier": tier,
            "combined_anomaly_score": 0.96,
            "combined_scorability_status": "SCORABLE",
            "dominant_direction": "MIXED_CONFLICT" if conf else "HIGH",
            "corroborating_pillar_count": pillars,
            "rolling_mad_direction": rm,
            "weekday_mad_direction": "NONE",
            "cusum_direction": "NONE",
            "two_window_direction": "NONE",
            "rolling_mad_score": 5.0 if rm != "NONE" else 1.0,
            "weekday_mad_score": 1.0,
            "cusum_score": 1.0,
            "two_window_score": 0.5,
            "iforest_binary_flag": if_fl,
            "iforest_percentile": if_p,
            "raw_observed_value": 100.0 if lv else 2000.0,
            "trailing_28d_median": 30.0 if lv else 500.0,
            "trailing_28d_obs_count": hist,
            "all_sources_observed": True,
            "low_volume_flag": lv,
            "directional_conflict_flag": conf,
            "multi_state_pincode_flag": False,
        }

    d_sev = pd.DataFrame(
        [
            _alert_row("D_Strong", "CRITICAL", 2, "HIGH", True, 0.99, False, 22, False),
            _alert_row("D_LowVol", "HIGH", 2, "HIGH", True, 0.98, True, 20, False),
            _alert_row("D_SrcQual", "WATCH", 1, "HIGH", False, 0.70, False, 8, False),  # filtered out (<HIGH)
            _alert_row("D_SrcQual", "HIGH", 2, "HIGH", False, 0.70, False, 10, False),
            _alert_row("D_StatOnly", "HIGH", 2, "HIGH", False, 0.60, False, 22, False),
            _alert_row("D_MultiOnly", "HIGH", 1, "NONE", True, 0.995, False, 22, False),
            # Post-23 persistence row for D_Strong on Dec 24
            {
                **_alert_row("D_Strong", "HIGH", 2, "HIGH", True, 0.98, False, 23, False),
                "observation_date": pd.Timestamp("2025-12-24"),
            },
        ]
    )
    s_sev = pd.DataFrame(
        [
            {
                "geography_id": "StateX",
                "target_name": "total_bio",
                "observation_date": pd.Timestamp("2025-12-23"),
                "severity_tier": "CRITICAL",
                "iforest_binary_flag": True,
            }
        ]
    )
    out = analyze_december_23_alerts(d_panel, {"district_severity": d_sev, "state_severity": s_sev}, assets=assets)
    by_gid = out.set_index("geography_id")
    assert by_gid.loc["StateX | D_Strong", "diagnostic_category"] == "STRONG_MULTI_PILLAR_CORROBORATION"
    assert int(by_gid.loc["StateX | D_Strong", "post23_high_crit_days"]) == 1
    assert by_gid.loc["StateX | D_LowVol", "diagnostic_category"] == "LOW_VOLUME_SENSITIVE_SIGNAL"
    assert by_gid.loc["StateX | D_SrcQual", "diagnostic_category"] == "SOURCE_QUALITY_SENSITIVE_SIGNAL"
    assert by_gid.loc["StateX | D_StatOnly", "diagnostic_category"] == "STATISTICAL_ONLY_EVIDENCE"
    assert by_gid.loc["StateX | D_MultiOnly", "diagnostic_category"] == "MULTIVARIATE_ONLY_EVIDENCE"
    assert (out["analysis_status"] == "POST_HOC_DIAGNOSTIC").all()


def test_reporting_breadth_analysis_separates_gaps() -> None:
    d_panel = pd.DataFrame(
        [
            {"date": pd.Timestamp("2025-12-23"), "state": "S1", "geography_id": "S1|D1", "biometric_observed": True, "demographic_observed": True, "enrolment_observed": False, "all_sources_observed": False, "total_bio": 500.0, "total_demo": 600.0},
            {"date": pd.Timestamp("2025-12-31"), "state": "S1", "geography_id": "S1|D1", "biometric_observed": False, "demographic_observed": False, "enrolment_observed": False, "all_sources_observed": False, "total_bio": np.nan, "total_demo": np.nan},
        ]
    )
    s_panel = pd.DataFrame(
        [
            {"date": pd.Timestamp("2025-12-23"), "state": "S1", "geography_id": "S1", "biometric_observed": True, "demographic_observed": True, "enrolment_observed": False},
            {"date": pd.Timestamp("2025-12-31"), "state": "S1", "geography_id": "S1", "biometric_observed": False, "demographic_observed": False, "enrolment_observed": False},
        ]
    )
    d_sev = pd.DataFrame(
        [
            {"observation_date": pd.Timestamp("2025-12-23"), "target_name": "total_bio", "combined_scorability_status": "SCORABLE", "rolling_mad_scorable": True, "weekday_mad_scorable": True, "cusum_scorable": True, "two_window_scorable": True, "severity_tier": "CRITICAL"},
            {"observation_date": pd.Timestamp("2025-12-23"), "target_name": "total_demo", "combined_scorability_status": "SCORABLE", "rolling_mad_scorable": True, "weekday_mad_scorable": True, "cusum_scorable": True, "two_window_scorable": True, "severity_tier": "NORMAL"},
            {"observation_date": pd.Timestamp("2025-12-31"), "target_name": "total_bio", "combined_scorability_status": "NOT_SCORABLE", "rolling_mad_scorable": False, "weekday_mad_scorable": False, "cusum_scorable": False, "two_window_scorable": False, "severity_tier": "NOT_SCORABLE"},
        ]
    )
    s_sev = pd.DataFrame(columns=["observation_date", "target_name", "severity_tier"])
    d_if = pd.DataFrame(columns=["observation_date", "scoring_status", "binary_anomaly_indicator"])
    s_if = pd.DataFrame(columns=["observation_date", "scoring_status", "binary_anomaly_indicator"])
    daily_df, state_gaps_df = analyze_december_reporting_breadth(
        d_panel, s_panel, {"district_severity": d_sev, "state_severity": s_sev, "district_iforest": d_if, "state_iforest": s_if}
    )
    by_dt = daily_df.set_index("date")
    assert by_dt.loc["2025-12-23", "breadth_classification"] == "CONFIRMED_PARTIAL_SOURCE_CONTRACTION_WITH_CONCENTRATED_ALERTS"
    assert by_dt.loc["2025-12-31", "breadth_classification"] == "CONFIRMED_FULL_PANEL_REPORTING_GAP"
    assert not state_gaps_df.empty


def test_saved_phase6_7_post_evaluation_artifacts_and_integrity() -> None:
    req = (
        "phase6_7_december_23_alert_breakdown.csv",
        "phase6_7_reporting_breadth_analysis.csv",
        "phase6_7_reporting_breadth_state_gaps.csv",
        "phase6_7_detector_reliability_summary.csv",
        "phase6_7_source_quality_robustness.csv",
        "phase6_7_integrity_audit.json",
    )
    for fn in req:
        assert (POST_EVAL_DIR / fn).is_file(), f"Missing Phase 6.7 artifact: {fn}"

    audit = json.loads((POST_EVAL_DIR / "phase6_7_integrity_audit.json").read_text(encoding="utf-8"))
    assert audit["analysis_status"] == "POST_HOC_AUDIT"
    assert audit["checklist"]["production_active"] is False
    for k, v in audit["checklist"].items():
        if k != "production_active":
            assert v is True, f"Integrity checklist item failed: {k}"

    # Verify Dec 23 breakdown actually accounts for all 56 alerts
    dec23_df = pd.read_csv(POST_EVAL_DIR / "phase6_7_december_23_alert_breakdown.csv")
    assert len(dec23_df) == 56
    assert (dec23_df["analysis_status"] == "POST_HOC_DIAGNOSTIC").all()

    # Verify every protected hash matches disk now
    for item in audit["protected_hashes"]:
        act = hashlib.sha256((PROJECT_ROOT / item["path"]).read_bytes()).hexdigest()
        assert act == item["sha256"], f"Protected file altered: {item['path']}"
