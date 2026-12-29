"""Unit and integration tests for Phase 5.1 Forecasting Feasibility and Target Design."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.forecasting_feasibility import (  # noqa: E402
    analyze_candidate_targets,
    analyze_temporal_coverage,
    audit_feature_availability,
    classify_district_feasibility,
    compute_binary_run_stats,
    main,
    run_phase5_1_pipeline,
)
from src.features.feature_store import build_feature_store  # noqa: E402


def test_consecutive_gap_and_run_detection() -> None:
    """Verify exact consecutive missing-run, observed-run, and gap counts."""
    mask = np.array([True, True, False, False, False, True, False, True, True, True])
    res = compute_binary_run_stats(mask)
    assert res["calendar_days"] == 10
    assert res["observed_days"] == 6
    assert res["missing_days"] == 4
    assert res["observed_pct"] == pytest.approx(60.0)
    assert res["longest_missing_run"] == 3
    assert res["longest_observed_run"] == 3
    assert res["gap_count_gt_0"] == 2
    assert res["gap_max_days"] == 3


def test_district_feasibility_classification_tiers() -> None:
    """Verify explicit numerical thresholds for all four district feasibility classes."""
    assert classify_district_feasibility(85, 70, 75)[0] == "sufficiently_observed"
    assert classify_district_feasibility(80, 60, 60)[0] == "sufficiently_observed"
    assert classify_district_feasibility(82, 59, 80)[0] == "limited_observations"
    assert classify_district_feasibility(65, 65, 65)[0] == "limited_observations"
    assert classify_district_feasibility(40, 35, 38)[0] == "highly_intermittent"
    assert classify_district_feasibility(19, 19, 19)[0] == "insufficient_observations"


def test_missing_vs_zero_separation_and_horizon_pairs() -> None:
    """Verify unobserved dates remain missing slots and do not inflate zero counts, and pairs do not cross entities."""
    dates = pd.to_datetime(["2025-09-01", "2025-09-02", "2025-09-04", "2025-09-08"])  # t=3,5,6,7 unobserved
    nat_df = pd.DataFrame(
        {
            "date": dates,
            "total_bio": [100.0, 0.0, 200.0, 300.0],
            "bio_age_5_17": [50.0, 0.0, 100.0, 150.0],
            "bio_age_17_": [50.0, 0.0, 100.0, 150.0],
            "total_demo": [10.0, 20.0, np.nan, 40.0],
            "demo_age_5_17": [2.0, 4.0, np.nan, 8.0],
            "demo_age_17_": [8.0, 16.0, np.nan, 32.0],
            "total_enroll": [5.0, 5.0, 5.0, 5.0],
            "age_0_5": [5.0, 5.0, 5.0, 5.0],
            "age_5_17": [0.0, 0.0, 0.0, 0.0],
            "age_18_greater": [0.0, 0.0, 0.0, 0.0],
            "total_operations": [115.0, 25.0, 205.0, 345.0],
        }
    )
    st_df = nat_df.assign(state="S1")
    dist_df = pd.concat(
        [
            nat_df.assign(state="S1", district="D1"),
            nat_df.assign(state="S1", district="D2"),
        ],
        ignore_index=True,
    )
    # Shuffle input date ordering to ensure helper enforces chronological sorting
    nat_shuffled = nat_df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    res = analyze_candidate_targets(nat_shuffled, st_df, dist_df)
    nat_bio = res[(res["target_name"] == "total_bio") & (res["grain"] == "national")].iloc[0]
    assert nat_bio["n_valid_observations"] == 4
    assert nat_bio["missing_calendar_slots"] == 122 - 4  # unobserved slots stay missing
    assert nat_bio["zero_count"] == 1  # only Sep 2 was genuinely 0
    assert nat_bio["zero_pct"] == pytest.approx(25.0)
    assert nat_bio["valid_pairs_h1"] == 1  # (Sep 1 -> Sep 2) only!
    assert nat_bio["valid_pairs_h7"] == 1  # (Sep 1 -> Sep 8) only!
    assert nat_bio["feasibility_tier"] == "tier1_primary"

    # Cross-district horizon pairs must be exact per-entity sums (2 * 1 = 2, no cross-district bleed)
    dist_bio = res[(res["target_name"] == "total_bio") & (res["grain"] == "district")].iloc[0]
    assert dist_bio["valid_pairs_h1"] == 2
    assert dist_bio["valid_pairs_h7"] == 2

    # age_18_greater at district grain (100% zeros in fixture) must be rejected for zero-inflation
    dist_a18 = res[(res["target_name"] == "age_18_greater") & (res["grain"] == "district")].iloc[0]
    assert dist_a18["feasibility_tier"] == "not_recommended_zero_inflated"

    # total_operations must be flagged coverage-confounded
    nat_ops = res[(res["target_name"] == "total_operations") & (res["grain"] == "national")].iloc[0]
    assert nat_ops["feasibility_tier"] == "not_recommended_primary_coverage_confounded"


def test_phase5_1_end_to_end_synthetic_leakage_and_reproducibility(tmp_path: Path) -> None:
    """Verify full Phase 5.1 pipeline on synthetic feature store: calendar coverage, leakage audit, reproducibility."""
    processed_dir = tmp_path / "data" / "processed"
    reports_dir = tmp_path / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)

    sparse_dates = [pd.Timestamp("2025-03-01"), pd.Timestamp("2025-06-01")]
    dense_dates = list(pd.date_range("2025-09-01", "2025-11-30", freq="D"))
    all_dates = sparse_dates + dense_dates

    bio_rows, demo_rows, enrol_rows = [], [], []
    for dt_idx, dt in enumerate(all_dates):
        for st, dist, pin in (("StateA", "Dist1", "110001"), ("StateB", "Dist2", "220001")):
            bio_rows.append((dt, st, dist, pin, 10 + dt_idx, 20 + dt_idx, st, dist, "b.csv", False, False))
            demo_rows.append((dt, st, dist, pin, 5, 15 + dt_idx, st, dist, "d.csv", False, False))
            enrol_rows.append((dt, st, dist, pin, 3, 2, 0 if dt_idx % 2 == 0 else 1, st, dist, "e.csv", False, False))

    pd.DataFrame(
        bio_rows,
        columns=["date", "state", "district", "pincode", "bio_age_5_17", "bio_age_17_", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"],
    ).to_parquet(processed_dir / "biometric_clean.parquet", index=False)
    pd.DataFrame(
        demo_rows,
        columns=["date", "state", "district", "pincode", "demo_age_5_17", "demo_age_17_", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"],
    ).to_parquet(processed_dir / "demographic_clean.parquet", index=False)
    pd.DataFrame(
        enrol_rows,
        columns=["date", "state", "district", "pincode", "age_0_5", "age_5_17", "age_18_greater", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"],
    ).to_parquet(processed_dir / "enrolment_clean.parquet", index=False)

    build_feature_store(processed_dir=processed_dir, reports_dir=reports_dir, chunk_size=500)
    fs_dir = processed_dir / "feature_store"
    out_dir = processed_dir / "forecasting"
    p5_reports = reports_dir / "phase5"

    res1 = run_phase5_1_pipeline(feature_store_dir=fs_dir, processed_dir=processed_dir, output_dir=out_dir, reports_dir=p5_reports)

    # August gap = 0 observed days
    cov_df = res1["temporal_coverage_df"]
    aug = cov_df[(cov_df["grain"] == "national") & (cov_df["period_regime"] == "gap_aug") & (cov_df["source_category"] == "all_union")].iloc[0]
    assert int(aug["observed_days"]) == 0
    assert int(aug["missing_days"]) == 31

    # Feature leakage audit checks
    feat_df = res1["feature_availability_df"].set_index("feature_name")
    assert bool(feat_df.loc["day_of_week", "available_at_origin_h7"]) is True
    assert feat_df.loc["total_bio_lag_1", "leakage_risk_level"] == "horizon_dependent_leakage_if_h_gt_1"
    assert bool(feat_df.loc["total_bio_lag_1", "available_at_origin_h1"]) is True
    assert bool(feat_df.loc["total_bio_lag_1", "available_at_origin_h7"]) is False
    assert bool(feat_df.loc["total_bio_lag_7", "available_at_origin_h7"]) is True
    assert feat_df.loc["district_reporting_days", "leakage_risk_level"] == "critical_full_period_future_leakage"
    assert feat_df.loc["active_pincodes", "leakage_risk_level"] == "critical_target_day_leakage"

    # Reproducibility check via CLI
    rc = main(["--processed-dir", str(processed_dir), "--reports-dir", str(p5_reports)])
    assert rc == 0
    pd.testing.assert_frame_equal(cov_df, pd.read_csv(out_dir / "temporal_coverage_summary.csv"))
    pd.testing.assert_frame_equal(res1["target_feasibility_df"], pd.read_csv(out_dir / "target_feasibility_summary.csv"))
    pd.testing.assert_frame_equal(res1["geographic_feasibility_df"], pd.read_csv(out_dir / "geographic_feasibility_summary.csv"))
    pd.testing.assert_frame_equal(res1["feature_availability_df"], pd.read_csv(out_dir / "feature_availability_audit.csv"))


def test_real_workspace_phase5_1_outputs_if_present() -> None:
    """Integration validation on real workspace Phase 5.1 deliverables when generated."""
    out_dir = PROJECT_ROOT / "data" / "processed" / "forecasting"
    rep_dir = PROJECT_ROOT / "reports" / "phase5"
    if not (out_dir / "target_feasibility_summary.csv").is_file():
        pytest.skip("Phase 5.1 outputs not generated yet")

    cov_df = pd.read_csv(out_dir / "temporal_coverage_summary.csv")
    aug = cov_df[(cov_df["grain"] == "national") & (cov_df["period_regime"] == "gap_aug") & (cov_df["source_category"] == "all_union")].iloc[0]
    assert int(aug["observed_days"]) == 0 and int(aug["longest_missing_run"]) == 31

    target_df = pd.read_csv(out_dir / "target_feasibility_summary.csv")
    assert len(target_df) == 33  # 11 targets x 3 grains
    dist_a18 = target_df[(target_df["target_name"] == "age_18_greater") & (target_df["grain"] == "district")].iloc[0]
    assert dist_a18["zero_pct"] > 70.0
    assert dist_a18["feasibility_tier"] == "not_recommended_zero_inflated"

    geo_df = pd.read_csv(out_dir / "geographic_feasibility_summary.csv")
    assert len(geo_df) == 1 + 36 + 807
    assert (geo_df["grain"] == "district").sum() == 807

    feat_df = pd.read_csv(out_dir / "feature_availability_audit.csv")
    assert "total_bio_rolling_mean_7" in set(feat_df["feature_name"])

    for md_name in (
        "phase5_1_forecasting_feasibility_report.md",
        "phase5_1_target_design.md",
        "phase5_1_validation_strategy.md",
    ):
        assert (rep_dir / md_name).is_file()
