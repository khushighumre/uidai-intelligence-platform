"""Unit and integration tests for Phase 3 unified aggregation and feature store."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_store import build_feature_store, main  # noqa: E402
from src.features.temporal_features import add_temporal_features  # noqa: E402


def _create_synthetic_phase2_parquets(processed_dir: Path) -> None:
    """Create deterministic Phase 2 cleaned Parquets covering collisions, zeros, gaps, and multi-district isolation."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 16 contiguous days (2025-09-01..2025-09-16) for District A in Karnataka,
    # plus sparse days and a zero-total day for District B in Maharashtra,
    # plus District C (enrolment missing completely on all days).
    dates_16 = pd.date_range("2025-09-01", "2025-09-16", freq="D")

    bio_rows = []
    demo_rows = []
    enrol_rows = []

    for i, dt in enumerate(dates_16):
        # District A: 2 collision rows on same pincode 560001 on day 0, then 1 row/day
        if i == 0:
            bio_rows.append((dt, "Karnataka", "Bengaluru", "560001", 10, 20, "Karnataka", "Bangalore", "f1.csv", False, False))
            bio_rows.append((dt, "Karnataka", "Bengaluru", "560001", 5, 15, "Karnataka", "Bengaluru", "f1.csv", False, False))
            # Shared pincode 560001 in demographic too -> active_pincodes must NOT double-count 560001!
            demo_rows.append((dt, "Karnataka", "Bengaluru", "560001", 4, 6, "Karnataka", "Bengaluru", "d1.csv", False, False))
            # Second active pincode 560002 only in enrolment -> total active_pincodes = 2
            enrol_rows.append((dt, "Karnataka", "Bengaluru", "560002", 2, 3, 5, "Karnataka", "Bengaluru", "e1.csv", False, False))
        else:
            # Deterministic increasing series 100 + 10*i for enrolment so rolling means/stds are exact
            bio_rows.append((dt, "Karnataka", "Bengaluru", "560001", 10 + i, 20 + i, "Karnataka", "Bengaluru", "f1.csv", False, False))
            demo_rows.append((dt, "Karnataka", "Bengaluru", "560001", 2 + i, 8 + i, "Karnataka", "Bengaluru", "d1.csv", False, False))
            enrol_rows.append((dt, "Karnataka", "Bengaluru", "560001", 10 * i, 5, 5, "Karnataka", "Bengaluru", "e1.csv", False, False))

    # District B (Maharashtra, Pune):
    # - 2025-09-01: observed zero biometric (total=0), unobserved demographic & enrolment -> active_pincodes=0
    # - 2025-09-05: biometric=10, enrolment=0 (observed zero denominator -> ratio NaN!)
    # - 2025-09-10: biometric & enrolment positive, multi-state pincode True
    bio_rows.append((pd.Timestamp("2025-09-01"), "Maharashtra", "Pune", "411001", 0, 0, "Maharashtra", "Pune", "f1.csv", False, False))
    bio_rows.append((pd.Timestamp("2025-09-05"), "Maharashtra", "Pune", "411001", 4, 6, "Maharashtra", "Pune", "f1.csv", False, False))
    enrol_rows.append((pd.Timestamp("2025-09-05"), "Maharashtra", "Pune", "411001", 0, 0, 0, "Maharashtra", "Pune", "e1.csv", False, False))
    bio_rows.append((pd.Timestamp("2025-09-10"), "Maharashtra", "Pune", "411001", 3, 7, "Maharashtra", "Pune", "f1.csv", False, True))
    enrol_rows.append((pd.Timestamp("2025-09-10"), "Maharashtra", "Pune", "411002", 1, 2, 2, "Maharashtra", "Pune", "e1.csv", False, False))

    # District C (Bihar, Patna): demographic only (never observed in biometric or enrolment!)
    demo_rows.append((pd.Timestamp("2025-09-02"), "Bihar", "Patna", "800001", 3, 7, "Bihar", "Patna", "d1.csv", False, False))

    bio_cols = ["date", "state", "district", "pincode", "bio_age_5_17", "bio_age_17_", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"]
    demo_cols = ["date", "state", "district", "pincode", "demo_age_5_17", "demo_age_17_", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"]
    enrol_cols = ["date", "state", "district", "pincode", "age_0_5", "age_5_17", "age_18_greater", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"]

    pd.DataFrame(bio_rows, columns=bio_cols).to_parquet(processed_dir / "biometric_clean.parquet", index=False)
    pd.DataFrame(demo_rows, columns=demo_cols).to_parquet(processed_dir / "demographic_clean.parquet", index=False)
    pd.DataFrame(enrol_rows, columns=enrol_cols).to_parquet(processed_dir / "enrolment_clean.parquet", index=False)


def test_full_phase3_pipeline_synthetic_and_reconciliation(tmp_path: Path) -> None:
    processed_dir = tmp_path / "data" / "processed"
    reports_dir = tmp_path / "reports"
    _create_synthetic_phase2_parquets(processed_dir)

    res = build_feature_store(processed_dir=processed_dir, reports_dir=reports_dir, chunk_size=5)

    # Check all 12 per-category aggregated files exist & reopen cleanly
    agg_dir = processed_dir / "aggregated"
    for cat in ("biometric", "demographic", "enrolment"):
        for grain in ("pincode_daily", "district_daily", "state_daily", "national_daily"):
            p = agg_dir / f"{cat}_{grain}.parquet"
            assert p.is_file()
            assert len(pd.read_parquet(p)) > 0

    # Check all 5 unified feature store files and 7 reports exist
    fs_dir = processed_dir / "feature_store"
    for fname in (
        "district_daily_features.parquet",
        "state_daily_features.parquet",
        "national_daily_features.parquet",
        "district_summary_features.parquet",
        "district_calendar_features.parquet",
    ):
        assert (fs_dir / fname).is_file()
    for rpt in (
        "phase3_aggregation_report.md",
        "phase3_feature_dictionary.csv",
        "phase3_reconciliation_report.csv",
        "phase3_coverage_report.csv",
        "phase3_geographic_report.md",
        "phase3_temporal_feature_report.md",
        "phase3_data_quality_report.md",
    ):
        assert (reports_dir / rpt).is_file()

    # Check collision summing on Bengaluru day 0 (2025-09-01): 10+5=15, 20+15=35 -> total_bio=50
    bio_pin = pd.read_parquet(agg_dir / "biometric_pincode_daily.parquet")
    day0_pin = bio_pin[(bio_pin["date"] == "2025-09-01") & (bio_pin["district"] == "Bengaluru")].iloc[0]
    assert int(day0_pin["bio_age_5_17"]) == 15
    assert int(day0_pin["bio_age_17_"]) == 35
    assert int(day0_pin["total_bio"]) == 50
    assert int(day0_pin["raw_record_count"]) == 2
    assert int(day0_pin["collision_count"]) == 1

    # Check active_pincodes exact union on Bengaluru day 0: 560001 (bio+demo) + 560002 (enroll) = 2 distinct!
    dist_df = res["tables"]["district_daily_features.parquet"]
    blr_d0 = dist_df[(dist_df["date"] == "2025-09-01") & (dist_df["district"] == "Bengaluru")].iloc[0]
    assert int(blr_d0["active_pincodes"]) == 2
    assert int(blr_d0["total_operations"]) == 50 + 10 + 10  # bio=50, demo=10, enroll=10
    assert bool(blr_d0["all_sources_observed"]) is True
    assert float(blr_d0["bio_to_enroll_ratio"]) == pytest.approx(5.0)
    assert float(blr_d0["child_enrollment_share"]) == pytest.approx(0.2)
    assert float(blr_d0["school_age_enrollment_share"]) == pytest.approx(0.3)
    assert float(blr_d0["adult_enrollment_share"]) == pytest.approx(0.5)
    assert float(blr_d0["enroll_per_active_pincode"]) == pytest.approx(5.0)

    # Check missing vs observed zero distinction on Pune 2025-09-01 and 2025-09-05
    pune_d0 = dist_df[(dist_df["date"] == "2025-09-01") & (dist_df["district"] == "Pune")].iloc[0]
    assert bool(pune_d0["biometric_observed"]) is True
    assert int(pune_d0["total_bio"]) == 0
    assert int(pune_d0["active_pincodes"]) == 0
    assert bool(pune_d0["demographic_observed"]) is False
    assert pd.isna(pune_d0["total_demo"])
    assert pd.isna(pune_d0["total_enroll"])
    assert pd.isna(pune_d0["total_operations_all_sources"])
    assert pd.isna(pune_d0["bio_to_enroll_ratio"])

    pune_d5 = dist_df[(dist_df["date"] == "2025-09-05") & (dist_df["district"] == "Pune")].iloc[0]
    assert int(pune_d5["total_enroll"]) == 0
    assert pd.isna(pune_d5["bio_to_enroll_ratio"])  # zero denominator -> NaN
    assert pd.isna(pune_d5["child_enrollment_share"])  # zero denominator -> NaN

    # Check outer join retained Patna (demographic only)
    patna = dist_df[dist_df["district"] == "Patna"]
    assert len(patna) == 1
    assert bool(patna.iloc[0]["demographic_observed"]) is True
    assert bool(patna.iloc[0]["biometric_observed"]) is False
    assert pd.isna(patna.iloc[0]["total_bio"])

    # Check temporal features on Bengaluru day 15 (2025-09-16, i=15)
    # Earlier days i=1..14 had total_enroll = 10*i + 10 = 20, 30, ..., 150; day 0 (i=0) had 10.
    # For 2025-09-16 (i=15): lag_1 = 150, lag_7 = 10*(15-7)+10 = 90, lag_14 = 10*(15-14)+10 = 20.
    # rolling_mean_7 = mean(90, 100, 110, 120, 130, 140, 150) = 120.0
    blr_d15 = dist_df[(dist_df["date"] == "2025-09-16") & (dist_df["district"] == "Bengaluru")].iloc[0]
    assert blr_d15["total_enroll_lag_1"] == pytest.approx(150.0)
    assert blr_d15["total_enroll_lag_7"] == pytest.approx(90.0)
    assert blr_d15["total_enroll_lag_14"] == pytest.approx(20.0)
    assert blr_d15["total_enroll_rolling_mean_7"] == pytest.approx(120.0)
    assert blr_d15["total_enroll_rolling_mean_14"] == pytest.approx(85.0)
    assert int(blr_d15["day_of_week"]) == 1  # Tuesday
    assert blr_d15["day_name"] == "Tuesday"
    assert bool(blr_d15["is_weekend"]) is False

    # Check calendar completion: 3 districts x 16 days = 48 rows
    cal_df = res["tables"]["district_calendar_features.parquet"]
    assert len(cal_df) == 48
    assert int(cal_df["any_source_observed"].sum()) == 20  # 16 BLR + 3 Pune + 1 Patna
    assert cal_df.loc[~cal_df["any_source_observed"], "total_operations"].isna().all()

    # Check district summary excludes unreported days from averages & preserves NA when source never observed
    summ_df = res["tables"]["district_summary_features.parquet"]
    assert len(summ_df) == 3
    patna_sum = summ_df[summ_df["district"] == "Patna"].iloc[0]
    assert int(patna_sum["active_reporting_days"]) == 1
    assert int(patna_sum["enrolment_observed_days"]) == 0
    assert pd.isna(patna_sum["total_enroll_sum"])
    assert pd.isna(patna_sum["enroll_daily_mean"])
    assert int(patna_sum["total_demo_sum"]) == 10
    assert float(patna_sum["demo_daily_mean"]) == pytest.approx(10.0)

    # Check reconciliation passed across all scopes
    recon_df = pd.read_csv(reports_dir / "phase3_reconciliation_report.csv")
    assert bool(recon_df["all_grains_reconciled"].all()) is True


def test_no_future_leakage_and_district_isolation() -> None:
    """Prove mutating future dates leaves historical features identical and districts never bleed."""
    dates = pd.date_range("2025-09-01", "2025-09-12", freq="D")
    rows = []
    for i, dt in enumerate(dates):
        rows.append({"date": dt, "state": "StateA", "district": "Dist1", "total_enroll": 100 + i, "total_bio": 50, "total_demo": 25})
        rows.append({"date": dt, "state": "StateB", "district": "Dist2", "total_enroll": 9999, "total_bio": 8888, "total_demo": 7777})
    df_orig = pd.DataFrame(rows)

    # Perturb the final 3 days of Dist1 massively
    df_future_perturbed = df_orig.copy()
    mask_future = (df_future_perturbed["district"] == "Dist1") & (df_future_perturbed["date"] >= "2025-09-10")
    df_future_perturbed.loc[mask_future, "total_enroll"] = 9_999_999

    out_orig = add_temporal_features(df_orig, calendar_complete=True)
    out_pert = add_temporal_features(df_future_perturbed, calendar_complete=True)

    # Features prior to 2025-09-10 must be 100% identical!
    before_orig = out_orig[(out_orig["district"] == "Dist1") & (out_orig["date"] < "2025-09-10")].reset_index(drop=True)
    before_pert = out_pert[(out_pert["district"] == "Dist1") & (out_pert["date"] < "2025-09-10")].reset_index(drop=True)
    pd.testing.assert_frame_equal(before_orig, before_pert)

    # Even on 2025-09-10 itself, shifted features only see <= 2025-09-09 so must match!
    on_cutoff_orig = out_orig[(out_orig["district"] == "Dist1") & (out_orig["date"] == "2025-09-10")].reset_index(drop=True)
    on_cutoff_pert = out_pert[(out_pert["district"] == "Dist1") & (out_pert["date"] == "2025-09-10")].reset_index(drop=True)
    for col in ("total_enroll_lag_1", "total_enroll_lag_7", "total_enroll_rolling_mean_7", "total_enroll_rolling_std_7"):
        assert on_cutoff_orig[col].iloc[0] == pytest.approx(on_cutoff_pert[col].iloc[0])

    # Dist2 first row must have NaN lag_1 (isolated from Dist1)
    d2_first = out_orig[out_orig["district"] == "Dist2"].iloc[0]
    assert pd.isna(d2_first["total_enroll_lag_1"])
    assert pd.isna(d2_first["total_enroll_rolling_mean_7"])


def test_repeatability_and_cli(tmp_path: Path) -> None:
    processed_dir = tmp_path / "data" / "processed"
    reports_dir = tmp_path / "reports"
    _create_synthetic_phase2_parquets(processed_dir)

    rc1 = main(["--processed-dir", str(processed_dir), "--reports-dir", str(reports_dir), "--chunk-size", "4"])
    assert rc1 == 0
    snap1 = pd.read_parquet(processed_dir / "feature_store" / "district_daily_features.parquet")

    rc2 = main(["--processed-dir", str(processed_dir), "--reports-dir", str(reports_dir), "--chunk-size", "4"])
    assert rc2 == 0
    snap2 = pd.read_parquet(processed_dir / "feature_store" / "district_daily_features.parquet")
    pd.testing.assert_frame_equal(snap1, snap2)


def test_real_workspace_phase3_outputs_if_present() -> None:
    """Integration verification on the actual Phase 3 Parquet and report artifacts."""
    fs_dir = PROJECT_ROOT / "data" / "processed" / "feature_store"
    agg_dir = PROJECT_ROOT / "data" / "processed" / "aggregated"
    reports_dir = PROJECT_ROOT / "reports"

    if not (fs_dir / "district_daily_features.parquet").is_file():
        pytest.skip("Real Phase 3 feature store outputs not generated yet")

    recon_df = pd.read_csv(reports_dir / "phase3_reconciliation_report.csv")
    assert bool(recon_df["all_grains_reconciled"].all()) is True

    dict_df = pd.read_csv(reports_dir / "phase3_feature_dictionary.csv")
    documented_fields = set(dict_df["Field"])

    dist_daily = pd.read_parquet(fs_dir / "district_daily_features.parquet")
    state_daily = pd.read_parquet(fs_dir / "state_daily_features.parquet")
    nat_daily = pd.read_parquet(fs_dir / "national_daily_features.parquet")
    dist_summary = pd.read_parquet(fs_dir / "district_summary_features.parquet")
    dist_cal = pd.read_parquet(fs_dir / "district_calendar_features.parquet")

    assert not dist_daily.duplicated(subset=["date", "state", "district"]).any()
    assert not state_daily.duplicated(subset=["date", "state"]).any()
    assert not nat_daily.duplicated(subset=["date"]).any()
    assert not dist_summary.duplicated(subset=["state", "district"]).any()
    assert not dist_cal.duplicated(subset=["date", "state", "district"]).any()

    # Check every feature in district_daily and district_summary is documented in the feature dictionary
    for col in set(dist_daily.columns) | set(dist_summary.columns) | set(dist_cal.columns):
        assert col in documented_fields, f"Undocumented feature column: {col}"

    # Reopen all 12 aggregated category Parquets
    for cat in ("biometric", "demographic", "enrolment"):
        for grain in ("pincode_daily", "district_daily", "state_daily", "national_daily"):
            df_agg = pd.read_parquet(agg_dir / f"{cat}_{grain}.parquet")
            assert len(df_agg) > 0
