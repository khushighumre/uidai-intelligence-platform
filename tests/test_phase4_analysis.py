"""Unit and integration tests for Phase 4 EDA, temporal, statistical, geographic, and outlier analysis."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.analysis_utils import (  # noqa: E402
    benjamini_hochberg,
    compute_descriptive_stats,
    safe_correlation,
    verify_phase3_inputs,
)
from src.analysis.geographic_analysis import compute_gini  # noqa: E402
from src.analysis.outlier_analysis import _detect_iqr_and_mad_outliers  # noqa: E402
from src.analysis.run_phase4 import main, run_phase4_pipeline  # noqa: E402
from src.analysis.statistical_analysis import (  # noqa: E402
    build_calendar_scaffold,
    moving_block_bootstrap_weekday_diff,
    run_december_exclusion_sensitivity,
)
from src.features.feature_store import build_feature_store  # noqa: E402


def _build_synthetic_feature_store(base: Path) -> tuple[Path, Path]:
    """Generate a synthetic Phase 2 -> Phase 3 feature store spanning Mar-Dec with an August gap."""
    processed_dir = base / "data" / "processed"
    reports_dir = base / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Sparse Mar-Jul dates + 25 consecutive Sep dates + 5 Dec dates (0 dates in August!)
    sparse_dates = [
        pd.Timestamp("2025-03-01"),
        pd.Timestamp("2025-04-01"),
        pd.Timestamp("2025-05-01"),
        pd.Timestamp("2025-06-01"),
        pd.Timestamp("2025-07-01"),
    ]
    dense_dates = list(pd.date_range("2025-09-01", "2025-09-25", freq="D")) + list(
        pd.date_range("2025-12-01", "2025-12-05", freq="D")
    )
    all_dates = sparse_dates + dense_dates

    # Two states with homonymous district "Bilaspur" to verify state qualification, plus 22 districts for Kruskal/outliers
    bio_rows, demo_rows, enrol_rows = [], [], []
    rng = np.random.default_rng(42)

    state_districts = [("StateA", f"DistA_{i}") for i in range(11)] + [("StateB", f"DistB_{i}") for i in range(11)]
    # Add homonymous district name "Bilaspur" in both StateA and StateB
    state_districts[0] = ("StateA", "Bilaspur")
    state_districts[11] = ("StateB", "Bilaspur")

    for d_idx, (st, dist) in enumerate(state_districts):
        scale = 10 if st == "StateA" else 30
        if d_idx == 21:
            scale = 500  # deliberate outlier district
        for dt_idx, dt in enumerate(all_dates):
            pin = f"{10 + (d_idx % 8)}0001"
            multi_flag = (d_idx % 5 == 0)
            b1 = int(scale * (2 + (dt_idx % 4)))
            b2 = int(scale * (3 + (dt_idx % 3)))
            d1 = int(scale * (1 + (dt_idx % 2)))
            d2 = int(scale * (5 + (dt_idx % 5)))
            e1 = int(scale * 2)
            e2 = int(scale * 1)
            e3 = int(scale * 1)
            if d_idx == 1 and dt_idx == 0:
                b1, b2 = 0, 0  # observed zero row
            bio_rows.append((dt, st, dist, pin, b1, b2, st, dist, "b.csv", False, multi_flag))
            demo_rows.append((dt, st, dist, pin, d1, d2, st, dist, "d.csv", False, multi_flag))
            if not (d_idx == 2 and dt_idx > 2):  # keep DistA_2 missing enrolment on later dates
                enrol_rows.append((dt, st, dist, pin, e1, e2, e3, st, dist, "e.csv", False, multi_flag))

    bio_cols = ["date", "state", "district", "pincode", "bio_age_5_17", "bio_age_17_", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"]
    demo_cols = ["date", "state", "district", "pincode", "demo_age_5_17", "demo_age_17_", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"]
    enrol_cols = ["date", "state", "district", "pincode", "age_0_5", "age_5_17", "age_18_greater", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"]

    pd.DataFrame(bio_rows, columns=bio_cols).to_parquet(processed_dir / "biometric_clean.parquet", index=False)
    pd.DataFrame(demo_rows, columns=demo_cols).to_parquet(processed_dir / "demographic_clean.parquet", index=False)
    pd.DataFrame(enrol_rows, columns=enrol_cols).to_parquet(processed_dir / "enrolment_clean.parquet", index=False)

    build_feature_store(processed_dir=processed_dir, reports_dir=reports_dir, chunk_size=500)
    return processed_dir, reports_dir


def test_descriptive_stats_and_zero_variance_correlation() -> None:
    s = pd.Series([10, 20, 30, 40, 100, np.nan])
    st = compute_descriptive_stats(s)
    assert st["count"] == 5
    assert st["missing_count"] == 1
    assert st["mean"] == pytest.approx(40.0)
    assert st["median"] == pytest.approx(30.0)
    assert st["p25"] == pytest.approx(20.0)
    assert st["p75"] == pytest.approx(40.0)
    assert st["iqr"] == pytest.approx(20.0)
    assert st["mad"] == pytest.approx(10.0)

    # Zero variance must return NaN safely without crashing
    const_x = pd.Series([5.0, 5.0, 5.0, 5.0])
    var_y = pd.Series([1.0, 2.0, 3.0, 4.0])
    res = safe_correlation(const_x, var_y, method="spearman")
    assert res["note"] == "zero_variance"
    assert np.isnan(res["r"])

    # Valid paired correlation ignores NaNs strictly
    px = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan])
    py = pd.Series([2.0, 4.0, 6.0, 8.0, 999.0])
    ok = safe_correlation(px, py, method="pearson")
    assert ok["n"] == 4
    assert ok["r"] == pytest.approx(1.0)


def test_benjamini_hochberg_and_gini() -> None:
    raw_p = [0.001, 0.04, 0.03, 0.50, np.nan]
    adj = benjamini_hochberg(raw_p)
    # m = 4 valid p-values sorted: 0.001 (r1), 0.03 (r2), 0.04 (r3), 0.50 (r4)
    # raw*4/rank: 0.004, 0.06, 0.053333 -> monotone min from right clips r2 to 0.053333, 0.50
    assert adj[0] == pytest.approx(0.004)
    assert adj[1] == pytest.approx(0.04 * 4 / 3)
    assert adj[2] == pytest.approx(0.04 * 4 / 3)
    assert adj[3] == pytest.approx(0.5)
    assert np.isnan(adj[4])

    assert compute_gini(np.array([10.0, 10.0, 10.0, 10.0])) == pytest.approx(0.0)
    assert compute_gini(np.array([0.0, 0.0, 0.0, 100.0])) == pytest.approx(0.75)


def test_verify_phase3_inputs_missing_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verify_phase3_inputs(tmp_path / "missing")


def test_phase4_end_to_end_synthetic_temporal_geo_and_reproducibility(tmp_path: Path) -> None:
    processed_dir, reports_dir = _build_synthetic_feature_store(tmp_path)

    res1 = run_phase4_pipeline(processed_dir=processed_dir, reports_dir=reports_dir)

    # 1. Temporal correctness: August 2025 must have 0 reporting dates & NA operations (NOT 0!)
    m_cov = res1["temporal_res"]["monthly_coverage_df"]
    aug = m_cov[m_cov["year_month"] == "2025-08"].iloc[0]
    assert int(aug["union_reporting_dates"]) == 0
    assert pd.isna(aug["total_operations"])

    # 2. State-qualified districts: both (StateA, Bilaspur) and (StateB, Bilaspur) preserved separately
    dist_eda = res1["district_eda_df"]
    assert len(dist_eda[dist_eda["district"] == "Bilaspur"]) == 2
    assert (dist_eda["pincode_multi_state_count"] > 0).sum() >= 4

    # 3. Outlier detected for deliberate extreme district DistB_10
    out_df = res1["outlier_res"]["outlier_df"]
    assert "DistB_10" in set(out_df["district"])

    # 4. Expected reports, CSVs, and 11 PNG figures generated
    assert len(res1["generated_figures"]) == 11
    for fig_path in res1["generated_figures"]:
        assert Path(fig_path).is_file() and Path(fig_path).stat().st_size > 0

    for csv_name in (
        "national_descriptive_statistics.csv",
        "state_descriptive_statistics.csv",
        "district_descriptive_statistics.csv",
        "category_distribution_statistics.csv",
        "correlation_results.csv",
        "hypothesis_test_results.csv",
        "outlier_results.csv",
        "reporting_coverage_statistics.csv",
    ):
        assert (processed_dir / "analysis" / csv_name).is_file()

    # 5. Reproducibility: second run produces identical numerical CSV tables
    snap_corr_1 = pd.read_csv(processed_dir / "analysis" / "correlation_results.csv")
    snap_hyp_1 = pd.read_csv(processed_dir / "analysis" / "hypothesis_test_results.csv")
    rc = main(["--processed-dir", str(processed_dir), "--reports-dir", str(reports_dir)])
    assert rc == 0
    snap_corr_2 = pd.read_csv(processed_dir / "analysis" / "correlation_results.csv")
    snap_hyp_2 = pd.read_csv(processed_dir / "analysis" / "hypothesis_test_results.csv")
    pd.testing.assert_frame_equal(snap_corr_1, snap_corr_2)
    pd.testing.assert_frame_equal(snap_hyp_1, snap_hyp_2)


def test_real_workspace_phase4_outputs_if_present() -> None:
    """Integration validation on the actual Phase 4 outputs when present."""
    analysis_dir = PROJECT_ROOT / "data" / "processed" / "analysis"
    p4_reports = PROJECT_ROOT / "reports" / "phase4"
    if not (analysis_dir / "correlation_results.csv").is_file():
        pytest.skip("Real Phase 4 outputs not generated yet")

    # Verify August 2025 has 0 reporting dates & NA operations
    cov_df = pd.read_csv(analysis_dir / "reporting_coverage_statistics.csv")
    aug = cov_df[cov_df["year_month"] == "2025-08"].iloc[0]
    assert int(aug["union_reporting_dates"]) == 0
    assert pd.isna(aug["total_operations"])

    # Verify BH FDR monotonicity and range [0, 1] and Phase 4.1 integrity fixes
    hyp_df = pd.read_csv(analysis_dir / "hypothesis_test_results.csv")
    assert ((hyp_df["fdr_adjusted_p_value_family"] >= hyp_df["raw_p_value"] - 1e-12) | hyp_df["raw_p_value"].isna()).all()
    assert (hyp_df["fdr_adjusted_p_value_family"].dropna() <= 1.0).all()

    # Phase 4.1 & 4.2: descriptive regime & source-coverage diagnostics must have NaN p-values and not inflate family_size
    regime_rows = hyp_df[hyp_df["family_name"] == "descriptive_reporting_regime_only"]
    assert len(regime_rows) == 4
    assert regime_rows["raw_p_value"].isna().all()
    assert (regime_rows["family_size"] == 0).all()

    fisher_retired = hyp_df[hyp_df["family_name"] == "descriptive_source_coverage_only"]
    assert len(fisher_retired) == 2
    assert (fisher_retired["audit_status"] == "descriptive_only_serially_dependent_runs").all()
    assert fisher_retired["raw_p_value"].isna().all()
    assert (fisher_retired["family_size"] == 0).all()

    active_hyp = hyp_df[hyp_df["raw_p_value"].notna()]
    assert len(active_hyp) == 10

    wk_rows = hyp_df[hyp_df["family_name"] == "temporal_weekday_block_bootstrap"]
    assert len(wk_rows) == 4
    assert (wk_rows["effect_size_metric"] == "median_diff_95pct_equal_tailed_mean_centered_ci").all()
    assert wk_rows["interpretation"].str.contains("equal-tailed 95% CI=").all()
    assert wk_rows["interpretation"].str.contains("p_eq=").all()
    assert wk_rows["interpretation"].str.contains("symmetric 95% CI=").all()
    assert wk_rows["interpretation"].str.contains("p_sym=").all()
    assert wk_rows["interpretation"].str.contains("obs-centered=").all()
    assert wk_rows["interpretation"].str.contains("perc=").all()

    wk_ops_row = hyp_df[hyp_df["test_id"] == "sep_dec_weekday_vs_weekend_total_operations"].iloc[0]
    assert wk_ops_row["raw_p_value"] > 0.05
    assert "equal-tailed 95% CI=[-" in str(wk_ops_row["interpretation"])

    wk_demo_row = hyp_df[hyp_df["test_id"] == "sep_dec_weekday_vs_weekend_total_demo"].iloc[0]
    assert wk_demo_row["fdr_adjusted_p_value_family"] < 0.05
    assert "equal-tailed 95% CI=[" in str(wk_demo_row["interpretation"])

    corr_df = pd.read_csv(analysis_dir / "correlation_results.csv")
    within_corr = corr_df[corr_df["family_name"] == "within_district_temporal_correlations"]
    assert len(within_corr) == 12
    assert (within_corr["inference_status"] == "exploratory_cross_state_dependence_remains").all()
    nat_corr = corr_df[corr_df["analysis_scope"] == "national_daily_sep_dec"]
    assert (nat_corr["inference_status"] == "exploratory_serial_autocorrelation").all()

    # Phase 4.1: verify outlier threshold direction and Pune detection flags in report
    out_df = pd.read_csv(analysis_dir / "outlier_results.csv")
    upper_rows = out_df[out_df["outlier_direction"] == "upper"]
    lower_rows = out_df[out_df["outlier_direction"] == "lower"]
    assert (upper_rows["observed_value"] > upper_rows["threshold"]).all()
    assert (lower_rows["observed_value"] < lower_rows["threshold"]).all()

    out_md = (p4_reports / "phase4_outlier_analysis.md").read_text(encoding="utf-8")
    assert "Outlier Detection Flags" in out_md
    pune_line = [ln for ln in out_md.splitlines() if "| Maharashtra | Pune |" in ln][0]
    assert "MAD_modified_z_gt_3.5" in pune_line

    # Verify all 11 figures and reports exist
    assert len(list((p4_reports / "figures").glob("*.png"))) == 11
    for md_name in (
        "phase4_input_audit.md",
        "phase4_eda_report.md",
        "phase4_temporal_analysis.md",
        "phase4_statistical_analysis.md",
        "phase4_geographic_analysis.md",
        "phase4_outlier_analysis.md",
        "phase4_research_findings.md",
        "phase4_methodology_and_limitations.md",
        "phase4_1_statistical_integrity_audit.md",
        "phase4_2_final_inferential_validation.md",
        "phase4_3_bootstrap_inference_validation.md",
        "phase4_4_final_bootstrap_calendar_audit.md",
    ):
        assert (p4_reports / md_name).is_file()


def test_outlier_threshold_direction_both_tails() -> None:
    """Verify upper and lower MAD/IQR thresholds and direction-aware flags."""
    df = pd.DataFrame(
        {
            "state": ["S"] * 12,
            "district": [f"D{i}" for i in range(12)],
            "metric_x": [1.0, 100.0, 101.0, 100.0, 99.0, 100.0, 101.0, 100.0, 99.0, 100.0, 101.0, 500.0],
            "cov": [30] * 12,
            "pincode_multi_state_count": [0] * 12,
        }
    )
    rows = _detect_iqr_and_mad_outliers(df, "metric_x", "test_cat", "test_ref", "cov")
    by_dist = {(r["district"], r["detection_method"]): r for r in rows}
    assert by_dist[("D0", "MAD_modified_z_gt_3.5")]["outlier_direction"] == "lower"
    assert by_dist[("D0", "MAD_modified_z_gt_3.5")]["observed_value"] < by_dist[("D0", "MAD_modified_z_gt_3.5")]["threshold"]
    assert by_dist[("D11", "MAD_modified_z_gt_3.5")]["outlier_direction"] == "upper"
    assert by_dist[("D11", "MAD_modified_z_gt_3.5")]["observed_value"] > by_dist[("D11", "MAD_modified_z_gt_3.5")]["threshold"]


def test_moving_block_bootstrap_weekday_diagnostics() -> None:
    """Verify moving-block bootstrap centering consistency, missing-date handling, and determinism."""
    dates = pd.date_range("2025-09-01", "2025-10-30", freq="D")
    is_wknd = pd.Series(dates.dayofweek >= 5)
    # Autocorrelated AR(1)-like signal with missing days left as NaN (never zero-filled)
    vals = np.zeros(len(dates))
    rng = np.random.default_rng(7)
    for i in range(1, len(dates)):
        vals[i] = 0.7 * vals[i - 1] + rng.normal(0, 1)
    vals += 100.0
    vals[10:15] = np.nan  # clustered multi-day outage
    r1 = moving_block_bootstrap_weekday_diff(pd.Series(vals), is_wknd, block_length=7, n_boot=500, seed=42)
    r2 = moving_block_bootstrap_weekday_diff(pd.Series(vals), is_wknd, block_length=7, n_boot=500, seed=42)
    assert r1 == r2
    assert r1["centering_method"] == "mean_centered_equal_tailed_e_eq_b_minus_mean_b"
    assert r1["n_obs"] == len(dates) - 5
    assert r1["n_weekday"] + r1["n_weekend"] == r1["n_obs"]
    assert r1["med_weekday"] > 90.0 and r1["med_weekend"] > 90.0  # missing dates were NOT turned into 0
    assert r1["acf_lag1"] > 0.3
    assert r1["n_eff"] < r1["n_obs"]
    assert r1["p_value"] == r1["p_value_eq"]
    assert r1["p_value_eq"] > 0.05
    assert r1["p_value_sym"] > 0.05
    # Verify equal-tailed CI aligns with p_value_eq (and 0 in CI iff p_eq >= ~0.05):
    assert (r1["ci_low"] <= 0.0 <= r1["ci_high"])
    assert (r1["sym_ci_low"] <= 0.0 <= r1["sym_ci_high"])
    assert (r1["sym_ci_high"] - r1["med_diff"]) == pytest.approx(r1["med_diff"] - r1["sym_ci_low"])
    # Mean-centered equal-tailed pivotal CI derives from e* = b* - mean(b*):
    assert r1["ci_low"] == pytest.approx(r1["med_diff"] + r1["boot_mean"] - r1["perc_ci_high"])
    assert r1["ci_high"] == pytest.approx(r1["med_diff"] + r1["boot_mean"] - r1["perc_ci_low"])
    # Obs-centered basic CI derives from e* = b* - obs_diff:
    assert r1["basic_obs_ci_low"] == pytest.approx(2.0 * r1["med_diff"] - r1["perc_ci_high"])
    assert r1["basic_obs_ci_high"] == pytest.approx(2.0 * r1["med_diff"] - r1["perc_ci_low"])
    assert r1["boot_bias"] == pytest.approx(r1["boot_mean"] - r1["med_diff"])


def test_december_exclusion_91_day_calendar_scaffold() -> None:
    """Verify Sep 1-Nov 30 scaffold is exactly 91 days, preserves Nov 30 as NaN (Sunday), and does not zero-fill."""
    obs_dates = [d for d in pd.date_range("2025-09-01", "2025-11-29", freq="D") if d.day != 15]
    nat_df = pd.DataFrame(
        {
            "date": obs_dates,
            "total_bio": [100.0 + i for i in range(len(obs_dates))],
            "total_demo": [200.0 + (20.0 if d.dayofweek < 5 else 0.0) for d in obs_dates],
            "total_enroll": [50.0 + i * 0.5 for i in range(len(obs_dates))],
            "total_operations": [350.0 + i for i in range(len(obs_dates))],
        }
    )
    cal = build_calendar_scaffold(nat_df, "2025-09-01", "2025-11-30")
    assert len(cal) == 91
    assert cal["date"].tolist() == list(pd.date_range("2025-09-01", "2025-11-30", freq="D"))
    assert (cal["is_weekend"] == (cal["date"].dt.dayofweek >= 5)).all()
    nov30 = cal[cal["date"] == pd.Timestamp("2025-11-30")].iloc[0]
    assert bool(nov30["is_weekend"]) is True
    assert pd.isna(nov30["total_operations"])
    assert int(cal["total_operations"].isna().sum()) == 4  # Sep 15, Oct 15, Nov 15, and trailing Nov 30

    sens1 = run_december_exclusion_sensitivity(nat_df, block_length=7, n_boot=300, seed=42)
    sens2 = run_december_exclusion_sensitivity(nat_df, block_length=7, n_boot=300, seed=42)
    pd.testing.assert_frame_equal(sens1, sens2)
    assert (sens1["calendar_days"] == 91).all()
    assert (sens1["n_obs"] == len(obs_dates)).all()
    assert ((sens1["p_eq"] >= sens1["p_eq"].min()) & (sens1["fdr_p_eq_family4"] >= sens1["p_eq"] - 1e-12)).all()


def test_fdr_excludes_descriptive_nan_rows() -> None:
    """Verify BH adjustment ignores NaN descriptive rows and matches manual calculation."""
    raw = [np.nan, 0.01, 0.04, np.nan]
    adj = benjamini_hochberg(raw)
    assert np.isnan(adj[0]) and np.isnan(adj[3])
    assert adj[1] == pytest.approx(0.02)
    assert adj[2] == pytest.approx(0.04)
