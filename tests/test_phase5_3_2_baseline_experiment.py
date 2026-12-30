from __future__ import annotations

import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

from src.forecasting.baseline_experiment import (
    BASELINE_ORDER,
    MIN_COVERAGE_ELIGIBILITY_PCT,
    _build_history_lookup,
    compute_split_metrics,
    generate_baseline_predictions,
    get_baseline_suite,
    run_phase5_3_2_baseline_experiments,
    select_validation_baselines,
)
from src.forecasting.baselines import (
    DayOfWeekMedianBaseline,
    ExpandingMeanBaseline,
    ExpandingMedianBaseline,
    LastObservationBaseline,
    SeasonalNaiveLag7Baseline,
)
from src.forecasting.dataset_builder import build_forecasting_dataset_from_frames
from src.forecasting.split_generator import get_test_eval_mask, get_validation_eval_mask


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_feature_store(base_dir: Path) -> Path:
    """Create a minimal Phase 3 feature-store tree spanning Sep-Dec 2025 with realistic gaps and zeros."""
    processed_dir = base_dir / "processed"
    fs_dir = processed_dir / "feature_store"
    fs_dir.mkdir(parents=True, exist_ok=True)

    all_dates = pd.date_range("2025-09-01", "2025-12-31", freq="D")
    # Leave deterministic calendar gaps including Nov 20-23 (triggers missing lag-7 anchors) and Dec 14-15
    gap_dates = {
        pd.Timestamp("2025-10-12"),
        pd.Timestamp("2025-11-20"),
        pd.Timestamp("2025-11-21"),
        pd.Timestamp("2025-11-22"),
        pd.Timestamp("2025-12-14"),
        pd.Timestamp("2025-12-15"),
    }
    obs_dates = [d for d in all_dates if d not in gap_dates]

    def _series_values(dates: list[pd.Timestamp], base: float, amp: float, zero_date: pd.Timestamp | None = None) -> tuple[list[float], list[float]]:
        bio, demo = [], []
        for idx, d in enumerate(dates):
            if zero_date is not None and d == zero_date:
                bio.append(0.0)
                demo.append(0.0)
            else:
                dow_boost = 20.0 if d.dayofweek < 5 else -15.0
                bio.append(float(max(1.0, base + amp * (idx % 7) + dow_boost)))
                demo.append(float(max(1.0, base * 1.4 + amp * ((idx + 2) % 7) + dow_boost)))
        return bio, demo

    d1_bio, d1_demo = _series_values(obs_dates, base=120.0, amp=10.0, zero_date=pd.Timestamp("2025-11-15"))
    d2_bio, d2_demo = _series_values(obs_dates, base=80.0, amp=5.0)

    dist_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": obs_dates,
                    "state": "TestState",
                    "district": "DistrictA",
                    "total_bio": d1_bio,
                    "total_demo": d1_demo,
                    "biometric_observed": True,
                    "demographic_observed": True,
                }
            ),
            pd.DataFrame(
                {
                    "date": obs_dates,
                    "state": "TestState",
                    "district": "DistrictB",
                    "total_bio": d2_bio,
                    "total_demo": d2_demo,
                    "biometric_observed": True,
                    "demographic_observed": True,
                }
            ),
        ],
        ignore_index=True,
    )
    state_df = (
        dist_df.groupby(["date", "state"], as_index=False)[["total_bio", "total_demo"]]
        .sum()
        .assign(biometric_observed=True, demographic_observed=True)
    )
    nat_df = (
        dist_df.groupby(["date"], as_index=False)[["total_bio", "total_demo"]]
        .sum()
        .assign(biometric_observed=True, demographic_observed=True)
    )
    summary_df = pd.DataFrame(
        {
            "state": ["TestState", "TestState"],
            "district": ["DistrictA", "DistrictB"],
        }
    )

    nat_df.to_parquet(fs_dir / "national_daily_features.parquet", index=False)
    state_df.to_parquet(fs_dir / "state_daily_features.parquet", index=False)
    dist_df.to_parquet(fs_dir / "district_daily_features.parquet", index=False)
    summary_df.to_parquet(fs_dir / "district_summary_features.parquet", index=False)
    return processed_dir


# ---------------------------------------------------------------------------
# A. Baseline prediction correctness
# ---------------------------------------------------------------------------


def test_five_baselines_exact_predictions() -> None:
    # Build deterministic daily history up to 2025-11-10 (Monday)
    # 2025-11-03 (Mon)=10, Nov 4=20, Nov 9 (Sun)=30, Nov 10 (Mon)=40
    idx = pd.to_datetime(["2025-11-03", "2025-11-04", "2025-11-09", "2025-11-10"])
    hist = pd.Series([10.0, 20.0, 30.0, 40.0], index=idx)
    origin = pd.Timestamp("2025-11-10")

    # h=1 -> target_date = 2025-11-11 (Tuesday, lag-7 anchor = 2025-11-04 -> 20.0)
    assert LastObservationBaseline().predict_one(hist, origin, 1, "total_bio", "G1").y_pred == pytest.approx(40.0)
    assert ExpandingMeanBaseline().predict_one(hist, origin, 1, "total_bio", "G1").y_pred == pytest.approx(25.0)
    assert ExpandingMedianBaseline().predict_one(hist, origin, 1, "total_bio", "G1").y_pred == pytest.approx(25.0)
    # Target date 2025-11-11 is Tuesday (dayofweek=1); only Tuesday in hist is Nov 4 (20.0)
    assert DayOfWeekMedianBaseline().predict_one(hist, origin, 1, "total_bio", "G1").y_pred == pytest.approx(20.0)
    assert SeasonalNaiveLag7Baseline().predict_one(hist, origin, 1, "total_bio", "G1").y_pred == pytest.approx(20.0)

    # h=7 -> target_date = 2025-11-17 (Monday, lag-7 anchor = 2025-11-10 -> 40.0)
    assert LastObservationBaseline().predict_one(hist, origin, 7, "total_bio", "G1").y_pred == pytest.approx(40.0)
    # Target date 2025-11-17 is Monday (dayofweek=0); Mondays in hist are Nov 3 (10) & Nov 10 (40) -> median 25.0
    assert DayOfWeekMedianBaseline().predict_one(hist, origin, 7, "total_bio", "G1").y_pred == pytest.approx(25.0)
    assert SeasonalNaiveLag7Baseline().predict_one(hist, origin, 7, "total_bio", "G1").y_pred == pytest.approx(40.0)


# ---------------------------------------------------------------------------
# B. Leakage & chronological split isolation
# ---------------------------------------------------------------------------


def test_stage1_history_lookup_excludes_december_and_future_mutations(tmp_path: Path) -> None:
    processed_dir = _make_synthetic_feature_store(tmp_path)
    fs_dir = processed_dir / "feature_store"
    nat_df = pd.read_parquet(fs_dir / "national_daily_features.parquet")
    st_df = pd.read_parquet(fs_dir / "state_daily_features.parquet")
    dist_df = pd.read_parquet(fs_dir / "district_daily_features.parquet")
    all_dists = pd.read_parquet(fs_dir / "district_summary_features.parquet")

    df1, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)
    val_mask1 = get_validation_eval_mask(df1)
    hist_map1 = _build_history_lookup(df1, max_date_exclusive="2025-12-01")

    for series in hist_map1.values():
        assert (series.index < pd.Timestamp("2025-12-01")).all()

    preds1 = generate_baseline_predictions(df1[val_mask1], hist_map1, get_baseline_suite(), "validation")

    # Mutate every December observation dramatically and verify Stage 1 predictions are invariant
    dist_mut = dist_df.copy()
    dec_mask = pd.to_datetime(dist_mut["date"]) >= pd.Timestamp("2025-12-01")
    dist_mut.loc[dec_mask, "total_bio"] = 999999.0
    dist_mut.loc[dec_mask, "total_demo"] = 888888.0
    st_mut = (
        dist_mut.groupby(["date", "state"], as_index=False)[["total_bio", "total_demo"]]
        .sum()
        .assign(biometric_observed=True, demographic_observed=True)
    )
    nat_mut = (
        dist_mut.groupby(["date"], as_index=False)[["total_bio", "total_demo"]]
        .sum()
        .assign(biometric_observed=True, demographic_observed=True)
    )
    df2, _ = build_forecasting_dataset_from_frames(nat_mut, st_mut, dist_mut, all_dists)
    val_mask2 = get_validation_eval_mask(df2)
    hist_map2 = _build_history_lookup(df2, max_date_exclusive="2025-12-01")
    preds2 = generate_baseline_predictions(df2[val_mask2], hist_map2, get_baseline_suite(), "validation")

    pd.testing.assert_frame_equal(preds1, preds2)
    assert (preds1["target_date"] < pd.Timestamp("2025-12-01")).all()
    assert not ((preds1["forecast_horizon"] == 7) & (preds1["forecast_origin_date"] >= pd.Timestamp("2025-11-24"))).any()


# ---------------------------------------------------------------------------
# C. Missing data vs genuine zero vs missing lag-7 anchor
# ---------------------------------------------------------------------------


def test_missing_target_zero_target_and_missing_lag7_behavior() -> None:
    hist_idx = pd.to_datetime(["2025-11-01", "2025-11-02", "2025-11-09"])  # Nov 4 deliberately absent!
    hist_map = {("district", "S|D", "total_bio"): pd.Series([100.0, 200.0, 0.0], index=hist_idx)}

    eval_df = pd.DataFrame(
        [
            # 1) Observed genuine zero target, Nov 4 lag-7 missing for h=1 target Nov 11
            {
                "geography_level": "district",
                "geography_id": "S|D",
                "target_name": "total_bio",
                "forecast_horizon": 1,
                "forecast_origin_date": pd.Timestamp("2025-11-10"),
                "target_date": pd.Timestamp("2025-11-11"),
                "target_value": 0.0,
                "target_observed": True,
            },
            # 2) Unobserved target (NaN), lag-7 anchor Nov 9 IS present (0.0) for h=7 target Nov 16
            {
                "geography_level": "district",
                "geography_id": "S|D",
                "target_name": "total_bio",
                "forecast_horizon": 7,
                "forecast_origin_date": pd.Timestamp("2025-11-09"),
                "target_date": pd.Timestamp("2025-11-16"),
                "target_value": np.nan,
                "target_observed": False,
            },
        ]
    )

    preds = generate_baseline_predictions(eval_df, hist_map, get_baseline_suite(), "validation")

    # Row 1: seasonal_naive_lag7 must stay NaN (not 0.0) with missing_lag_7_anchor
    lag7_row1 = preds[(preds["forecast_horizon"] == 1) & (preds["baseline_name"] == "seasonal_naive_lag7")].iloc[0]
    assert not bool(lag7_row1["prediction_available"])
    assert np.isnan(lag7_row1["predicted_value"])
    assert lag7_row1["prediction_exclusion_reason"] == "missing_lag_7_anchor"

    # Row 1: LastObservation must see genuine zero on Nov 9 as 0.0
    last_row1 = preds[(preds["forecast_horizon"] == 1) & (preds["baseline_name"] == "last_observation")].iloc[0]
    assert bool(last_row1["prediction_available"])
    assert last_row1["predicted_value"] == pytest.approx(0.0)
    assert last_row1["actual_value"] == pytest.approx(0.0)

    # Row 2: actual_value must remain NaN and NOT counted in scored_rows
    lag7_row2 = preds[(preds["forecast_horizon"] == 7) & (preds["baseline_name"] == "seasonal_naive_lag7")].iloc[0]
    assert bool(lag7_row2["prediction_available"])
    assert lag7_row2["predicted_value"] == pytest.approx(0.0)
    assert np.isnan(lag7_row2["actual_value"])

    metrics = compute_split_metrics(preds, common_cohort_only=False)
    h7_lag7 = metrics[(metrics["forecast_horizon"] == 7) & (metrics["baseline_name"] == "seasonal_naive_lag7")].iloc[0]
    assert int(h7_lag7["observed_actual_targets"]) == 0
    assert int(h7_lag7["scored_rows"]) == 0


# ---------------------------------------------------------------------------
# D. Metric correctness, zero-denominator WAPE, common cohort intersection
# ---------------------------------------------------------------------------


def test_metrics_zero_denominator_and_common_cohort_consistency() -> None:
    rows = []
    # Two dates: date1 all available, date2 lag7 unavailable; actuals all zero -> WAPE zero_denominator
    for day_idx, (orig, targ) in enumerate([(pd.Timestamp("2025-11-10"), pd.Timestamp("2025-11-11")), (pd.Timestamp("2025-11-11"), pd.Timestamp("2025-11-12"))]):
        for b_name in BASELINE_ORDER:
            avail = not (day_idx == 1 and b_name == "seasonal_naive_lag7")
            rows.append(
                {
                    "baseline_name": b_name,
                    "geography_level": "national",
                    "geography_id": "INDIA",
                    "target_name": "total_bio",
                    "forecast_horizon": 1,
                    "forecast_origin_date": orig,
                    "target_date": targ,
                    "actual_value": 0.0,
                    "predicted_value": 10.0 if (avail and b_name == "last_observation") else (20.0 if avail else np.nan),
                    "target_observed": True,
                    "prediction_available": avail,
                    "prediction_exclusion_reason": "ok" if avail else "missing_lag_7_anchor",
                    "evaluation_split": "validation",
                }
            )
    preds = pd.DataFrame(rows)
    indiv = compute_split_metrics(preds, common_cohort_only=False)
    common = compute_split_metrics(preds, common_cohort_only=True)

    # All baselines share the exact same eligible denominator (=2)
    assert (indiv["eligible_eval_rows"] == 2).all()
    lag7_ind = indiv[indiv["baseline_name"] == "seasonal_naive_lag7"].iloc[0]
    assert int(lag7_ind["scored_rows"]) == 1
    assert lag7_ind["prediction_coverage_pct"] == pytest.approx(50.0)
    assert np.isnan(lag7_ind["micro_wape"])
    assert lag7_ind["wape_status"] == "zero_denominator"

    # Common cohort intersects on date1 only -> common_cohort_size == 1 for every baseline
    assert (common["common_cohort_size"] == 1).all()
    last_com = common[common["baseline_name"] == "last_observation"].iloc[0]
    assert last_com["micro_mae"] == pytest.approx(10.0)
    assert last_com["micro_rmse"] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# E. Synthetic end-to-end determinism & real workspace artifact verification
# ---------------------------------------------------------------------------


def test_end_to_end_synthetic_determinism_and_coverage_gate(tmp_path: Path) -> None:
    processed_dir = _make_synthetic_feature_store(tmp_path)
    out1 = run_phase5_3_2_baseline_experiments(
        processed_dir=processed_dir,
        experiments_dir=tmp_path / "exp1",
        reports_dir=tmp_path / "rep1",
    )
    out2 = run_phase5_3_2_baseline_experiments(
        processed_dir=processed_dir,
        experiments_dir=tmp_path / "exp2",
        reports_dir=tmp_path / "rep2",
    )

    pd.testing.assert_frame_equal(out1["selection_df"], out2["selection_df"])
    pd.testing.assert_frame_equal(out1["val_common_metrics"], out2["val_common_metrics"])
    pd.testing.assert_frame_equal(out1["test_frozen_metrics"], out2["test_frozen_metrics"])

    sel_manifest = json.loads((tmp_path / "exp1/baseline_validation_selection_manifest.json").read_text(encoding="utf-8"))
    exp_manifest = json.loads((tmp_path / "exp1/baseline_experiment_manifest.json").read_text(encoding="utf-8"))
    assert sel_manifest["test_data_accessed_during_selection"] is False
    assert exp_manifest["ml_models_trained"] is False
    assert len(out1["selection_df"]) == 12
    assert (out1["selection_df"]["individual_coverage_pct"] >= MIN_COVERAGE_ELIGIBILITY_PCT).all()


def test_real_workspace_phase5_3_2_artifacts_present_and_consistent() -> None:
    exp_dir = REPO_ROOT / "experiments/phase5/baselines"
    rep_dir = REPO_ROOT / "reports/phase5"
    nb_path = REPO_ROOT / "notebooks/phase5/phase5_3_2_baseline_experiments.ipynb"

    expected_exp_files = [
        "baseline_validation_predictions.parquet",
        "baseline_validation_metrics.csv",
        "baseline_validation_common_cohort_metrics.csv",
        "baseline_validation_selection.csv",
        "baseline_validation_selection_manifest.json",
        "baseline_test_predictions.parquet",
        "baseline_test_metrics.csv",
        "baseline_test_common_cohort_metrics.csv",
        "baseline_experiment_manifest.json",
    ]
    for fname in expected_exp_files:
        assert (exp_dir / fname).is_file(), f"Missing {fname}"

    expected_plots = [
        "01_validation_wape_comparison.png",
        "02_validation_mae_comparison.png",
        "03_test_wape_comparison.png",
        "04_test_mae_comparison.png",
        "05_coverage_comparison.png",
    ]
    for pname in expected_plots:
        p = exp_dir / "plots" / pname
        assert p.is_file() and p.stat().st_size > 1024, f"Missing or empty plot {pname}"

    for rname in (
        "phase5_3_2_baseline_validation_report.md",
        "phase5_3_2_baseline_test_report.md",
        "phase5_3_2_baseline_comparison.md",
    ):
        assert (rep_dir / rname).is_file(), f"Missing report {rname}"

    assert nb_path.is_file()
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    sel_df = pd.read_csv(exp_dir / "baseline_validation_selection.csv")
    assert len(sel_df) == 12
    assert (sel_df["individual_coverage_pct"] >= MIN_COVERAGE_ELIGIBILITY_PCT).all()

    exp_manifest = json.loads((exp_dir / "baseline_experiment_manifest.json").read_text(encoding="utf-8"))
    assert exp_manifest["ml_models_trained"] is False
    assert exp_manifest["validation_eval_rows"] == 28474
    assert exp_manifest["test_eval_rows"] == 69893
    assert exp_manifest["dataset_shape"] == [388448, 36]
