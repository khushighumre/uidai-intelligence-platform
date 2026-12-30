from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecasting.baseline_experiment import (
    _build_history_lookup,
    generate_baseline_predictions,
)
from src.forecasting.dataset_builder import build_forecasting_dataset_from_frames
from src.forecasting.ml_features import ML_ALL_PREDICTOR_COLUMNS, build_ml_feature_dataframe, split_ml_features_target_meta
from src.forecasting.ml_heldout_evaluation import (
    compute_heldout_metrics,
    load_and_verify_frozen_artifact,
    run_batch3_heldout_evaluation,
)
from src.forecasting.run_ml_experiments import run_batch2_validation_experiments
from src.forecasting.split_generator import get_test_eval_mask


@pytest.fixture(scope="module")
def synthetic_batch3_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[pd.DataFrame, Path, Path, pd.DataFrame, Path]:
    """Create synthetic Phase 3 feature store, run Phase 5.3.2 baselines + Batch 2 ML, return paths."""
    tmp_path = tmp_path_factory.mktemp("batch3_syn")
    processed_dir = tmp_path / "processed"
    fs_dir = processed_dir / "feature_store"
    fs_dir.mkdir(parents=True, exist_ok=True)

    all_dates = pd.date_range("2025-09-01", "2025-12-31", freq="D")
    # Leave Dec 30 & Dec 31 unobserved (matching real UIDAI dataset end Dec 29) + mid-month gap
    gap_dates = {
        pd.Timestamp("2025-10-14"),
        pd.Timestamp("2025-11-12"),
        pd.Timestamp("2025-11-30"),
        pd.Timestamp("2025-12-10"),
        pd.Timestamp("2025-12-30"),
        pd.Timestamp("2025-12-31"),
    }
    obs_dates = [d for d in all_dates if d not in gap_dates]

    specs = [
        ("State Alpha", "Dist 1", 130.0, pd.Timestamp("2025-12-15")),  # Genuine observed zero on Dec 15!
        ("State Alpha", "Dist 2", 240.0, None),
        ("State Beta", "Dist 3", 185.0, None),
        ("State Beta", "Dist 4", 95.0, None),
        ("State Gamma", "Dist 5", 300.0, None),
    ]
    dist_parts = []
    for s_name, d_name, base, zero_day in specs:
        bio, demo = [], []
        for idx, d in enumerate(obs_dates):
            if zero_day is not None and d == zero_day:
                bio.append(0.0)
                demo.append(0.0)
            else:
                wk = 25.0 if d.dayofweek < 5 else -15.0
                bio.append(float(max(1.0, base + wk + (idx % 7) * 8.0)))
                demo.append(float(max(1.0, base * 1.15 + wk + ((idx + 2) % 7) * 6.0)))
        dist_parts.append(
            pd.DataFrame(
                {
                    "date": obs_dates,
                    "state": s_name,
                    "district": d_name,
                    "total_bio": bio,
                    "total_demo": demo,
                    "biometric_observed": True,
                    "demographic_observed": True,
                }
            )
        )
    dist_df = pd.concat(dist_parts, ignore_index=True)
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
    all_dists = pd.DataFrame([{"state": s, "district": d} for s, d, _, _ in specs])

    nat_df.to_parquet(fs_dir / "national_daily_features.parquet", index=False)
    state_df.to_parquet(fs_dir / "state_daily_features.parquet", index=False)
    dist_df.to_parquet(fs_dir / "district_daily_features.parquet", index=False)
    all_dists.to_parquet(fs_dir / "district_summary_features.parquet", index=False)

    dataset_df, _ = build_forecasting_dataset_from_frames(nat_df, state_df, dist_df, all_dists)

    # Create Phase 5.3.2 baseline test predictions fast on the synthetic combinations
    base_dir = tmp_path / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    combos = (
        ("district", "total_bio", 1),
        ("district", "total_bio", 7),
        ("state", "total_demo", 1),
        ("state", "total_demo", 7),
    )
    test_mask = get_test_eval_mask(dataset_df)
    test_eval_df = dataset_df[test_mask].copy()
    hist_map = _build_history_lookup(dataset_df, max_date_exclusive=None)
    # Run ExpandingMeanBaseline only for clean synthetic baseline fixture
    from src.forecasting.baselines import ExpandingMeanBaseline

    base_preds = generate_baseline_predictions(test_eval_df, hist_map, [ExpandingMeanBaseline()], "test")
    base_preds["is_selected_baseline"] = True
    base_preds_path = base_dir / "baseline_test_predictions.parquet"
    base_preds.to_parquet(base_preds_path, index=False)

    # Minimal baseline selection CSV for Batch 2 validation benchmark lookup
    pd.DataFrame(
        [
            {"target_name": "total_bio", "forecast_horizon": 1, "geography_level": "district", "selected_baseline": "expanding_mean", "val_common_wape": 20.0, "val_common_mae": 30.0, "val_common_rmse": 40.0},
            {"target_name": "total_bio", "forecast_horizon": 7, "geography_level": "district", "selected_baseline": "expanding_mean", "val_common_wape": 22.0, "val_common_mae": 35.0, "val_common_rmse": 45.0},
            {"target_name": "total_demo", "forecast_horizon": 1, "geography_level": "state", "selected_baseline": "expanding_mean", "val_common_wape": 18.0, "val_common_mae": 50.0, "val_common_rmse": 60.0},
            {"target_name": "total_demo", "forecast_horizon": 7, "geography_level": "state", "selected_baseline": "expanding_mean", "val_common_wape": 21.0, "val_common_mae": 55.0, "val_common_rmse": 65.0},
        ]
    ).to_csv(base_dir / "baseline_validation_selection.csv", index=False)

    ml_dir = tmp_path / "ml"
    run_batch2_validation_experiments(
        dataset_df=dataset_df,
        experiments_dir=ml_dir,
        baseline_dir=base_dir,
        reports_dir=tmp_path / "rep_b2",
        combinations=combos,
        include_xgb=False,
        n_jobs=1,
        random_seed=42,
    )
    return dataset_df, ml_dir, base_preds_path, dist_df, processed_dir


# ---------------------------------------------------------------------------
# Tests: Integrity, Leakage, Alignment, Missingness, Metrics, Reproducibility
# ---------------------------------------------------------------------------


def test_frozen_artifact_sha_verification_and_tamper_detection(
    synthetic_batch3_fixture: tuple[pd.DataFrame, Path, Path, pd.DataFrame, Path],
) -> None:
    _, ml_dir, _, _, _ = synthetic_batch3_fixture
    sel_man = json.loads((ml_dir / "ml_validation_selection_manifest.json").read_text(encoding="utf-8"))
    entry = sel_man["selections"]["total_bio__h1__district"]

    pipe, art_ref, meta = load_and_verify_frozen_artifact(entry, artifacts_dir=ml_dir / "artifacts")
    assert art_ref["validation_cutoff"] == "2025-11-23"
    assert meta["december_test_accessed"] is False
    assert tuple(meta["predictor_columns"]) == ML_ALL_PREDICTOR_COLUMNS

    # Tampering artifact SHA inside manifest must raise ValueError immediately
    bad_entry = json.loads(json.dumps(entry))
    bad_entry["cutoff_artifacts"][-1]["artifact_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_and_verify_frozen_artifact(bad_entry, artifacts_dir=ml_dir / "artifacts")


def test_december_future_target_causality_and_horizon_alignment(
    synthetic_batch3_fixture: tuple[pd.DataFrame, Path, Path, pd.DataFrame, Path],
) -> None:
    dataset_df, ml_dir, _, dist_df, processed_dir = synthetic_batch3_fixture
    sel_man = json.loads((ml_dir / "ml_validation_selection_manifest.json").read_text(encoding="utf-8"))
    pipe_h7, _, _ = load_and_verify_frozen_artifact(sel_man["selections"]["total_bio__h7__district"], artifacts_dir=ml_dir / "artifacts")

    # Test causality at origin 2025-12-08 (targeting 2025-12-15): mutate all dates > 2025-12-08 (Dec 9..Dec 29)
    origin_cutoff = pd.Timestamp("2025-12-08")
    feat1 = build_ml_feature_dataframe(dataset_df, target_name="total_bio", horizon=7, geography_level="district")
    X1, _, m1 = split_ml_features_target_meta(feat1)
    row_mask1 = m1["forecast_origin_date"] == origin_cutoff
    pred1 = np.clip(pipe_h7.predict(X1.loc[row_mask1]), 0.0, None)

    # Rebuild dataset after massively mutating all observations strictly after 2025-12-08 (including t+1..t+6 and target t+7)
    fs_dir = processed_dir / "feature_store"
    all_dists = pd.read_parquet(fs_dir / "district_summary_features.parquet")
    dist_mut = dist_df.copy()
    fut = pd.to_datetime(dist_mut["date"]) > origin_cutoff
    dist_mut.loc[fut, "total_bio"] = 777777.0
    st_mut = dist_mut.groupby(["date", "state"], as_index=False)[["total_bio", "total_demo"]].sum().assign(biometric_observed=True, demographic_observed=True)
    nat_mut = dist_mut.groupby(["date"], as_index=False)[["total_bio", "total_demo"]].sum().assign(biometric_observed=True, demographic_observed=True)
    ds_mut, _ = build_forecasting_dataset_from_frames(nat_mut, st_mut, dist_mut, all_dists)

    feat2 = build_ml_feature_dataframe(ds_mut, target_name="total_bio", horizon=7, geography_level="district")
    X2, _, m2 = split_ml_features_target_meta(feat2)
    row_mask2 = m2["forecast_origin_date"] == origin_cutoff
    pred2 = np.clip(pipe_h7.predict(X2.loc[row_mask2]), 0.0, None)

    pd.testing.assert_frame_equal(X1.loc[row_mask1].reset_index(drop=True), X2.loc[row_mask2].reset_index(drop=True))
    np.testing.assert_allclose(pred1, pred2)


def test_batch3_end_to_end_immutability_missing_vs_zero_and_reproducibility(
    synthetic_batch3_fixture: tuple[pd.DataFrame, Path, Path, pd.DataFrame, Path],
    tmp_path: Path,
) -> None:
    dataset_df, ml_dir, base_preds_path, _, _ = synthetic_batch3_fixture
    combos = (
        ("district", "total_bio", 1),
        ("district", "total_bio", 7),
        ("state", "total_demo", 1),
        ("state", "total_demo", 7),
    )

    # Snapshot Batch 2 manifest & artifacts before running Batch 3
    sel_man_p = ml_dir / "ml_validation_selection_manifest.json"
    val_preds_p = ml_dir / "ml_validation_predictions.parquet"
    pre_sel_sha = hashlib.sha256(sel_man_p.read_bytes()).hexdigest()
    pre_val_sha = hashlib.sha256(val_preds_p.read_bytes()).hexdigest()
    pre_base_sha = hashlib.sha256(base_preds_path.read_bytes()).hexdigest()

    out1 = run_batch3_heldout_evaluation(
        dataset_df=dataset_df,
        ml_dir=ml_dir,
        baseline_preds_path=base_preds_path,
        reports_dir=tmp_path / "rep1",
        combinations=combos,
    )
    # Run twice into separate output directory without touching Batch 2
    out2 = run_batch3_heldout_evaluation(
        dataset_df=dataset_df,
        ml_dir=ml_dir,
        baseline_preds_path=base_preds_path,
        reports_dir=tmp_path / "rep2",
        combinations=combos,
    )

    # Deterministic metrics & geography error tables
    drop_time = ["predict_seconds", "process_rss_mb"]
    pd.testing.assert_frame_equal(out1["heldout_results_df"].drop(columns=drop_time), out2["heldout_results_df"].drop(columns=drop_time))
    pd.testing.assert_frame_equal(out1["comparison_df"], out2["comparison_df"])
    pd.testing.assert_frame_equal(out1["geography_error_df"], out2["geography_error_df"])

    # Frozen Batch 2 & baseline artifacts completely unchanged
    assert hashlib.sha256(sel_man_p.read_bytes()).hexdigest() == pre_sel_sha
    assert hashlib.sha256(val_preds_p.read_bytes()).hexdigest() == pre_val_sha
    assert hashlib.sha256(base_preds_path.read_bytes()).hexdigest() == pre_base_sha
    assert out1["test_manifest"]["retrained_or_tuned_on_december"] is False

    # Verify boundaries, observed-target-only, and genuine observed zero preservation (Dec 15 on Dist1!)
    aligned = out1["aligned_predictions_df"]
    assert (pd.to_datetime(aligned["forecast_origin_date"]) >= pd.Timestamp("2025-12-01")).all()
    assert (pd.to_datetime(aligned["forecast_origin_date"]) <= pd.Timestamp("2025-12-28")).all()
    assert (pd.to_datetime(aligned["target_date"]) >= pd.Timestamp("2025-12-02")).all()
    assert (pd.to_datetime(aligned["target_date"]) <= pd.Timestamp("2025-12-29")).all()
    assert aligned["target_observed"].all()

    zero_dec15 = aligned[(aligned["geography_id"] == "State Alpha | Dist 1") & (pd.to_datetime(aligned["target_date"]) == pd.Timestamp("2025-12-15"))]
    assert not zero_dec15.empty and (zero_dec15["actual_value"] == 0.0).all()
    # Dec 10 gap must NOT enter observed targets
    assert not (pd.to_datetime(aligned["target_date"]) == pd.Timestamp("2025-12-10")).any()
    # Verify multi-word parent_state parsing without regex space splitting
    geo_err = out1["geography_error_df"]
    dist_geo = geo_err[geo_err["geography_level"] == "district"]
    assert "State Alpha" in set(dist_geo["parent_state"])
    assert "State" not in set(dist_geo["parent_state"])

    # Check report files exist
    for fname in (
        "phase5_4_2_batch3_heldout_test_results.csv",
        "phase5_4_2_batch3_ml_vs_baseline_comparison.csv",
        "phase5_4_2_batch3_geography_error_analysis.csv",
        "phase5_4_2_batch3_implementation_report.md",
        "phase5_4_2_batch3_test_manifest.json",
    ):
        assert (tmp_path / "rep1" / fname).is_file()


def test_heldout_metrics_zero_denominator_and_unobserved_filtering() -> None:
    m_zero = compute_heldout_metrics(
        actual_values=pd.Series([0.0, np.nan, 0.0]),
        predicted_values=pd.Series([3.0, 999.0, 5.0]),
        target_observed=pd.Series([True, False, True]),
        eligible_eval_rows=3,
    )
    assert m_zero["observed_targets"] == 2
    assert m_zero["scored_rows"] == 2
    assert m_zero["mae"] == pytest.approx(4.0)
    assert np.isnan(m_zero["wape"])
    assert m_zero["wape_status"] == "zero_denominator"


def test_real_workspace_batch3_artifacts_and_schema() -> None:
    """Verify the generated real workspace Batch 3 outputs align 1-to-1 with Phase 5.3.2 & Batch 2."""
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = repo_root / "reports" / "phase5_4_2_batch3_test_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Real Batch 3 artifacts not generated yet.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["phase"] == "5.4.2_batch3"
    assert manifest["retrained_or_tuned_on_december"] is False
    assert manifest["observed_targets_only"] is True
    assert len(manifest["loaded_artifacts"]) == 8
    assert manifest["total_scored_rows"] == 69801

    comp_df = pd.read_csv(repo_root / "reports" / "phase5_4_2_batch3_ml_vs_baseline_comparison.csv")
    res_df = pd.read_csv(repo_root / "reports" / "phase5_4_2_batch3_heldout_test_results.csv")
    geo_df = pd.read_csv(repo_root / "reports" / "phase5_4_2_batch3_geography_error_analysis.csv")
    preds_df = pd.read_parquet(repo_root / "experiments" / "phase5" / "ml" / "heldout_december" / "ml_heldout_december_predictions.parquet")

    assert len(comp_df) == 8
    assert len(res_df) == 8
    assert int(res_df["scored_rows"].sum()) == 69801
    assert len(preds_df) == 69801
    assert (res_df["unobserved_targets_excluded"] > 0).all()
    assert (res_df["prediction_coverage_pct"] == 100.0).all()
    assert (preds_df["target_observed"] == True).all()  # noqa: E712
    assert (pd.to_datetime(preds_df["forecast_origin_date"]) >= pd.Timestamp("2025-12-01")).all()
    assert (pd.to_datetime(preds_df["target_date"]) >= pd.Timestamp("2025-12-02")).all()
    assert (pd.to_datetime(preds_df["target_date"]) <= pd.Timestamp("2025-12-29")).all()

    # Check multi-word state name integrity inside district geography error analysis
    dist_geo = geo_df[geo_df["geography_level"] == "district"]
    assert "Andhra Pradesh" in set(dist_geo["parent_state"])
    assert "Andhra" not in set(dist_geo["parent_state"])

    # Verify manifest SHA-256 against frozen Batch 2 selection manifest, baseline test table, and artifacts
    sel_man_sha = hashlib.sha256((repo_root / "experiments" / "phase5" / "ml" / "ml_validation_selection_manifest.json").read_bytes()).hexdigest()
    base_sha = hashlib.sha256((repo_root / "experiments" / "phase5" / "baselines" / "baseline_test_predictions.parquet").read_bytes()).hexdigest()
    assert manifest["frozen_selection_manifest_sha256"] == sel_man_sha
    assert manifest["baseline_test_predictions_sha256"] == base_sha
    for art in manifest["loaded_artifacts"]:
        art_path = repo_root / "experiments" / "phase5" / "ml" / "artifacts" / art["artifact_filename"]
        assert art_path.is_file()
        assert hashlib.sha256(art_path.read_bytes()).hexdigest() == art["artifact_sha256"]
    for label, rel_path in manifest["outputs"].items():
        assert (repo_root / rel_path).is_file(), f"Missing output {label}: {rel_path}"
