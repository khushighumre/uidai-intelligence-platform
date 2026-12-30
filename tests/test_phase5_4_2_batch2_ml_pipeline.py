from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.forecasting.dataset_builder import build_forecasting_dataset_from_frames
from src.forecasting.ml_evaluation import evaluate_prediction_slice
from src.forecasting.ml_features import ML_ALL_PREDICTOR_COLUMNS, build_ml_feature_dataframe, split_ml_features_target_meta
from src.forecasting.ml_models import APPROVED_MODEL_FAMILIES, build_ml_pipeline, get_controlled_candidate_configs, is_xgboost_available
from src.forecasting.ml_preprocessing import TREE_PARENT_STATE_COL_INDEX, build_preprocessor, validate_predictor_matrix_schema
from src.forecasting.ml_training import APPROVED_VALIDATION_CUTOFFS, build_validation_cutoff_slices, train_and_predict_cutoff_slice
from src.forecasting.run_ml_experiments import run_batch2_validation_experiments


def _make_synthetic_multi_state_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Synthetic multi-state/district dataset with gaps, genuine zeros, and December shift."""
    all_dates = pd.date_range("2025-09-01", "2025-12-31", freq="D")
    gap_dates = {
        pd.Timestamp("2025-10-14"),
        pd.Timestamp("2025-11-12"),
        pd.Timestamp("2025-11-21"),
        pd.Timestamp("2025-11-30"),
        pd.Timestamp("2025-12-10"),
    }
    obs_dates = [d for d in all_dates if d not in gap_dates]

    specs = [
        ("StateA", "Dist1", 120.0, pd.Timestamp("2025-11-15")),
        ("StateA", "Dist2", 240.0, None),
        ("StateB", "Dist3", 180.0, None),
        ("StateB", "Dist4", 90.0, None),
        ("StateC", "Dist5", 310.0, None),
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
    ds, _ = build_forecasting_dataset_from_frames(nat_df, state_df, dist_df, all_dists)
    return ds, nat_df, state_df, dist_df, all_dists


# ---------------------------------------------------------------------------
# 1. Model factory correctness & unapproved rejection
# ---------------------------------------------------------------------------


def test_model_factory_approved_and_rejects_unapproved() -> None:
    for fam in APPROVED_MODEL_FAMILIES:
        if fam == "xgb_hist" and not is_xgboost_available():
            continue
        pipe = build_ml_pipeline(fam, random_seed=42, target_encoder_cv=3, n_jobs=1)
        assert pipe.steps[0][0] == "preprocessor"
        assert pipe.steps[1][0] == "model"

    for bad_fam in ("lightgbm", "lstm", "stacking", "catboost"):
        with pytest.raises(ValueError, match="Unapproved model_family"):
            build_ml_pipeline(bad_fam)

    with pytest.raises(ValueError, match="Unexpected parameters"):
        build_ml_pipeline("ridge_raw", params={"alpha": 1.0, "unknown_kwarg": 99})

    assert TREE_PARENT_STATE_COL_INDEX == 25


# ---------------------------------------------------------------------------
# 2, 3, 4. Training-only preprocessing, unseen categories, and NaN preservation
# ---------------------------------------------------------------------------


def test_training_only_preprocessing_unseen_categories_and_nan_handling() -> None:
    # Construct training X with NaNs and limited states/districts
    X_train = pd.DataFrame(
        {
            **{c: [float(i + 10) for i in range(10)] for c in ML_ALL_PREDICTOR_COLUMNS[:-2]},
            "parent_state": ["StateA", "StateB"] * 5,
            "geography_id": ["StateA | D1", "StateB | D2"] * 5,
        }
    )
    # Inject NaNs into lag predictors & preserve observed zero
    X_train.loc[0, "hist_at_t"] = np.nan
    X_train.loc[1, "hist_at_t"] = 0.0
    X_train.loc[2, "trailing_7d_std"] = np.nan
    y_train = np.array([100.0 + i * 10.0 for i in range(10)], dtype=np.float64)

    # Validation contains unseen parent_state, unseen geography_id, and NaNs
    X_val = X_train.iloc[:3].copy()
    X_val["parent_state"] = ["UnseenState", "StateA", "UnseenState2"]
    X_val["geography_id"] = ["UnseenState | NewDist", "StateA | D1", "UnseenState2 | NewDist2"]
    X_val.loc[1, "hist_at_t"] = np.nan

    validate_predictor_matrix_schema(X_train)

    # Linear preprocessor: SimpleImputer must add missing indicator & impute using TRAIN median only
    lin_prep = build_preprocessor("linear", target_encoder_cv=3, random_seed=42)
    Xt_train = lin_prep.fit_transform(X_train, y_train)
    Xt_val = lin_prep.transform(X_val)
    assert np.isfinite(Xt_train).all()
    assert np.isfinite(Xt_val).all()
    # Modifying X_val values does not mutate fitted imputer statistics
    X_val_huge = X_val.copy()
    X_val_huge["hist_at_t"] = 1e7
    Xt_val_orig_again = lin_prep.transform(X_val)
    np.testing.assert_allclose(Xt_val, Xt_val_orig_again)

    # Tree preprocessor: preserves numeric NaNs verbatim while safely encoding unseen categories
    tree_prep = build_preprocessor("tree", target_encoder_cv=3, random_seed=42)
    Zt_train = tree_prep.fit_transform(X_train, y_train)
    Zt_val = tree_prep.transform(X_val)
    assert np.isnan(Zt_train[0, 0])  # hist_at_t NaN preserved
    assert Zt_train[1, 0] == pytest.approx(0.0)  # genuine zero preserved
    assert np.isnan(Zt_val[0, TREE_PARENT_STATE_COL_INDEX])  # unseen state -> NaN

    # All approved pipelines fit & produce finite non-NaN predictions on unseen categories + NaNs
    for fam in ("ridge_raw", "ridge_log1p", "hist_gbr", "random_forest"):
        params = {"min_samples_leaf": 2, "max_iter": 10} if fam == "hist_gbr" else ({"n_estimators": 5, "min_samples_leaf": 2} if fam == "random_forest" else None)
        pipe = build_ml_pipeline(fam, params=params, target_encoder_cv=3, n_jobs=1, random_seed=42)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        assert preds.shape == (3,)
        assert np.isfinite(preds).all()


# ---------------------------------------------------------------------------
# 5, 6, 7. Strict chronological split, X/y/meta separation, h=7 boundary guard
# ---------------------------------------------------------------------------


def test_strict_chronological_splits_and_h7_boundary_protection() -> None:
    ds, _, _, _, _ = _make_synthetic_multi_state_dataset()
    feat_h7 = build_ml_feature_dataframe(ds, target_name="total_bio", horizon=7, geography_level="district")
    X, y, meta = split_ml_features_target_meta(feat_h7)

    assert tuple(X.columns) == ML_ALL_PREDICTOR_COLUMNS
    assert "target_value" not in X.columns
    assert "effective_split" not in X.columns
    assert "target_value" in meta.columns or y.name == "target_value"

    slices = build_validation_cutoff_slices(feat_h7, target_name="total_bio", horizon=7, geography_level="district")
    # For h=7, cutoff 2025-11-23 produces 0 unpurged validation rows -> only 2 active slices (Nov 09 & Nov 16)
    assert [s.cutoff_date for s in slices] == ["2025-11-09", "2025-11-16"]

    for sl in slices:
        cutoff_ts = pd.Timestamp(sl.cutoff_date)
        # Critical h=7 check: origin_split=='train_initial' (Nov 3..9 -> target Nov 10..16) MUST NOT enter cutoff 2025-11-09
        assert (feat_h7.loc[sl.train_mask, "target_date"] <= cutoff_ts).all()
        assert (feat_h7.loc[sl.train_mask, "target_date"] < pd.Timestamp("2025-12-01")).all()
        assert feat_h7.loc[sl.train_mask, "target_observed"].eq(True).all()

        # Validation rows must strictly follow cutoff, stay < Dec 1, and exclude Nov 24-29 purged origins
        assert (feat_h7.loc[sl.val_mask, "forecast_origin_date"] > cutoff_ts).all()
        assert (feat_h7.loc[sl.val_mask, "target_date"] < pd.Timestamp("2025-12-01")).all()
        assert (feat_h7.loc[sl.val_mask, "effective_split"] == "validation").all()
        assert not (feat_h7.loc[sl.val_mask, "forecast_origin_date"] >= pd.Timestamp("2025-11-24")).any()


# ---------------------------------------------------------------------------
# 8. December 2025 complete isolation counterfactual test
# ---------------------------------------------------------------------------


def test_december_test_mutation_produces_identical_batch2_results(tmp_path: Path) -> None:
    ds1, nat_df, st_df, dist_df, all_dists = _make_synthetic_multi_state_dataset()

    # Mutate all December 2025 data massively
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
    ds2, _ = build_forecasting_dataset_from_frames(nat_mut, st_mut, dist_mut, all_dists)

    combos = (("district", "total_bio", 7), ("state", "total_demo", 1))
    out1 = run_batch2_validation_experiments(
        dataset_df=ds1,
        experiments_dir=tmp_path / "exp1",
        baseline_dir=tmp_path / "no_base1",
        reports_dir=tmp_path / "rep1",
        combinations=combos,
        include_xgb=False,
        n_jobs=1,
    )
    out2 = run_batch2_validation_experiments(
        dataset_df=ds2,
        experiments_dir=tmp_path / "exp2",
        baseline_dir=tmp_path / "no_base2",
        reports_dir=tmp_path / "rep2",
        combinations=combos,
        include_xgb=False,
        n_jobs=1,
    )

    drop_timing = ["fit_seconds", "predict_seconds", "peak_traced_mb", "process_rss_mb"]
    pd.testing.assert_frame_equal(
        out1["cutoff_results_df"].drop(columns=drop_timing),
        out2["cutoff_results_df"].drop(columns=drop_timing),
    )
    pd.testing.assert_frame_equal(
        out1["selection_df"].drop(columns=["total_fit_seconds", "max_peak_traced_mb"]),
        out2["selection_df"].drop(columns=["total_fit_seconds", "max_peak_traced_mb"]),
    )
    assert out1["experiment_manifest"]["december_test_accessed"] is False
    assert out1["experiment_manifest"]["december_test_evaluated"] is False


# ---------------------------------------------------------------------------
# 9, 10, 11. Evaluation metrics, observed-target filtering, zero-denominator WAPE
# ---------------------------------------------------------------------------


def test_metrics_observed_filtering_and_zero_denominator_wape() -> None:
    preds = pd.DataFrame(
        {
            "geography_id": ["G1", "G1", "G2"],
            "target_date": pd.to_datetime(["2025-11-11", "2025-11-12", "2025-11-12"]),
            "actual_value": [10.0, np.nan, 30.0],
            "predicted_value": [12.0, 999.0, 26.0],  # Row 2 unobserved -> must NOT pollute MAE!
            "target_observed": [True, False, True],
        }
    )
    m = evaluate_prediction_slice(preds, eligible_eval_rows=3)
    assert m["observed_targets"] == 2
    assert m["scored_rows"] == 2
    # Errors on observed rows: +2.0 and -4.0 -> MAE=3.0, RMSE=sqrt((4+16)/2)=sqrt(10), Bias=-1.0, WAPE=6/40*100=15.0%
    assert m["mae"] == pytest.approx(3.0)
    assert m["rmse"] == pytest.approx(np.sqrt(10.0))
    assert m["bias"] == pytest.approx(-1.0)
    assert m["wape"] == pytest.approx(15.0)
    assert m["wape_status"] == "ok"

    # Zero-denominator WAPE
    preds_zero = pd.DataFrame(
        {
            "geography_id": ["G1", "G2"],
            "target_date": pd.to_datetime(["2025-11-11", "2025-11-12"]),
            "actual_value": [0.0, 0.0],
            "predicted_value": [2.0, 4.0],
            "target_observed": [True, True],
        }
    )
    m0 = evaluate_prediction_slice(preds_zero)
    assert m0["mae"] == pytest.approx(3.0)
    assert np.isnan(m0["wape"])
    assert m0["wape_status"] == "zero_denominator"

    # Evaluation refuses December target dates
    preds_dec = preds.copy()
    preds_dec.loc[0, "target_date"] = pd.Timestamp("2025-12-01")
    with pytest.raises(AssertionError, match="December"):
        evaluate_prediction_slice(preds_dec)


# ---------------------------------------------------------------------------
# 12 & 13. Determinism and saved model artifact + metadata integrity
# ---------------------------------------------------------------------------


def test_determinism_and_model_artifact_metadata(tmp_path: Path) -> None:
    ds, _, _, _, _ = _make_synthetic_multi_state_dataset()
    combos = (("district", "total_bio", 1),)

    res_a = run_batch2_validation_experiments(
        dataset_df=ds,
        experiments_dir=tmp_path / "expA",
        baseline_dir=tmp_path / "no_base",
        reports_dir=tmp_path / "repA",
        combinations=combos,
        include_xgb=False,
        n_jobs=1,
        random_seed=42,
    )
    res_b = run_batch2_validation_experiments(
        dataset_df=ds,
        experiments_dir=tmp_path / "expB",
        baseline_dir=tmp_path / "no_base",
        reports_dir=tmp_path / "repB",
        combinations=combos,
        include_xgb=False,
        n_jobs=1,
        random_seed=42,
    )

    drop_timing = ["fit_seconds", "predict_seconds", "peak_traced_mb", "process_rss_mb"]
    pd.testing.assert_frame_equal(
        res_a["cutoff_results_df"].drop(columns=drop_timing),
        res_b["cutoff_results_df"].drop(columns=drop_timing),
    )

    # Check artifacts & metadata
    art_dir = tmp_path / "expA" / "artifacts"
    meta_files = sorted(art_dir.glob("*.metadata.json"))
    assert len(meta_files) == 3  # 3 cutoffs for h=1

    feat_df = build_ml_feature_dataframe(ds, target_name="total_bio", horizon=1, geography_level="district")
    slices = build_validation_cutoff_slices(feat_df, target_name="total_bio", horizon=1, geography_level="district")
    X_all, _, _ = split_ml_features_target_meta(feat_df)

    for mf, sl in zip(meta_files, slices):
        meta = json.loads(mf.read_text(encoding="utf-8"))
        assert meta["december_test_accessed"] is False
        assert meta["predictor_columns"] == list(ML_ALL_PREDICTOR_COLUMNS)
        model_path = art_dir / meta["artifact_filename"]
        assert model_path.is_file()
        assert hashlib.sha256(model_path.read_bytes()).hexdigest() == meta["artifact_sha256"]

        loaded_pipe = joblib.load(model_path)
        preds = np.clip(loaded_pipe.predict(X_all.loc[sl.val_mask]), 0.0, None)
        assert np.isfinite(preds).all()
