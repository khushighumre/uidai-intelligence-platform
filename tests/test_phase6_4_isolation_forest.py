"""Tests for Phase 6.4 causal Isolation Forest multivariate anomaly detection."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import (
    CONFIG_REQUIRED_GRAIN,
    FEATURE_CONFIGS,
    FORBIDDEN_ML_ANOMALY_COLUMNS,
    ML_OUTPUT_COLUMNS,
    CausalFeatureConfig,
    DataPreparationError,
    IsolationForestModelConfig,
    build_causal_anomaly_features,
    evaluate_cross_cutoff_stability,
    evaluate_ml_scorability,
    extract_ml_predictor_matrix,
    inject_synthetic_multivariate_anomalies,
    load_and_verify_anomaly_model,
    prepare_district_anomaly_frame,
    prepare_state_anomaly_frame,
    save_anomaly_model_artifact,
    score_isolation_forest,
    train_isolation_forest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "experiments" / "phase6" / "anomaly_models"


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


def _synthetic_causal_features(
    *,
    n_days: int = 90,
    start_date: str = "2025-09-01",
    seed: int = 42,
    zero_day_offset: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic Sep-Nov district and state causal feature panels."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_days, freq="D")
    states = ["StateA", "StateB"]
    dist_pairs = [("StateA", "Dist1"), ("StateA", "Dist2"), ("StateB", "Dist3")]
    elig = _make_eligibility(states, dist_pairs)

    d_rows, s_rows = [], []
    for d_idx, dt in enumerate(dates):
        dow_factor = 0.65 if dt.dayofweek == 6 else 1.0
        for s in states:
            s_bio = 0.0
            s_demo = 0.0
            s_en = 0.0
            s_dists = [d for st, d in dist_pairs if st == s]
            for j, dist in enumerate(s_dists):
                base_bio = (1200 + 200 * j) * dow_factor * np.exp(rng.normal(0.0, 0.08))
                base_demo = (1800 + 250 * j) * dow_factor * np.exp(rng.normal(0.0, 0.08))
                base_en = (400 + 50 * j) * dow_factor * np.exp(rng.normal(0.0, 0.08))
                if zero_day_offset is not None and d_idx == zero_day_offset and s == "StateA" and dist == "Dist1":
                    bio_v, demo_v, en_v = 0.0, 0.0, 0.0
                else:
                    bio_v = float(round(base_bio))
                    demo_v = float(round(base_demo))
                    en_v = float(round(base_en))
                s_bio += bio_v
                s_demo += demo_v
                s_en += en_v
                d_rows.append(
                    {
                        "date": dt,
                        "state": s,
                        "district": dist,
                        "total_bio": bio_v,
                        "total_demo": demo_v,
                        "total_enroll": en_v,
                        "biometric_observed": True,
                        "demographic_observed": True,
                        "enrolment_observed": True,
                        "active_pincodes": 22.0,
                        "active_pincodes_bio": 20.0,
                        "active_pincodes_demo": 22.0,
                        "active_pincodes_enroll": 15.0,
                        "pincode_multi_state_count": 0,
                    }
                )
            s_rows.append(
                {
                    "date": dt,
                    "state": s,
                    "total_bio": s_bio,
                    "total_demo": s_demo,
                    "total_enroll": s_en,
                    "biometric_observed": True,
                    "demographic_observed": True,
                    "enrolment_observed": True,
                    "active_pincodes": 44.0,
                    "pincode_multi_state_count": 0,
                }
            )

    state_panel, _ = prepare_state_anomaly_frame(pd.DataFrame(s_rows), eligibility_df=elig)
    dist_panel, _ = prepare_district_anomaly_frame(pd.DataFrame(d_rows), eligibility_df=elig)
    res = build_causal_anomaly_features(dist_panel, state_panel, config=CausalFeatureConfig())
    return res.district_features, res.state_features


@pytest.fixture(scope="module")
def synthetic_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _synthetic_causal_features()


def test_deterministic_training_and_scoring(synthetic_features: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    dist_feats, _ = synthetic_features
    cfg = IsolationForestModelConfig(
        feature_configuration="dual_update_core",
        geography_level="district",
        contamination=0.02,
        random_state=42,
        n_jobs=1,
    )
    b1 = train_isolation_forest(dist_feats, config=cfg)
    b2 = train_isolation_forest(dist_feats, config=cfg)

    assert b1.training_data_fingerprint == b2.training_data_fingerprint
    assert b1.train_rows == b2.train_rows and b1.train_rows > 0

    val_df = dist_feats[
        (dist_feats["date"] >= pd.Timestamp("2025-11-10"))
        & (dist_feats["date"] <= pd.Timestamp("2025-11-29"))
    ]
    s1 = score_isolation_forest(val_df, b1)
    s2 = score_isolation_forest(val_df, b2)

    pd.testing.assert_series_equal(s1["decision_function_score"], s2["decision_function_score"])
    pd.testing.assert_series_equal(s1["anomaly_score"], s2["anomaly_score"])
    pd.testing.assert_series_equal(s1["binary_anomaly_indicator"], s2["binary_anomaly_indicator"])


def test_predictor_schema_counts_and_missing_column_rejection(
    synthetic_features: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    dist_feats, state_feats = synthetic_features
    assert len(FEATURE_CONFIGS["dual_update_core"]) == 9
    assert len(FEATURE_CONFIGS["dual_update_calendar"]) == 12
    assert len(FEATURE_CONFIGS["tri_source_full"]) == 15
    assert len(FEATURE_CONFIGS["state_dual_update"]) == 10

    x_dist, miss_tags_d, miss_cnt_d = extract_ml_predictor_matrix(dist_feats, FEATURE_CONFIGS["dual_update_core"])
    assert x_dist.shape == (len(dist_feats), 9)
    assert x_dist.dtype == np.float32
    assert len(miss_tags_d) == len(dist_feats) and len(miss_cnt_d) == len(dist_feats)

    x_state, _, _ = extract_ml_predictor_matrix(state_feats, FEATURE_CONFIGS["state_dual_update"])
    assert x_state.shape == (len(state_feats), 10)
    assert x_state.dtype == np.float32

    broken = dist_feats.drop(columns=["bio_log1p_dev_28d"])
    cfg = IsolationForestModelConfig(feature_configuration="dual_update_core", geography_level="district")
    with pytest.raises(ValueError, match="bio_log1p_dev_28d"):
        train_isolation_forest(broken, config=cfg)


def test_no_identifier_or_forbidden_column_leakage(
    synthetic_features: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    dist_feats, _ = synthetic_features
    expected_forbidden = {
        "date",
        "observation_date",
        "state",
        "district",
        "geography_id",
        "geography_level",
        "total_bio",
        "total_demo",
        "total_enroll",
        "total_bio_sum",
        "total_demo_sum",
        "total_enroll_sum",
        "total_operations",
    }
    assert expected_forbidden.issubset(FORBIDDEN_ML_ANOMALY_COLUMNS)
    for name, cols in FEATURE_CONFIGS.items():
        overlap = set(cols) & FORBIDDEN_ML_ANOMALY_COLUMNS
        assert not overlap, f"{name} contains forbidden columns: {overlap}"

    with pytest.raises(ValueError, match="forbidden"):
        extract_ml_predictor_matrix(dist_feats, ["bio_log1p_dev_28d", "total_bio"])


def test_no_future_data_leakage_into_fit_or_earlier_scores(
    synthetic_features: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    dist_feats, _ = synthetic_features
    cfg = IsolationForestModelConfig(
        feature_configuration="dual_update_core",
        geography_level="district",
        contamination=0.02,
        train_start="2025-09-01",
        train_end="2025-11-09",
    )
    b_orig = train_isolation_forest(dist_feats, config=cfg)

    perturbed = dist_feats.copy()
    val_mask = perturbed["date"] >= pd.Timestamp("2025-11-10")
    for col in FEATURE_CONFIGS["dual_update_core"]:
        perturbed.loc[val_mask, col] = perturbed.loc[val_mask, col] + 999.0

    b_pert = train_isolation_forest(perturbed, config=cfg)
    assert b_orig.training_data_fingerprint == b_pert.training_data_fingerprint

    early_val = dist_feats[dist_feats["date"] == pd.Timestamp("2025-11-10")]
    s_orig = score_isolation_forest(early_val, b_orig)
    s_pert = score_isolation_forest(early_val, b_pert)
    pd.testing.assert_series_equal(s_orig["anomaly_score"], s_pert["anomaly_score"])


def test_chronological_splitting_and_cross_cutoff_stability(
    synthetic_features: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    dist_feats, _ = synthetic_features
    cfg = IsolationForestModelConfig(
        feature_configuration="dual_update_core",
        geography_level="district",
        contamination=0.02,
        train_start="2025-09-01",
        train_end="2025-11-09",
        val_start="2025-11-10",
        val_end="2025-11-29",
    )
    bundle = train_isolation_forest(dist_feats, config=cfg)
    assert bundle.config.train_start == "2025-09-01"
    assert bundle.config.train_end == "2025-11-09"

    stab = evaluate_cross_cutoff_stability(
        dist_feats,
        config_template=cfg,
        cutoffs=("2025-11-02", "2025-11-09"),
        eval_start="2025-11-10",
        eval_end="2025-11-29",
    )
    assert np.isfinite(stab["spearman_rho"])
    assert stab["spearman_rho"] > 0.5


def test_missing_value_preservation_and_unscorable_rows(
    synthetic_features: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    dist_feats, _ = synthetic_features
    cfg = IsolationForestModelConfig(
        feature_configuration="dual_update_core",
        geography_level="district",
    )
    bundle = train_isolation_forest(dist_feats, config=cfg)

    val_df = dist_feats[
        (dist_feats["date"] >= pd.Timestamp("2025-11-10"))
        & (dist_feats["date"] <= pd.Timestamp("2025-11-14"))
    ].copy()
    val_df.iloc[0, val_df.columns.get_loc("cross_bio_to_demo_log_ratio_dev_28d")] = np.nan
    x_raw, _, miss_cnt = extract_ml_predictor_matrix(val_df, FEATURE_CONFIGS["dual_update_core"])
    cross_idx = FEATURE_CONFIGS["dual_update_core"].index("cross_bio_to_demo_log_ratio_dev_28d")
    assert np.isnan(x_raw[0, cross_idx])
    assert int(miss_cnt[0]) >= 1

    val_df.iloc[1, val_df.columns.get_loc("biometric_observed")] = False
    scored = score_isolation_forest(val_df, bundle)
    assert scored.iloc[0]["scoring_status"] == "SCORABLE"
    assert int(scored.iloc[0]["missing_predictor_count"]) >= 1
    assert "cross_bio_to_demo_log_ratio_dev_28d" in str(scored.iloc[0]["missingness_indicators"])

    assert scored.iloc[1]["scoring_status"] == "NOT_SCORABLE"
    assert pd.isna(scored.iloc[1]["anomaly_score"])
    assert bool(scored.iloc[1]["binary_anomaly_indicator"]) is False
    assert scored.iloc[1]["unscorable_reason"] == "SOURCE_UNOBSERVED"


def test_genuine_observed_zero_preserved_as_scorable() -> None:
    dist_zero, _ = _synthetic_causal_features(n_days=80, zero_day_offset=65)
    cfg = IsolationForestModelConfig(
        feature_configuration="dual_update_core",
        geography_level="district",
        train_start="2025-09-01",
        train_end="2025-10-31",
    )
    bundle = train_isolation_forest(dist_zero, config=cfg)

    zero_date = pd.Timestamp("2025-09-01") + pd.Timedelta(days=65)
    row = dist_zero[(dist_zero["date"] == zero_date) & (dist_zero["district"] == "Dist1")]
    assert len(row) == 1
    assert bool(row.iloc[0]["biometric_observed"]) is True
    assert float(row.iloc[0]["total_bio"]) == 0.0

    scorable_mask, reasons = evaluate_ml_scorability(row, cfg)
    assert bool(scorable_mask[0]) is True
    assert reasons[0] is None

    scored = score_isolation_forest(row, bundle)
    assert scored.iloc[0]["scoring_status"] == "SCORABLE"
    assert np.isfinite(float(scored.iloc[0]["anomaly_score"]))


def test_non_finite_value_rejection(synthetic_features: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    dist_feats, _ = synthetic_features
    bad_df = dist_feats.copy()
    bad_df.iloc[40, bad_df.columns.get_loc("bio_log1p_dev_28d")] = np.inf

    with pytest.raises(ValueError, match="Non-finite|inf"):
        extract_ml_predictor_matrix(bad_df, FEATURE_CONFIGS["dual_update_core"])

    cfg = IsolationForestModelConfig(feature_configuration="dual_update_core", geography_level="district")
    with pytest.raises(ValueError, match="Non-finite|inf"):
        train_isolation_forest(bad_df, config=cfg)


def test_district_and_state_grain_separation(synthetic_features: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    dist_feats, state_feats = synthetic_features
    assert CONFIG_REQUIRED_GRAIN["dual_update_core"] == "district"
    assert CONFIG_REQUIRED_GRAIN["state_dual_update"] == "state"

    bad_dist_cfg = IsolationForestModelConfig(
        feature_configuration="dual_update_core",
        geography_level="state",
    )
    with pytest.raises(ValueError, match="requires geography_level='district'"):
        train_isolation_forest(state_feats, config=bad_dist_cfg)

    bad_state_cfg = IsolationForestModelConfig(
        feature_configuration="state_dual_update",
        geography_level="district",
    )
    with pytest.raises(ValueError, match="requires geography_level='state'"):
        train_isolation_forest(dist_feats, config=bad_state_cfg)

    state_cfg = IsolationForestModelConfig(
        feature_configuration="state_dual_update",
        geography_level="state",
    )
    state_bundle = train_isolation_forest(state_feats, config=state_cfg)
    with pytest.raises(ValueError, match="District/state separation violated"):
        score_isolation_forest(dist_feats, state_bundle)


def test_scoring_contract_and_undirected_guarantee(
    synthetic_features: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    dist_feats, _ = synthetic_features
    cfg = IsolationForestModelConfig(feature_configuration="dual_update_core", geography_level="district")
    bundle = train_isolation_forest(dist_feats, config=cfg)

    val_df = dist_feats[
        (dist_feats["date"] >= pd.Timestamp("2025-11-10"))
        & (dist_feats["date"] <= pd.Timestamp("2025-11-29"))
    ]
    scored = score_isolation_forest(val_df, bundle)
    assert tuple(scored.columns) == ML_OUTPUT_COLUMNS

    scorable = scored[scored["scoring_status"] == "SCORABLE"]
    assert len(scorable) > 0
    assert set(scorable["raw_iforest_direction"].unique()) == {"UNDIRECTED_MULTIVARIATE"}
    np.testing.assert_allclose(
        scorable["anomaly_score"].to_numpy(),
        -scorable["score_samples"].to_numpy(),
        atol=1e-6,
    )
    expected_flag = (scorable["decision_function_score"] < 0.0).to_numpy()
    np.testing.assert_array_equal(scorable["binary_anomaly_indicator"].astype(bool).to_numpy(), expected_flag)


def test_serialization_reload_and_tamper_detection(
    synthetic_features: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    dist_feats, _ = synthetic_features
    cfg = IsolationForestModelConfig(feature_configuration="dual_update_core", geography_level="district")
    bundle = train_isolation_forest(dist_feats, config=cfg)

    model_path, meta_path, meta = save_anomaly_model_artifact(
        bundle,
        artifacts_dir=tmp_path,
        selection_rationale="unit test serialization",
    )
    assert model_path.exists() and meta_path.exists()

    reloaded_bundle, reloaded_meta = load_and_verify_anomaly_model(
        model_path, metadata_path=meta_path, expected_sha256=meta["artifact_sha256"]
    )
    assert reloaded_meta["artifact_sha256"] == meta["artifact_sha256"]

    val_df = dist_feats[
        (dist_feats["date"] >= pd.Timestamp("2025-11-10"))
        & (dist_feats["date"] <= pd.Timestamp("2025-11-29"))
    ]
    s_mem = score_isolation_forest(val_df, bundle, artifact_reference=model_path.name)
    s_disk = score_isolation_forest(val_df, reloaded_bundle, artifact_reference=model_path.name)
    pd.testing.assert_series_equal(s_mem["decision_function_score"], s_disk["decision_function_score"])
    pd.testing.assert_series_equal(s_mem["anomaly_score"], s_disk["anomaly_score"])

    with pytest.raises(ValueError, match="SHA-256"):
        load_and_verify_anomaly_model(model_path, metadata_path=meta_path, expected_sha256="0" * 64)

    tampered_model = tmp_path / "tampered.joblib"
    shutil.copy2(model_path, tampered_model)
    with open(tampered_model, "ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        load_and_verify_anomaly_model(tampered_model, metadata_path=meta_path)


def test_synthetic_anomaly_detection_separation(
    synthetic_features: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    dist_feats, _ = synthetic_features
    cfg = IsolationForestModelConfig(
        feature_configuration="dual_update_core",
        geography_level="district",
        contamination=0.02,
    )
    bundle = train_isolation_forest(dist_feats, config=cfg)
    val_df = dist_feats[
        (dist_feats["date"] >= pd.Timestamp("2025-11-10"))
        & (dist_feats["date"] <= pd.Timestamp("2025-11-29"))
    ]

    syn_df, labels, _ = inject_synthetic_multivariate_anomalies(val_df, random_state=42, n_each_type=10)
    scored = score_isolation_forest(syn_df, bundle)
    norm_scores = scored.loc[~labels, "anomaly_score"].dropna().to_numpy()
    anom_scores = scored.loc[labels, "anomaly_score"].dropna().to_numpy()
    assert len(norm_scores) > 0 and len(anom_scores) > 0
    assert float(np.mean(anom_scores)) > float(np.mean(norm_scores))


def test_december_guard_enforced(synthetic_features: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    dist_feats, _ = synthetic_features
    dec_df = dist_feats.tail(3).copy()
    dec_df["date"] = pd.Timestamp("2025-12-01")
    cfg = IsolationForestModelConfig(feature_configuration="dual_update_core", geography_level="district")
    bundle = train_isolation_forest(dist_feats, config=cfg)

    with pytest.raises(DataPreparationError, match="December"):
        train_isolation_forest(pd.concat([dist_feats, dec_df], ignore_index=True), config=cfg)

    with pytest.raises(DataPreparationError, match="December"):
        score_isolation_forest(dec_df, bundle)


def test_saved_phase6_4_artifacts_integrity() -> None:
    manifest_path = ARTIFACT_DIR / "anomaly_model_experiment_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["december_data_accessed"] is False

    for key in ("selected_district_model", "selected_state_model"):
        entry = manifest[key]
        model_path = ARTIFACT_DIR / entry["artifact_filename"]
        meta_path = ARTIFACT_DIR / entry["artifact_filename"].replace(".joblib", ".metadata.json")
        assert model_path.exists() and meta_path.exists()

        actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        assert actual_sha == entry["artifact_sha256"]

        bundle, meta = load_and_verify_anomaly_model(
            model_path, metadata_path=meta_path, expected_sha256=entry["artifact_sha256"]
        )
        assert meta["december_data_accessed"] is False
        assert meta["model_params"] == {
            "n_estimators": 100,
            "max_samples": 256,
            "contamination": 0.02,
            "random_state": 42,
            "n_jobs": 1,
        }
        assert bundle.config.geography_level == entry["geography_level"]
