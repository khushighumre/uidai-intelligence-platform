"""Focused unit tests for Phase 5.5.2 Batch B (policy loading & verified artifact loading)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from src.decision_layer import (
    CONSERVATIVE_BASELINE_MODE,
    SHADOW_ML_MODE,
    ArtifactVerificationError,
    ManifestVerificationError,
    PolicyIntegrityError,
    load_decision_policy,
    try_verify_combination_artifact,
    verify_all_frozen_artifacts,
    verify_and_load_combination_artifact,
)
from src.forecasting.ml_features import ML_ALL_PREDICTOR_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _setup_isolated_policy_root(
    tmp_path: Path,
    *,
    copy_combo_artifact: str | None = "total_demo__h1__district",
) -> Path:
    """Create an isolated workspace copy with policy YAML, manifests, eligibility CSV, and one artifact."""
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "experiments" / "phase5" / "ml" / "artifacts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "experiments" / "phase5" / "baselines").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "processed" / "forecasting").mkdir(parents=True, exist_ok=True)

    rel_files = (
        Path("configs/phase5_5_decision_policy.yaml"),
        Path("experiments/phase5/ml/ml_validation_selection_manifest.json"),
        Path("experiments/phase5/baselines/baseline_validation_selection_manifest.json"),
        Path("data/processed/forecasting/forecast_eligibility_summary.csv"),
    )
    for rel in rel_files:
        shutil.copy2(PROJECT_ROOT / rel, tmp_path / rel)

    if copy_combo_artifact is not None:
        ml_manifest = json.loads(
            (tmp_path / "experiments/phase5/ml/ml_validation_selection_manifest.json").read_text(encoding="utf-8")
        )
        cutoff_list = ml_manifest["selections"][copy_combo_artifact]["cutoff_artifacts"]
        latest_ref = max(cutoff_list, key=lambda x: str(x["validation_cutoff"]))
        art_name = latest_ref["artifact_filename"]
        meta_name = f"{Path(art_name).stem}.metadata.json"
        for name in (art_name, meta_name):
            src = PROJECT_ROOT / "experiments/phase5/ml/artifacts" / name
            dst = tmp_path / "experiments/phase5/ml/artifacts" / name
            shutil.copy2(src, dst)

    return tmp_path


def test_load_decision_policy_real_project_preserves_proposed_status() -> None:
    policy = load_decision_policy(project_root=PROJECT_ROOT)

    assert policy.policy_version == "phase5_5_1_proposed_v1"
    assert policy.metadata.status == "proposed_design_only"
    assert policy.metadata.is_production_active is False
    assert policy.metadata.uncertainty_intervals_calibrated is False
    assert policy.national_standalone_ml_allowed is False
    assert policy.uncertainty_status_enums == ("UNAVAILABLE_NOT_CALIBRATED",)
    assert len(policy.abstention_reason_codes) == 16
    assert len(policy.combination_rules) == 8
    assert len(policy.national_rules) == 4
    assert policy.supported_scope.origin_history_gate.min_observed_target_days_in_trailing_30d == 14
    assert policy.supported_scope.origin_history_gate.lookback_calendar_days == 30
    assert policy.low_volume_wape_warning_actual_sum_threshold == 500.0

    # Check approved conditional defaults without silently activating shadow ML
    assert CONSERVATIVE_BASELINE_MODE == "conservative_baseline"
    assert SHADOW_ML_MODE == "shadow_ml"
    bio_h1_dist = policy.get_combination_rule(
        target_name="total_bio",
        forecast_horizon=1,
        geography_level="district",
    )
    assert bio_h1_dist is not None
    assert bio_h1_dist.routing_status == "CONDITIONAL_CANDIDATE"
    assert bio_h1_dist.recommended_active_method == "baseline_safe_default"
    assert bio_h1_dist.recommended_active_model == "expanding_mean"
    assert bio_h1_dist.shadow_candidate_ml_model == "xgb_hist__l2_d4"


def test_eligibility_registry_uses_authoritative_csv_tiers() -> None:
    policy = load_decision_policy(project_root=PROJECT_ROOT)

    # YAML string is preserved purely as documentation note, never used literally against CSV
    assert policy.supported_scope.district_cohort_rule.required_cohort_tier_note == "eligible_state_pooled | sufficient_759"
    assert policy.supported_scope.district_cohort_rule.authoritative_district_tier == "sufficiently_observed"
    assert policy.supported_scope.district_cohort_rule.authoritative_state_tier == "eligible_state_pooled"
    assert policy.supported_scope.district_cohort_rule.authoritative_national_tier == "eligible_national_reference"

    districts = [e for e in policy.eligibility_registry.values() if e.geography_level == "district"]
    eligible_districts = [e for e in districts if e.cohort_eligible]
    excluded_districts = [e for e in districts if not e.cohort_eligible]
    states = [e for e in policy.eligibility_registry.values() if e.geography_level == "state"]
    national = policy.get_geography_entry(geography_level="national", geography_id="ALL_INDIA")

    assert len(districts) == 807
    assert len(eligible_districts) == 759
    assert len(excluded_districts) == 48
    assert all(e.cohort_tier == "sufficiently_observed" for e in eligible_districts)
    assert len(states) == 36
    assert all(e.cohort_eligible and e.cohort_tier == "eligible_state_pooled" for e in states)
    assert national is not None
    assert national.cohort_eligible is True
    assert national.cohort_tier == "eligible_national_reference"


def test_verify_all_eight_frozen_artifacts_on_disk() -> None:
    policy = load_decision_policy(project_root=PROJECT_ROOT)
    verified = verify_all_frozen_artifacts(policy)

    assert len(verified) == 8
    expected_cutoffs = {1: "2025-11-23", 7: "2025-11-16"}
    for combo_key, art in verified.items():
        rule = policy.combination_rules[combo_key]
        assert art.config_id == rule.frozen_ml.config_id
        assert art.artifact_filename == rule.frozen_ml.artifact_filename
        assert art.artifact_sha256 == rule.frozen_ml.artifact_sha256
        assert art.training_cutoff_date == expected_cutoffs[rule.forecast_horizon]
        assert art.metadata["december_test_accessed"] is False
        assert art.predictor_columns == tuple(ML_ALL_PREDICTOR_COLUMNS)
        assert hasattr(art.pipeline, "predict")


def test_policy_rejects_tampered_production_activation(tmp_path: Path) -> None:
    root = _setup_isolated_policy_root(tmp_path, copy_combo_artifact=None)
    policy_path = root / "configs/phase5_5_decision_policy.yaml"
    cfg = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    cfg["policy_metadata"]["is_production_active"] = True
    policy_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    with pytest.raises(PolicyIntegrityError, match="is_production_active=False"):
        load_decision_policy(project_root=root)


def test_manifest_sha256_mismatch_and_missing_manifest(tmp_path: Path) -> None:
    root = _setup_isolated_policy_root(tmp_path, copy_combo_artifact=None)
    ml_manifest_path = root / "experiments/phase5/ml/ml_validation_selection_manifest.json"
    original_bytes = ml_manifest_path.read_bytes()

    # Mutate whitespace so JSON still parses cleanly while SHA-256 differs
    ml_manifest_path.write_bytes(original_bytes + b"\n")
    with pytest.raises(ManifestVerificationError) as exc_info:
        load_decision_policy(project_root=root)
    assert exc_info.value.reason_code == "ARTIFACT_HASH_MISMATCH"

    ml_manifest_path.unlink()
    with pytest.raises(ManifestVerificationError) as exc_miss:
        load_decision_policy(project_root=root)
    assert exc_miss.value.reason_code == "MISSING_MODEL_ARTIFACT"


def test_artifact_missing_joblib_and_missing_metadata(tmp_path: Path) -> None:
    root = _setup_isolated_policy_root(tmp_path, copy_combo_artifact="total_demo__h1__district")
    policy = load_decision_policy(project_root=root)
    art_name = policy.combination_rules["total_demo__h1__district"].frozen_ml.artifact_filename
    art_path = root / "experiments/phase5/ml/artifacts" / art_name
    meta_path = root / "experiments/phase5/ml/artifacts" / f"{Path(art_name).stem}.metadata.json"

    art_bytes = art_path.read_bytes()
    art_path.unlink()
    with pytest.raises(ArtifactVerificationError) as exc_no_model:
        verify_and_load_combination_artifact(
            policy,
            target_name="total_demo",
            forecast_horizon=1,
            geography_level="district",
        )
    assert exc_no_model.value.reason_code == "MISSING_MODEL_ARTIFACT"

    art_path.write_bytes(art_bytes)
    meta_path.unlink()
    with pytest.raises(ArtifactVerificationError) as exc_no_meta:
        verify_and_load_combination_artifact(
            policy,
            target_name="total_demo",
            forecast_horizon=1,
            geography_level="district",
        )
    assert exc_no_meta.value.reason_code == "MISSING_MODEL_ARTIFACT"


def test_artifact_sha256_mismatch_and_december_flag_tamper(tmp_path: Path) -> None:
    root = _setup_isolated_policy_root(tmp_path, copy_combo_artifact="total_demo__h1__district")
    policy = load_decision_policy(project_root=root)
    art_name = policy.combination_rules["total_demo__h1__district"].frozen_ml.artifact_filename
    art_path = root / "experiments/phase5/ml/artifacts" / art_name
    meta_path = root / "experiments/phase5/ml/artifacts" / f"{Path(art_name).stem}.metadata.json"

    original_art = art_path.read_bytes()
    art_path.write_bytes(original_art + b"\x00")
    with pytest.raises(ArtifactVerificationError) as exc_hash:
        verify_and_load_combination_artifact(
            policy,
            target_name="total_demo",
            forecast_horizon=1,
            geography_level="district",
        )
    assert exc_hash.value.reason_code == "ARTIFACT_HASH_MISMATCH"

    art_path.write_bytes(original_art)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["december_test_accessed"] = True
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with pytest.raises(ArtifactVerificationError) as exc_dec:
        verify_and_load_combination_artifact(
            policy,
            target_name="total_demo",
            forecast_horizon=1,
            geography_level="district",
        )
    assert exc_dec.value.reason_code == "ARTIFACT_HASH_MISMATCH"


def test_artifact_feature_schema_mismatch_and_unsupported_requests(tmp_path: Path) -> None:
    root = _setup_isolated_policy_root(tmp_path, copy_combo_artifact="total_demo__h1__district")
    policy = load_decision_policy(project_root=root)
    art_name = policy.combination_rules["total_demo__h1__district"].frozen_ml.artifact_filename
    meta_path = root / "experiments/phase5/ml/artifacts" / f"{Path(art_name).stem}.metadata.json"

    # National ML is always prohibited
    art, err = try_verify_combination_artifact(
        policy,
        target_name="total_demo",
        forecast_horizon=1,
        geography_level="national",
    )
    assert art is None
    assert err is not None
    assert err.reason_code == "UNSUPPORTED_NATIONAL_ML"

    # Non-frozen explicit model request must fail with no silent fallback
    with pytest.raises(ArtifactVerificationError) as exc_cfg:
        verify_and_load_combination_artifact(
            policy,
            target_name="total_demo",
            forecast_horizon=1,
            geography_level="district",
            requested_config_id="ridge_raw__a10",
        )
    assert exc_cfg.value.reason_code == "UNSUPPORTED_MODEL_CONFIG"

    # Feature schema mismatch inside metadata.json
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["predictor_columns"] = list(ML_ALL_PREDICTOR_COLUMNS[:-1])
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with pytest.raises(ArtifactVerificationError) as exc_schema:
        verify_and_load_combination_artifact(
            policy,
            target_name="total_demo",
            forecast_horizon=1,
            geography_level="district",
        )
    assert exc_schema.value.reason_code == "FEATURE_SCHEMA_MISMATCH"


def test_live_manifest_tamper_after_policy_load_is_rejected(tmp_path: Path) -> None:
    root = _setup_isolated_policy_root(tmp_path, copy_combo_artifact="total_demo__h1__district")
    policy = load_decision_policy(project_root=root)

    manifest_path = root / "experiments/phase5/ml/ml_validation_selection_manifest.json"
    manifest_path.write_bytes(manifest_path.read_bytes() + b" ")

    with pytest.raises(ArtifactVerificationError) as exc_info:
        verify_and_load_combination_artifact(
            policy,
            target_name="total_demo",
            forecast_horizon=1,
            geography_level="district",
        )
    assert exc_info.value.reason_code == "ARTIFACT_HASH_MISMATCH"
