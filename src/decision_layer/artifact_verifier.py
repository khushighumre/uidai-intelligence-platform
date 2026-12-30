"""Verified frozen ML artifact loading for Phase 5.5.2 (Batch B).

Delegates SHA-256 verification, predictor-schema validation, and `joblib` loading to
`src.forecasting.ml_heldout_evaluation.load_and_verify_frozen_artifact` without
duplicating artifact verification logic or allowing silent model substitution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.decision_layer.policy_loader import (
    BASELINE_ONLY_GRAIN,
    DecisionPolicyBundle,
    make_combination_key,
)
from src.forecasting.ml_features import ML_ALL_PREDICTOR_COLUMNS
from src.forecasting.ml_heldout_evaluation import _sha256_file, load_and_verify_frozen_artifact


class ArtifactVerificationError(Exception):
    """Typed failure carrying Phase 5.5.1 abstention and eligibility classification."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str,
        eligibility_status: str = "INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.eligibility_status = eligibility_status


@dataclass(frozen=True)
class VerifiedFrozenArtifact:
    """Verified frozen Batch 2 ML pipeline with exact cryptographic and cutoff lineage."""

    combination_key: str
    config_id: str
    model_family: str
    training_cutoff_date: str
    artifact_filename: str
    artifact_sha256: str
    metadata_sha256: str
    predictor_columns: tuple[str, ...]
    pipeline: Any
    metadata: dict[str, Any]
    cutoff_ref: dict[str, Any]


def _verify_live_ml_manifest_hash(policy: DecisionPolicyBundle) -> None:
    manifest_path = policy.evidence_sources.ml_selection_manifest
    if not manifest_path.is_file():
        raise ArtifactVerificationError(
            f"Frozen ML selection manifest missing on disk: {manifest_path}",
            reason_code="MISSING_MODEL_ARTIFACT",
        )
    actual_sha = _sha256_file(manifest_path)
    expected_sha = policy.evidence_sources.ml_selection_manifest_sha256
    if actual_sha != expected_sha:
        raise ArtifactVerificationError(
            f"ML selection manifest SHA-256 mismatch on disk: expected={expected_sha}, actual={actual_sha}",
            reason_code="ARTIFACT_HASH_MISMATCH",
        )


def _map_loader_value_error(exc: ValueError) -> ArtifactVerificationError:
    msg = str(exc)
    if "Predictor schema mismatch" in msg:
        return ArtifactVerificationError(
            msg,
            reason_code="FEATURE_SCHEMA_MISMATCH",
            eligibility_status="INELIGIBLE_MISSING_OR_INVALID_FEATURES",
        )
    if "SHA-256 mismatch" in msg or "december_test_accessed" in msg:
        return ArtifactVerificationError(
            msg,
            reason_code="ARTIFACT_HASH_MISMATCH",
            eligibility_status="INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
        )
    return ArtifactVerificationError(
        msg,
        reason_code="UNSUPPORTED_MODEL_CONFIG",
        eligibility_status="INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
    )


def verify_and_load_combination_artifact(
    policy: DecisionPolicyBundle,
    *,
    target_name: str,
    forecast_horizon: int,
    geography_level: str,
    requested_config_id: str | None = None,
    verify_manifest_hash: bool = True,
) -> VerifiedFrozenArtifact:
    """Verify manifest alignment, SHA-256 checksums, and predictor schema before loading ML pipeline."""
    if str(geography_level) == BASELINE_ONLY_GRAIN:
        raise ArtifactVerificationError(
            "Standalone ML artifacts are strictly prohibited at national grain.",
            reason_code="UNSUPPORTED_NATIONAL_ML",
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
        )

    combo_key = make_combination_key(target_name, forecast_horizon, geography_level)
    rule = policy.combination_rules.get(combo_key)
    ml_selections = policy.ml_manifest.get("selections", {})
    if rule is None or combo_key not in ml_selections:
        raise ArtifactVerificationError(
            f"No frozen ML policy/manifest entry found for combination {combo_key!r}.",
            reason_code="UNSUPPORTED_MODEL_CONFIG",
            eligibility_status="INELIGIBLE_UNSUPPORTED_SCOPE",
        )

    if requested_config_id is not None and str(requested_config_id) != rule.frozen_ml.config_id:
        raise ArtifactVerificationError(
            f"Requested model configuration {requested_config_id!r} does not match frozen selection "
            f"{rule.frozen_ml.config_id!r} for {combo_key!r}; silent substitution is forbidden.",
            reason_code="UNSUPPORTED_MODEL_CONFIG",
            eligibility_status="INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
        )

    if verify_manifest_hash:
        _verify_live_ml_manifest_hash(policy)

    selection_entry = ml_selections[combo_key]
    artifacts_dir = policy.evidence_sources.ml_artifacts_dir
    try:
        pipeline, latest_ref, meta = load_and_verify_frozen_artifact(
            selection_entry,
            artifacts_dir=artifacts_dir,
        )
    except FileNotFoundError as exc:
        raise ArtifactVerificationError(
            str(exc),
            reason_code="MISSING_MODEL_ARTIFACT",
            eligibility_status="INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
        ) from exc
    except json.JSONDecodeError as exc:
        raise ArtifactVerificationError(
            f"Corrupt artifact metadata JSON for {combo_key!r}: {exc}",
            reason_code="ARTIFACT_HASH_MISMATCH",
            eligibility_status="INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
        ) from exc
    except ValueError as exc:
        raise _map_loader_value_error(exc) from exc

    art_filename = str(latest_ref["artifact_filename"])
    if (
        art_filename != rule.frozen_ml.artifact_filename
        or str(latest_ref["artifact_sha256"]) != rule.frozen_ml.artifact_sha256
        or str(latest_ref["validation_cutoff"]) != rule.frozen_ml.cutoff_date
    ):
        raise ArtifactVerificationError(
            f"Loaded cutoff artifact for {combo_key!r} does not match pinned policy frozen_ml reference.",
            reason_code="UNSUPPORTED_MODEL_CONFIG",
            eligibility_status="INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
        )

    if (
        str(meta.get("config_id")) != rule.frozen_ml.config_id
        or str(meta.get("model_family")) != rule.frozen_ml.model_family
        or str(meta.get("target_name")) != str(target_name)
        or int(meta.get("forecast_horizon", -1)) != int(forecast_horizon)
        or str(meta.get("geography_level")) != str(geography_level)
        or str(meta.get("validation_cutoff")) != rule.frozen_ml.cutoff_date
    ):
        raise ArtifactVerificationError(
            f"Artifact metadata identity mismatch for {art_filename}.",
            reason_code="UNSUPPORTED_MODEL_CONFIG",
            eligibility_status="INELIGIBLE_ARTIFACT_INTEGRITY_FAILURE",
        )

    meta_path = artifacts_dir / f"{Path(art_filename).stem}.metadata.json"
    meta_sha = _sha256_file(meta_path)

    return VerifiedFrozenArtifact(
        combination_key=combo_key,
        config_id=rule.frozen_ml.config_id,
        model_family=rule.frozen_ml.model_family,
        training_cutoff_date=rule.frozen_ml.cutoff_date,
        artifact_filename=art_filename,
        artifact_sha256=str(latest_ref["artifact_sha256"]),
        metadata_sha256=meta_sha,
        predictor_columns=tuple(ML_ALL_PREDICTOR_COLUMNS),
        pipeline=pipeline,
        metadata=meta,
        cutoff_ref=latest_ref,
    )


def try_verify_combination_artifact(
    policy: DecisionPolicyBundle,
    *,
    target_name: str,
    forecast_horizon: int,
    geography_level: str,
    requested_config_id: str | None = None,
    verify_manifest_hash: bool = True,
) -> tuple[VerifiedFrozenArtifact | None, ArtifactVerificationError | None]:
    """Non-throwing wrapper returning `(VerifiedFrozenArtifact, None)` or `(None, ArtifactVerificationError)`."""
    try:
        artifact = verify_and_load_combination_artifact(
            policy,
            target_name=target_name,
            forecast_horizon=forecast_horizon,
            geography_level=geography_level,
            requested_config_id=requested_config_id,
            verify_manifest_hash=verify_manifest_hash,
        )
        return artifact, None
    except ArtifactVerificationError as exc:
        return None, exc


def verify_all_frozen_artifacts(
    policy: DecisionPolicyBundle,
    *,
    verify_manifest_hash: bool = True,
) -> dict[str, VerifiedFrozenArtifact]:
    """Verify and load all frozen ML combination artifacts pinned by the decision policy."""
    verified: dict[str, VerifiedFrozenArtifact] = {}
    for combo_key, rule in policy.combination_rules.items():
        verified[combo_key] = verify_and_load_combination_artifact(
            policy,
            target_name=rule.target_name,
            forecast_horizon=rule.forecast_horizon,
            geography_level=rule.geography_level,
            verify_manifest_hash=verify_manifest_hash,
        )
    return verified
