"""Read-only filesystem access guardrails and curated artifact registry."""

from __future__ import annotations

import hashlib
import ntpath
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

from .errors import ArtifactAccessDeniedError, ArtifactNotFoundError, ArtifactReadError


@dataclass(frozen=True)
class ApprovedArtifactSpec:
    """Server-registered read-only artifact descriptor."""

    artifact_id: str
    relative_path: str
    category: str
    file_format: str
    critical: bool
    compute_sha256: bool
    description: str


APPROVED_ARTIFACT_CATALOG: tuple[ApprovedArtifactSpec, ...] = (
    ApprovedArtifactSpec(
        artifact_id="national_daily_features",
        relative_path="data/processed/feature_store/national_daily_features.parquet",
        category="feature_store",
        file_format="parquet",
        critical=True,
        compute_sha256=False,
        description="National 115-day unified operational feature store",
    ),
    ApprovedArtifactSpec(
        artifact_id="state_daily_features",
        relative_path="data/processed/feature_store/state_daily_features.parquet",
        category="feature_store",
        file_format="parquet",
        critical=True,
        compute_sha256=False,
        description="State 3,831-row daily operational feature store",
    ),
    ApprovedArtifactSpec(
        artifact_id="district_daily_features",
        relative_path="data/processed/feature_store/district_daily_features.parquet",
        category="feature_store",
        file_format="parquet",
        critical=True,
        compute_sha256=False,
        description="District 81,446-row daily operational feature store",
    ),
    ApprovedArtifactSpec(
        artifact_id="district_summary_features",
        relative_path="data/processed/feature_store/district_summary_features.parquet",
        category="feature_store",
        file_format="parquet",
        critical=True,
        compute_sha256=False,
        description="Canonical 807-district static summary table",
    ),
    ApprovedArtifactSpec(
        artifact_id="reporting_coverage_statistics",
        relative_path="data/processed/analysis/reporting_coverage_statistics.csv",
        category="analysis",
        file_format="csv",
        critical=True,
        compute_sha256=True,
        description="Monthly Mar-Dec reporting regime summary",
    ),
    ApprovedArtifactSpec(
        artifact_id="state_descriptive_statistics",
        relative_path="data/processed/analysis/state_descriptive_statistics.csv",
        category="analysis",
        file_format="csv",
        critical=True,
        compute_sha256=True,
        description="36-state operational metrics and rankings",
    ),
    ApprovedArtifactSpec(
        artifact_id="forecast_eligibility_summary",
        relative_path="data/processed/forecasting/forecast_eligibility_summary.csv",
        category="forecasting",
        file_format="csv",
        critical=True,
        compute_sha256=True,
        description="Geographic cohort eligibility tiers (759 districts, 36 states, 1 national)",
    ),
    ApprovedArtifactSpec(
        artifact_id="baseline_test_predictions",
        relative_path="experiments/phase5/baselines/baseline_test_predictions.parquet",
        category="forecasting",
        file_format="parquet",
        critical=True,
        compute_sha256=False,
        description="Held-out December statistical baseline predictions",
    ),
    ApprovedArtifactSpec(
        artifact_id="ml_heldout_december_predictions",
        relative_path="experiments/phase5/ml/heldout_december/ml_heldout_december_predictions.parquet",
        category="forecasting",
        file_format="parquet",
        critical=True,
        compute_sha256=False,
        description="Held-out December matched ML vs baseline predictions",
    ),
    ApprovedArtifactSpec(
        artifact_id="ml_validation_selection_manifest",
        relative_path="experiments/phase5/ml/ml_validation_selection_manifest.json",
        category="forecasting",
        file_format="json",
        critical=True,
        compute_sha256=True,
        description="Frozen Phase 5.4.2 Batch 2 ML selection manifest",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase5_5_decision_policy",
        relative_path="configs/phase5_5_decision_policy.yaml",
        category="decision_layer",
        file_format="yaml",
        critical=True,
        compute_sha256=True,
        description="Frozen Phase 5.5 decision routing policy YAML",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_5_anomaly_calibration",
        relative_path="configs/phase6/phase6_5_anomaly_calibration.yaml",
        category="anomaly_detection",
        file_format="yaml",
        critical=True,
        compute_sha256=True,
        description="Locked Phase 6.5 calibration & severity scoring YAML",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_5_calibration_reference",
        relative_path="experiments/phase6/calibration/phase6_5_calibration_reference.json",
        category="anomaly_detection",
        file_format="json",
        critical=True,
        compute_sha256=True,
        description="Locked empirical CDF calibration knots from Sep 1-Nov 9",
    ),
    ApprovedArtifactSpec(
        artifact_id="district_iforest_model",
        relative_path="experiments/phase6/anomaly_models/district__dual_update_core__iforest_c0p02_s42_v1.joblib",
        category="anomaly_detection",
        file_format="joblib",
        critical=True,
        compute_sha256=True,
        description="Frozen district dual_update_core Isolation Forest artifact",
    ),
    ApprovedArtifactSpec(
        artifact_id="state_iforest_model",
        relative_path="experiments/phase6/anomaly_models/state__state_dual_update__iforest_c0p02_s42_v1.joblib",
        category="anomaly_detection",
        file_format="joblib",
        critical=True,
        compute_sha256=True,
        description="Frozen state_dual_update Isolation Forest artifact",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_6_integrity_manifest",
        relative_path="experiments/phase6/december_evaluation/phase6_6_integrity_manifest.json",
        category="anomaly_detection",
        file_format="json",
        critical=True,
        compute_sha256=True,
        description="Locked December 2025 evaluation integrity manifest",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_6_geographic_rollup",
        relative_path="experiments/phase6/december_evaluation/phase6_6_geographic_rollup.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=True,
        compute_sha256=True,
        description="December state-day and district rollup alert table",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_7_integrity_audit",
        relative_path="experiments/phase6/post_evaluation/phase6_7_integrity_audit.json",
        category="evaluation",
        file_format="json",
        critical=True,
        compute_sha256=True,
        description="Phase 6.7 protected hash audit and robustness ledger",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase2_duplicate_summary",
        relative_path="reports/phase2_duplicate_summary.csv",
        category="data_engineering",
        file_format="csv",
        critical=True,
        compute_sha256=False,
        description="Phase 2 raw row and deduplication reconciliation summary",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase2_quarantine_summary",
        relative_path="reports/phase2_quarantine_summary.csv",
        category="data_engineering",
        file_format="csv",
        critical=True,
        compute_sha256=False,
        description="Phase 2 quarantined malformed row counts by rule",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase3_coverage_report",
        relative_path="reports/phase3_coverage_report.csv",
        category="feature_store",
        file_format="csv",
        critical=True,
        compute_sha256=False,
        description="Phase 3 unified and per-category grain counts and spans",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase3_reconciliation_report",
        relative_path="reports/phase3_reconciliation_report.csv",
        category="feature_store",
        file_format="csv",
        critical=True,
        compute_sha256=False,
        description="Phase 3 cross-grain operational volume reconciliation checks",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase5_ml_vs_baseline_comparison",
        relative_path="reports/phase5_4_2_batch3_ml_vs_baseline_comparison.csv",
        category="forecasting",
        file_format="csv",
        critical=True,
        compute_sha256=False,
        description="Matched December held-out ML vs frozen baseline comparison across 8 combinations",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_anomaly_model_manifest",
        relative_path="experiments/phase6/anomaly_models/anomaly_model_experiment_manifest.json",
        category="anomaly_detection",
        file_format="json",
        critical=True,
        compute_sha256=False,
        description="Phase 6.4 Isolation Forest selected district and state models manifest",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_iforest_comparison",
        relative_path="experiments/phase6/anomaly_models/isolation_forest_candidate_comparison.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=True,
        compute_sha256=False,
        description="Phase 6.4 Isolation Forest candidate selection and synthetic sensitivity comparison",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_6_severity_summary",
        relative_path="experiments/phase6/december_evaluation/phase6_6_severity_summary.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=True,
        compute_sha256=False,
        description="Phase 6.6 Nov validation vs Dec holdout severity summary",
    ),
    ApprovedArtifactSpec(
        artifact_id="forecast_dataset_manifest",
        relative_path="data/processed/forecasting/forecast_dataset_manifest.csv",
        category="forecasting",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Phase 5.2 forecasting panel dataset coverage manifest",
    ),
    ApprovedArtifactSpec(
        artifact_id="forecast_split_summary",
        relative_path="data/processed/forecasting/forecast_split_summary.csv",
        category="forecasting",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Phase 5.2.1/5.2.2 split assignment and h=7 December purge summary",
    ),
    ApprovedArtifactSpec(
        artifact_id="baseline_validation_predictions",
        relative_path="experiments/phase5/baselines/baseline_validation_predictions.parquet",
        category="forecasting",
        file_format="parquet",
        critical=False,
        compute_sha256=False,
        description="Validation-window predictions across 5 statistical baselines",
    ),
    ApprovedArtifactSpec(
        artifact_id="baseline_validation_selection",
        relative_path="experiments/phase5/baselines/baseline_validation_selection.csv",
        category="forecasting",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Frozen validation selection across 12 baseline combinations",
    ),
    ApprovedArtifactSpec(
        artifact_id="baseline_validation_metrics",
        relative_path="experiments/phase5/baselines/baseline_validation_metrics.csv",
        category="forecasting",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Validation metrics across 5 baselines and 12 combinations",
    ),
    ApprovedArtifactSpec(
        artifact_id="baseline_test_metrics",
        relative_path="experiments/phase5/baselines/baseline_test_metrics.csv",
        category="forecasting",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Held-out December test metrics across 5 baselines and 12 combinations",
    ),
    ApprovedArtifactSpec(
        artifact_id="ml_validation_predictions",
        relative_path="experiments/phase5/ml/ml_validation_predictions.parquet",
        category="forecasting",
        file_format="parquet",
        critical=False,
        compute_sha256=False,
        description="Batch 2 validation predictions across ML configurations and cutoffs",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase5_4_2_batch2_model_comparison",
        relative_path="reports/phase5_4_2_batch2_model_comparison.csv",
        category="forecasting",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="96-row validation model comparison across 12 ML candidate configs",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase5_4_2_batch3_geography_error_analysis",
        relative_path="reports/phase5_4_2_batch3_geography_error_analysis.csv",
        category="forecasting",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="3,180-row held-out December geography-level error breakdown",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase5_4_2_batch3_test_manifest",
        relative_path="reports/phase5_4_2_batch3_test_manifest.json",
        category="forecasting",
        file_format="json",
        critical=False,
        compute_sha256=False,
        description="Phase 5.4.2 Batch 3 test execution manifest and artifact hashes",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase5_5_1_routing_matrix",
        relative_path="reports/phase5_5_1_routing_matrix.csv",
        category="decision_layer",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Phase 5.5 decision layer 8-combination routing matrix",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_5_detector_evaluation_summary",
        relative_path="experiments/phase6/calibration/phase6_5_detector_evaluation_summary.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Phase 6.5 pre-December calibration and validation detector summary",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_5_validation_severity_summary",
        relative_path="experiments/phase6/calibration/phase6_5_validation_severity_summary.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Nov 10-29 validation severity distribution summary",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_5_validation_state_geo_rollup",
        relative_path="experiments/phase6/calibration/phase6_5_validation_state_geo_rollup.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Nov 10-29 state-day and district rollup summary",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_5_state_iforest_investigation",
        relative_path="experiments/phase6/calibration/phase6_5_state_iforest_investigation.json",
        category="anomaly_detection",
        file_format="json",
        critical=False,
        compute_sha256=False,
        description="Diagnostic investigation of 0 validation alerts in state Isolation Forest",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_6_detector_summary",
        relative_path="experiments/phase6/december_evaluation/phase6_6_detector_summary.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Nov validation vs Dec holdout detector quantiles and trigger counts",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_6_district_geographic_rollup",
        relative_path="experiments/phase6/december_evaluation/phase6_6_district_geographic_rollup.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="2,277-row December district-by-target severity rollup summary",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_6_december_daily_pattern",
        relative_path="experiments/phase6/december_evaluation/phase6_6_december_daily_pattern.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="29-day December district severity pattern timeline",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_6_source_coverage",
        relative_path="experiments/phase6/december_evaluation/phase6_6_source_coverage.csv",
        category="anomaly_detection",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Nov vs Dec source availability coverage table",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_6_special_investigations",
        relative_path="experiments/phase6/december_evaluation/phase6_6_special_investigations.json",
        category="anomaly_detection",
        file_format="json",
        critical=False,
        compute_sha256=False,
        description="Locked December 20-day missing enrolment, state IF, two-window & Spearman investigations",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_7_december_23_alert_breakdown",
        relative_path="experiments/phase6/post_evaluation/phase6_7_december_23_alert_breakdown.csv",
        category="evaluation",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="56 post-hoc Dec 23 district alert breakdown records",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_7_detector_reliability_summary",
        relative_path="experiments/phase6/post_evaluation/phase6_7_detector_reliability_summary.csv",
        category="evaluation",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="Post-hoc detector corroboration vs solo trigger share ledger",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_7_reporting_breadth_analysis",
        relative_path="experiments/phase6/post_evaluation/phase6_7_reporting_breadth_analysis.csv",
        category="evaluation",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="44-day Nov-Dec daily reporting breadth and Dec 21-24 biometric contraction table",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_7_reporting_breadth_state_gaps",
        relative_path="experiments/phase6/post_evaluation/phase6_7_reporting_breadth_state_gaps.csv",
        category="evaluation",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="36-state Dec 21-24 biometric vs demographic retention table",
    ),
    ApprovedArtifactSpec(
        artifact_id="phase6_7_source_quality_robustness",
        relative_path="experiments/phase6/post_evaluation/phase6_7_source_quality_robustness.csv",
        category="evaluation",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="7 controlled source-quality robustness test checks",
    ),
    ApprovedArtifactSpec(
        artifact_id="district_descriptive_statistics",
        relative_path="data/processed/analysis/district_descriptive_statistics.csv",
        category="geography",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="807 canonical district descriptive operational statistics",
    ),
    ApprovedArtifactSpec(
        artifact_id="state_aliases",
        relative_path="configs/geography/state_aliases.csv",
        category="geography",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="52 raw-to-canonical state alias normalisation rules",
    ),
    ApprovedArtifactSpec(
        artifact_id="district_aliases",
        relative_path="configs/geography/district_aliases.csv",
        category="geography",
        file_format="csv",
        critical=False,
        compute_sha256=False,
        description="245 raw-to-canonical district alias normalisation rules",
    ),
)

ARTIFACT_BY_ID: dict[str, ApprovedArtifactSpec] = {
    spec.artifact_id: spec for spec in APPROVED_ARTIFACT_CATALOG
}


class ArtifactRegistry:
    """Enforces read-only access restricted strictly to approved directories."""

    def __init__(
        self,
        repo_root: Path,
        approved_relative_dirs: tuple[str, ...],
        forbidden_relative_roots: tuple[str, ...] = ("UIDAI", "data/raw", ".git", "src"),
    ) -> None:
        self._repo_root = repo_root.resolve()
        self._approved_rel_dirs = tuple(
            PurePosixPath(d.strip().strip("/")).as_posix() for d in approved_relative_dirs
        )
        self._forbidden_roots = tuple(
            PurePosixPath(d.strip().strip("/")).as_posix() for d in forbidden_relative_roots
        )
        self._approved_abs_dirs: tuple[Path, ...] = tuple(
            (self._repo_root / d).resolve() for d in self._approved_rel_dirs
        )

    @property
    def approved_relative_dirs(self) -> tuple[str, ...]:
        return self._approved_rel_dirs

    def check_approved_directories(self) -> tuple[int, int]:
        """Count how many approved directories currently exist and are readable."""
        accessible = 0
        for d in self._approved_abs_dirs:
            try:
                if d.is_dir():
                    accessible += 1
            except OSError:
                continue
        return accessible, len(self._approved_abs_dirs)

    def validate_internal_relative_path(self, raw_rel_path: str) -> Path:
        """Resolve an internal relative path strictly inside approved directories."""
        if not raw_rel_path or "\x00" in raw_rel_path:
            raise ArtifactAccessDeniedError("Invalid empty or null-byte artifact path.")

        decoded = unquote(raw_rel_path).replace("\\", "/").strip()
        if (
            decoded.startswith("/")
            or ntpath.isabs(decoded)
            or (len(decoded) >= 2 and decoded[1] == ":")
            or decoded.startswith("~")
        ):
            raise ArtifactAccessDeniedError("Absolute or home-relative filesystem paths are forbidden.")

        posix_path = PurePosixPath(decoded)
        if ".." in posix_path.parts:
            raise ArtifactAccessDeniedError("Directory traversal segments ('..') are forbidden.")

        normalized = posix_path.as_posix()
        for forbidden in self._forbidden_roots:
            if normalized == forbidden or normalized.startswith(f"{forbidden}/"):
                raise ArtifactAccessDeniedError(
                    f"Access to restricted project root '{forbidden}' is forbidden."
                )

        if not any(
            normalized == allowed or normalized.startswith(f"{allowed}/")
            for allowed in self._approved_rel_dirs
        ):
            raise ArtifactAccessDeniedError(
                "Requested path is outside approved read-only artifact directories."
            )

        candidate = self._repo_root / Path(*posix_path.parts)
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise ArtifactAccessDeniedError("Failed to safely resolve artifact path.") from exc

        # Ensure resolved target stays inside one of the approved resolved roots
        inside_approved = False
        for approved_dir in self._approved_abs_dirs:
            try:
                resolved.relative_to(approved_dir)
                inside_approved = True
                break
            except ValueError:
                continue
        if not inside_approved:
            raise ArtifactAccessDeniedError(
                "Resolved symlink or path escaped approved read-only directories."
            )

        return resolved

    def resolve_registered_artifact(self, artifact_id: str) -> tuple[ApprovedArtifactSpec, Path]:
        """Look up a server-registered artifact ID and verify existence."""
        spec = ARTIFACT_BY_ID.get(artifact_id)
        if spec is None:
            raise ArtifactAccessDeniedError(f"Unknown or unapproved artifact_id '{artifact_id}'.")

        resolved = self.validate_internal_relative_path(spec.relative_path)
        if not resolved.is_file():
            raise ArtifactNotFoundError(
                artifact_id=artifact_id,
                detail=f"Registered artifact '{spec.relative_path}' is missing on disk.",
            )
        return spec, resolved

    def inspect_registered_artifact(self, spec: ApprovedArtifactSpec) -> dict[str, object]:
        """Inspect artifact availability & metadata cleanly without loading full datasets."""
        try:
            resolved = self.validate_internal_relative_path(spec.relative_path)
        except ArtifactAccessDeniedError as exc:
            return {
                "artifact_id": spec.artifact_id,
                "relative_path": spec.relative_path,
                "category": spec.category,
                "file_format": spec.file_format,
                "critical": spec.critical,
                "exists": False,
                "readable": False,
                "size_bytes": None,
                "sha256_prefix": None,
                "note": exc.message,
            }

        if not resolved.is_file():
            return {
                "artifact_id": spec.artifact_id,
                "relative_path": spec.relative_path,
                "category": spec.category,
                "file_format": spec.file_format,
                "critical": spec.critical,
                "exists": False,
                "readable": False,
                "size_bytes": None,
                "sha256_prefix": None,
                "note": "Artifact missing on disk (degraded).",
            }

        try:
            size_bytes = resolved.stat().st_size
            sha_prefix = (
                _cached_sha256_prefix(str(resolved), size_bytes, resolved.stat().st_mtime_ns)
                if spec.compute_sha256
                else None
            )
            return {
                "artifact_id": spec.artifact_id,
                "relative_path": spec.relative_path,
                "category": spec.category,
                "file_format": spec.file_format,
                "critical": spec.critical,
                "exists": True,
                "readable": True,
                "size_bytes": size_bytes,
                "sha256_prefix": sha_prefix,
                "note": "OK",
            }
        except OSError as exc:
            raise ArtifactReadError(spec.artifact_id, str(exc)) from exc


@lru_cache(maxsize=64)
def _cached_sha256_prefix(resolved_path: str, size_bytes: int, mtime_ns: int) -> str:
    """Compute cached 16-char SHA-256 prefix without holding files open."""
    del size_bytes, mtime_ns  # part of cache key only
    h = hashlib.sha256()
    with open(resolved_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(262144), b""):
            h.update(chunk)
    return h.hexdigest()[:16]
