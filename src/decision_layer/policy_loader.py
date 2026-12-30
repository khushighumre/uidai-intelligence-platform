"""Policy configuration, eligibility cohort, and frozen manifest loader (Phase 5.5.2 Batch B).

Reuses the existing SHA-256 file digest helper from `src.forecasting.ml_heldout_evaluation`
without modifying `src/forecasting/` or activating any production policy flags.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

from src.forecasting.ml_heldout_evaluation import _sha256_file

DEFAULT_POLICY_PATH = Path("configs/phase5_5_decision_policy.yaml")
DEFAULT_POLICY_VERSION = "phase5_5_1_proposed_v1"

CONSERVATIVE_BASELINE_MODE = "conservative_baseline"
SHADOW_ML_MODE = "shadow_ml"
ALLOWED_CONDITIONAL_MODES: tuple[str, ...] = (CONSERVATIVE_BASELINE_MODE, SHADOW_ML_MODE)
BASELINE_ONLY_GRAIN = "national"

# Authoritative cohort_tier labels observed in data/processed/forecasting/forecast_eligibility_summary.csv
AUTHORITATIVE_COHORT_TIERS: dict[str, str] = {
    "district": "sufficiently_observed",
    "state": "eligible_state_pooled",
    "national": "eligible_national_reference",
}

_REQUIRED_ELIGIBILITY_COLUMNS: tuple[str, ...] = (
    "geography_level",
    "geography_id",
    "sep_dec_union_days",
    "sep_dec_bio_days",
    "sep_dec_demo_days",
    "cohort_eligible",
    "cohort_tier",
    "cohort_exclusion_reason",
)


class PolicyIntegrityError(ValueError):
    """Raised when decision policy structure, metadata, or cross-references violate Phase 5.5.1 invariants."""

    def __init__(self, message: str, *, reason_code: str = "UNSUPPORTED_MODEL_CONFIG") -> None:
        super().__init__(message)
        self.reason_code = reason_code


class ManifestVerificationError(PolicyIntegrityError):
    """Raised when a frozen selection manifest is missing, tampered, or fails SHA-256 verification."""


@dataclass(frozen=True)
class PolicyMetadata:
    """Metadata block asserting proposed-design status and preventing silent production activation."""

    phase: str
    status: str
    is_production_active: bool
    created_date: str
    random_seed: int
    requires_phase_5_5_2_implementation_and_review: bool
    weekly_rolling_refits_validated: bool
    uncertainty_intervals_calibrated: bool


@dataclass(frozen=True)
class EvidenceSources:
    """Frozen source artifact locations and expected manifest SHA-256 digests."""

    consolidated_report: Path
    baseline_selection_manifest: Path
    baseline_selection_manifest_sha256: str
    baseline_test_metrics_csv: Path
    ml_selection_manifest: Path
    ml_selection_manifest_sha256: str
    ml_artifacts_dir: Path
    batch3_comparison_csv: Path
    batch3_geography_error_csv: Path
    batch3_test_manifest: Path
    eligibility_cohort_csv: Path


@dataclass(frozen=True)
class DistrictCohortRule:
    """Authoritative cohort requirements backed by `forecast_eligibility_summary.csv`."""

    required_cohort_tier_note: str
    authoritative_district_tier: str
    authoritative_state_tier: str
    authoritative_national_tier: str
    eligible_district_count: int
    total_canonical_districts: int
    excluded_district_count: int
    min_sep_dec_union_days: int
    min_sep_dec_bio_days: int
    min_sep_dec_demo_days: int


@dataclass(frozen=True)
class OriginHistoryGate:
    """Rolling pre-origin causal observation requirement."""

    min_observed_target_days_in_trailing_30d: int
    lookback_calendar_days: int


@dataclass(frozen=True)
class SupportedScope:
    """Approved targets, horizons, geographic grains, and disallowed ML features."""

    approved_targets: tuple[str, ...]
    approved_horizons: tuple[int, ...]
    approved_ml_or_hybrid_grains: tuple[str, ...]
    baseline_only_grains: tuple[str, ...]
    district_cohort_rule: DistrictCohortRule
    origin_history_gate: OriginHistoryGate
    forbidden_ml_features: tuple[str, ...]


@dataclass(frozen=True)
class FrozenMLReference:
    """Pinned Batch 2 winning ML configuration and cutoff artifact digest."""

    config_id: str
    model_family: str
    cutoff_date: str
    artifact_filename: str
    artifact_sha256: str


@dataclass(frozen=True)
class FrozenBaselineReference:
    """Pinned Phase 5.3.2 frozen validation baseline winner."""

    baseline_name: str


@dataclass(frozen=True)
class CombinationPolicyRule:
    """Routing rule and frozen references for one `(geography_level, target_name, forecast_horizon)` combo."""

    combination_key: str
    geography_level: str
    target_name: str
    forecast_horizon: int
    routing_status: str
    recommended_active_method: str
    recommended_active_model: str
    shadow_candidate_ml_model: str | None
    frozen_ml: FrozenMLReference
    frozen_baseline: FrozenBaselineReference
    metrics_summary: Mapping[str, Any]
    caution_note: str | None = None


@dataclass(frozen=True)
class NationalReferenceRule:
    """Baseline-only policy rule for national reference series."""

    combination_key: str
    routing_status: str
    baseline_name: str
    dec_test_wape: float


@dataclass(frozen=True)
class GeographyEligibilityEntry:
    """Canonical geography eligibility row parsed from `forecast_eligibility_summary.csv`."""

    geography_level: str
    geography_id: str
    sep_dec_union_days: int
    sep_dec_bio_days: int
    sep_dec_demo_days: int
    cohort_eligible: bool
    cohort_tier: str
    cohort_exclusion_reason: str | None


@dataclass(frozen=True)
class DecisionPolicyBundle:
    """Complete immutable Phase 5.5.2 verified decision policy, eligibility registry, and manifests."""

    policy_version: str
    policy_path: Path
    policy_sha256: str
    project_root: Path
    metadata: PolicyMetadata
    evidence_sources: EvidenceSources
    supported_scope: SupportedScope
    routing_status_enums: tuple[str, ...]
    forecast_status_enums: tuple[str, ...]
    eligibility_status_enums: tuple[str, ...]
    uncertainty_status_enums: tuple[str, ...]
    abstention_reason_codes: Mapping[str, str]
    tie_breaking_and_guardrails: tuple[str, ...]
    combination_rules: Mapping[str, CombinationPolicyRule]
    national_standalone_ml_allowed: bool
    national_rules: Mapping[str, NationalReferenceRule]
    primary_metrics_required: tuple[str, ...]
    low_volume_wape_warning_actual_sum_threshold: float
    prohibited_interpretations: tuple[str, ...]
    eligibility_registry: Mapping[tuple[str, str], GeographyEligibilityEntry]
    ml_manifest: Mapping[str, Any]
    ml_manifest_sha256: str
    baseline_manifest: Mapping[str, Any]
    baseline_manifest_sha256: str

    def get_combination_rule(
        self,
        *,
        target_name: str,
        forecast_horizon: int,
        geography_level: str,
    ) -> CombinationPolicyRule | None:
        """Return the combination rule for `(target_name, forecast_horizon, geography_level)` if present."""
        key = make_combination_key(target_name, forecast_horizon, geography_level)
        return self.combination_rules.get(key)

    def get_national_rule(
        self,
        *,
        target_name: str,
        forecast_horizon: int,
    ) -> NationalReferenceRule | None:
        """Return the baseline-only national rule for `(target_name, forecast_horizon)` if present."""
        key = make_combination_key(target_name, forecast_horizon, BASELINE_ONLY_GRAIN)
        return self.national_rules.get(key)

    def get_geography_entry(
        self,
        *,
        geography_level: str,
        geography_id: str,
    ) -> GeographyEligibilityEntry | None:
        """Look up a canonical geography entity cleanly by `(geography_level, geography_id)`."""
        return self.eligibility_registry.get((str(geography_level), str(geography_id)))


def make_combination_key(target_name: str, forecast_horizon: int, geography_level: str) -> str:
    """Build deterministic manifest/policy key `{target_name}__h{horizon}__{geography_level}`."""
    return f"{str(target_name)}__h{int(forecast_horizon)}__{str(geography_level)}"


def _resolve_path(project_root: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (project_root / path).resolve()


def _detect_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_verified_json_manifest(
    manifest_path: Path,
    *,
    expected_sha256: str,
    label: str,
    verify_hash: bool,
) -> tuple[dict[str, Any], str]:
    if not manifest_path.is_file():
        raise ManifestVerificationError(
            f"Frozen {label} manifest missing at {manifest_path}",
            reason_code="MISSING_MODEL_ARTIFACT",
        )
    actual_sha = _sha256_file(manifest_path)
    if verify_hash and actual_sha != expected_sha256:
        raise ManifestVerificationError(
            f"SHA-256 mismatch for {label} manifest ({manifest_path.name}): "
            f"expected={expected_sha256}, actual={actual_sha}",
            reason_code="ARTIFACT_HASH_MISMATCH",
        )
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestVerificationError(
            f"Corrupt JSON in {label} manifest {manifest_path}: {exc}",
            reason_code="ARTIFACT_HASH_MISMATCH",
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("selections"), dict):
        raise ManifestVerificationError(
            f"Invalid {label} manifest structure in {manifest_path}: expected dict with 'selections'.",
            reason_code="UNSUPPORTED_MODEL_CONFIG",
        )
    return payload, actual_sha


def _parse_policy_metadata(raw_meta: Mapping[str, Any]) -> PolicyMetadata:
    status = str(raw_meta.get("status", ""))
    is_prod_active = raw_meta.get("is_production_active")
    if status != "proposed_design_only" or is_prod_active is not False:
        raise PolicyIntegrityError(
            "Decision policy must preserve proposed_design_only status and is_production_active=False; "
            f"got status={status!r}, is_production_active={is_prod_active!r}."
        )
    return PolicyMetadata(
        phase=str(raw_meta["phase"]),
        status=status,
        is_production_active=bool(is_prod_active),
        created_date=str(raw_meta["created_date"]),
        random_seed=int(raw_meta["random_seed"]),
        requires_phase_5_5_2_implementation_and_review=bool(
            raw_meta["requires_phase_5_5_2_implementation_and_review"]
        ),
        weekly_rolling_refits_validated=bool(raw_meta["weekly_rolling_refits_validated"]),
        uncertainty_intervals_calibrated=bool(raw_meta["uncertainty_intervals_calibrated"]),
    )


def _parse_evidence_sources(raw_ev: Mapping[str, Any], project_root: Path) -> EvidenceSources:
    return EvidenceSources(
        consolidated_report=_resolve_path(project_root, raw_ev["consolidated_report"]),
        baseline_selection_manifest=_resolve_path(project_root, raw_ev["baseline_selection_manifest"]),
        baseline_selection_manifest_sha256=str(raw_ev["baseline_selection_manifest_sha256"]),
        baseline_test_metrics_csv=_resolve_path(project_root, raw_ev["baseline_test_metrics_csv"]),
        ml_selection_manifest=_resolve_path(project_root, raw_ev["ml_selection_manifest"]),
        ml_selection_manifest_sha256=str(raw_ev["ml_selection_manifest_sha256"]),
        ml_artifacts_dir=_resolve_path(project_root, raw_ev["ml_artifacts_dir"]),
        batch3_comparison_csv=_resolve_path(project_root, raw_ev["batch3_comparison_csv"]),
        batch3_geography_error_csv=_resolve_path(project_root, raw_ev["batch3_geography_error_csv"]),
        batch3_test_manifest=_resolve_path(project_root, raw_ev["batch3_test_manifest"]),
        eligibility_cohort_csv=_resolve_path(project_root, raw_ev["eligibility_cohort_csv"]),
    )


def _parse_supported_scope(raw_scope: Mapping[str, Any]) -> SupportedScope:
    raw_district_rule = raw_scope["district_cohort_rule"]
    district_rule = DistrictCohortRule(
        required_cohort_tier_note=str(raw_district_rule["required_cohort_tier"]),
        authoritative_district_tier=AUTHORITATIVE_COHORT_TIERS["district"],
        authoritative_state_tier=AUTHORITATIVE_COHORT_TIERS["state"],
        authoritative_national_tier=AUTHORITATIVE_COHORT_TIERS["national"],
        eligible_district_count=int(raw_district_rule["eligible_district_count"]),
        total_canonical_districts=int(raw_district_rule["total_canonical_districts"]),
        excluded_district_count=int(raw_district_rule["excluded_district_count"]),
        min_sep_dec_union_days=int(raw_district_rule["min_sep_dec_union_days"]),
        min_sep_dec_bio_days=int(raw_district_rule["min_sep_dec_bio_days"]),
        min_sep_dec_demo_days=int(raw_district_rule["min_sep_dec_demo_days"]),
    )
    raw_gate = raw_scope["origin_history_gate"]
    gate = OriginHistoryGate(
        min_observed_target_days_in_trailing_30d=int(raw_gate["min_observed_target_days_in_trailing_30d"]),
        lookback_calendar_days=int(raw_gate["lookback_calendar_days"]),
    )
    if gate.min_observed_target_days_in_trailing_30d < 1 or gate.lookback_calendar_days < gate.min_observed_target_days_in_trailing_30d:
        raise PolicyIntegrityError("Invalid origin_history_gate thresholds in policy YAML.")

    return SupportedScope(
        approved_targets=tuple(str(x) for x in raw_scope["approved_targets"]),
        approved_horizons=tuple(int(x) for x in raw_scope["approved_horizons"]),
        approved_ml_or_hybrid_grains=tuple(str(x) for x in raw_scope["approved_ml_or_hybrid_grains"]),
        baseline_only_grains=tuple(str(x) for x in raw_scope["baseline_only_grains"]),
        district_cohort_rule=district_rule,
        origin_history_gate=gate,
        forbidden_ml_features=tuple(str(x) for x in raw_scope["forbidden_ml_features"]),
    )


def _load_eligibility_registry(
    csv_path: Path,
    district_rule: DistrictCohortRule,
    *,
    strict_cohort_counts: bool,
) -> dict[tuple[str, str], GeographyEligibilityEntry]:
    if not csv_path.is_file():
        raise PolicyIntegrityError(f"Geography eligibility registry CSV missing at {csv_path}")
    df = pd.read_csv(csv_path)
    missing_cols = [c for c in _REQUIRED_ELIGIBILITY_COLUMNS if c not in df.columns]
    if missing_cols:
        raise PolicyIntegrityError(
            f"Eligibility CSV {csv_path.name} missing required columns: {missing_cols}"
        )

    registry: dict[tuple[str, str], GeographyEligibilityEntry] = {}
    for row in df.itertuples(index=False):
        level = str(row.geography_level)
        geo_id = str(row.geography_id)
        key = (level, geo_id)
        if key in registry:
            raise PolicyIntegrityError(f"Duplicate geography identity {key} in {csv_path.name}")

        raw_elig = row.cohort_eligible
        if isinstance(raw_elig, bool):
            eligible = raw_elig
        elif str(raw_elig).strip().lower() in {"true", "false"}:
            eligible = str(raw_elig).strip().lower() == "true"
        else:
            raise PolicyIntegrityError(f"Invalid cohort_eligible boolean value {raw_elig!r} for {key}.")

        tier = str(row.cohort_tier)
        if eligible and level in AUTHORITATIVE_COHORT_TIERS and tier != AUTHORITATIVE_COHORT_TIERS[level]:
            raise PolicyIntegrityError(
                f"Eligible geography {key} has unexpected cohort_tier={tier!r}; "
                f"expected {AUTHORITATIVE_COHORT_TIERS[level]!r}."
            )

        excl_reason = None if pd.isna(row.cohort_exclusion_reason) else str(row.cohort_exclusion_reason)
        registry[key] = GeographyEligibilityEntry(
            geography_level=level,
            geography_id=geo_id,
            sep_dec_union_days=int(row.sep_dec_union_days),
            sep_dec_bio_days=int(row.sep_dec_bio_days),
            sep_dec_demo_days=int(row.sep_dec_demo_days),
            cohort_eligible=eligible,
            cohort_tier=tier,
            cohort_exclusion_reason=excl_reason,
        )

    if strict_cohort_counts:
        districts = [e for e in registry.values() if e.geography_level == "district"]
        elig_districts = [e for e in districts if e.cohort_eligible]
        states = [e for e in registry.values() if e.geography_level == "state" and e.cohort_eligible]
        national = [e for e in registry.values() if e.geography_level == "national" and e.cohort_eligible]
        if len(districts) != district_rule.total_canonical_districts:
            raise PolicyIntegrityError(
                f"Canonical district count mismatch: expected={district_rule.total_canonical_districts}, actual={len(districts)}."
            )
        if len(elig_districts) != district_rule.eligible_district_count:
            raise PolicyIntegrityError(
                f"Eligible district count mismatch: expected={district_rule.eligible_district_count}, actual={len(elig_districts)}."
            )
        if len(districts) - len(elig_districts) != district_rule.excluded_district_count:
            raise PolicyIntegrityError("Excluded district count mismatch in eligibility registry.")
        if not states or not national:
            raise PolicyIntegrityError("Eligibility registry missing eligible state or national reference entries.")

    return registry


def _cross_validate_manifests(
    combination_rules: Mapping[str, CombinationPolicyRule],
    national_rules: Mapping[str, NationalReferenceRule],
    ml_manifest: Mapping[str, Any],
    baseline_manifest: Mapping[str, Any],
) -> None:
    if ml_manifest.get("december_test_accessed") is not False or ml_manifest.get("december_test_evaluated") is not False:
        raise ManifestVerificationError(
            "ML selection manifest does not assert december_test_accessed == False and december_test_evaluated == False.",
            reason_code="ARTIFACT_HASH_MISMATCH",
        )
    if baseline_manifest.get("test_data_accessed_during_selection") is not False:
        raise ManifestVerificationError(
            "Baseline selection manifest does not assert test_data_accessed_during_selection == False.",
            reason_code="ARTIFACT_HASH_MISMATCH",
        )

    ml_selections: Mapping[str, Any] = ml_manifest["selections"]
    bl_selections: Mapping[str, Any] = baseline_manifest["selections"]

    for combo_key, rule in combination_rules.items():
        if combo_key not in ml_selections:
            raise ManifestVerificationError(
                f"Policy combination {combo_key!r} absent from ML selection manifest.",
                reason_code="UNSUPPORTED_MODEL_CONFIG",
            )
        if combo_key not in bl_selections:
            raise ManifestVerificationError(
                f"Policy combination {combo_key!r} absent from baseline selection manifest.",
                reason_code="UNSUPPORTED_MODEL_CONFIG",
            )

        ml_sel = ml_selections[combo_key]
        bl_sel = bl_selections[combo_key]
        cutoff_list = ml_sel.get("cutoff_artifacts", [])
        if not cutoff_list:
            raise ManifestVerificationError(
                f"ML manifest entry {combo_key!r} has no cutoff_artifacts.",
                reason_code="MISSING_MODEL_ARTIFACT",
            )
        latest_ref = max(cutoff_list, key=lambda x: str(x["validation_cutoff"]))

        if (
            rule.frozen_ml.config_id != str(ml_sel.get("selected_config_id"))
            or rule.frozen_ml.model_family != str(ml_sel.get("model_family"))
            or rule.frozen_ml.cutoff_date != str(latest_ref.get("validation_cutoff"))
            or rule.frozen_ml.artifact_filename != str(latest_ref.get("artifact_filename"))
            or rule.frozen_ml.artifact_sha256 != str(latest_ref.get("artifact_sha256"))
        ):
            raise ManifestVerificationError(
                f"Policy frozen_ml pin for {combo_key!r} diverges from ML selection manifest.",
                reason_code="UNSUPPORTED_MODEL_CONFIG",
            )

        if rule.frozen_baseline.baseline_name != str(bl_sel.get("selected_baseline")) or (
            rule.frozen_baseline.baseline_name != str(ml_sel.get("baseline_selected_model"))
        ):
            raise ManifestVerificationError(
                f"Policy frozen_baseline pin for {combo_key!r} diverges from frozen manifests.",
                reason_code="UNSUPPORTED_MODEL_CONFIG",
            )

    for nat_key, nat_rule in national_rules.items():
        if nat_key not in bl_selections:
            raise ManifestVerificationError(
                f"National reference rule {nat_key!r} absent from baseline selection manifest.",
                reason_code="UNSUPPORTED_MODEL_CONFIG",
            )
        bl_sel = bl_selections[nat_key]
        if nat_rule.baseline_name != str(bl_sel.get("selected_baseline")):
            raise ManifestVerificationError(
                f"National baseline pin for {nat_key!r} diverges from baseline selection manifest.",
                reason_code="UNSUPPORTED_MODEL_CONFIG",
            )


def load_decision_policy(
    policy_path: Path | str = DEFAULT_POLICY_PATH,
    *,
    project_root: Path | None = None,
    verify_manifest_hashes: bool = True,
    strict_cohort_counts: bool = True,
) -> DecisionPolicyBundle:
    """Load, verify, and construct the immutable Phase 5.5 decision policy and registries."""
    root = project_root.resolve() if project_root is not None else _detect_project_root()
    resolved_policy_path = _resolve_path(root, policy_path)
    if not resolved_policy_path.is_file():
        raise FileNotFoundError(f"Decision policy YAML not found at {resolved_policy_path}")

    policy_sha = _sha256_file(resolved_policy_path)
    raw = yaml.safe_load(resolved_policy_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PolicyIntegrityError(f"Policy YAML {resolved_policy_path} did not parse to a mapping.")

    metadata = _parse_policy_metadata(raw["policy_metadata"])
    evidence = _parse_evidence_sources(raw["evidence_sources"], root)
    scope = _parse_supported_scope(raw["supported_scope"])

    routing_enums = tuple(str(x) for x in raw["routing_status_enums"])
    forecast_enums = tuple(str(x) for x in raw["forecast_status_enums"])
    eligibility_enums = tuple(str(x) for x in raw["eligibility_status_enums"])
    uncertainty_enums = tuple(str(x) for x in raw["uncertainty_status_enums"])
    if uncertainty_enums != ("UNAVAILABLE_NOT_CALIBRATED",):
        raise PolicyIntegrityError(
            f"Policy uncertainty_status_enums must remain locked to ('UNAVAILABLE_NOT_CALIBRATED',); got {uncertainty_enums}."
        )
    reason_codes = {str(k): str(v) for k, v in raw["abstention_reason_codes"].items()}

    rules_block = raw["decision_policy_rules"]
    guardrails = tuple(str(x) for x in rules_block["tie_breaking_and_guardrails"])
    combination_rules: dict[str, CombinationPolicyRule] = {}
    for combo_key, entry in rules_block["combinations"].items():
        expected_key = make_combination_key(
            str(entry["target_name"]),
            int(entry["forecast_horizon"]),
            str(entry["geography_level"]),
        )
        if str(combo_key) != expected_key:
            raise PolicyIntegrityError(f"Combination key {combo_key!r} != {expected_key!r}.")
        routing_status = str(entry["routing_status"])
        if routing_status not in routing_enums:
            raise PolicyIntegrityError(f"Invalid routing_status {routing_status!r} for {combo_key!r}.")
        raw_ml = entry["frozen_ml"]
        raw_bl = entry["frozen_baseline"]
        combination_rules[str(combo_key)] = CombinationPolicyRule(
            combination_key=str(combo_key),
            geography_level=str(entry["geography_level"]),
            target_name=str(entry["target_name"]),
            forecast_horizon=int(entry["forecast_horizon"]),
            routing_status=routing_status,
            recommended_active_method=str(entry["recommended_active_method"]),
            recommended_active_model=str(entry["recommended_active_model"]),
            shadow_candidate_ml_model=(
                str(entry["shadow_candidate_ml_model"]) if entry.get("shadow_candidate_ml_model") is not None else None
            ),
            frozen_ml=FrozenMLReference(
                config_id=str(raw_ml["config_id"]),
                model_family=str(raw_ml["model_family"]),
                cutoff_date=str(raw_ml["cutoff_date"]),
                artifact_filename=str(raw_ml["artifact_filename"]),
                artifact_sha256=str(raw_ml["artifact_sha256"]),
            ),
            frozen_baseline=FrozenBaselineReference(baseline_name=str(raw_bl["baseline_name"])),
            metrics_summary=dict(entry["metrics_summary"]),
            caution_note=str(entry["caution_note"]) if entry.get("caution_note") is not None else None,
        )

    raw_nat = raw["national_reference_only"]
    if raw_nat.get("standalone_ml_allowed") is not False:
        raise PolicyIntegrityError("national_reference_only.standalone_ml_allowed must remain False.")
    national_rules: dict[str, NationalReferenceRule] = {}
    for nat_key, entry in raw_nat["combinations"].items():
        routing_status = str(entry["routing_status"])
        if routing_status not in routing_enums:
            raise PolicyIntegrityError(f"Invalid national routing_status {routing_status!r} for {nat_key!r}.")
        national_rules[str(nat_key)] = NationalReferenceRule(
            combination_key=str(nat_key),
            routing_status=routing_status,
            baseline_name=str(entry["baseline_name"]),
            dec_test_wape=float(entry["dec_test_wape"]),
        )

    safeguards = raw["metric_and_geographic_safeguards"]
    ml_manifest, ml_sha = _load_verified_json_manifest(
        evidence.ml_selection_manifest,
        expected_sha256=evidence.ml_selection_manifest_sha256,
        label="ML validation selection",
        verify_hash=verify_manifest_hashes,
    )
    baseline_manifest, bl_sha = _load_verified_json_manifest(
        evidence.baseline_selection_manifest,
        expected_sha256=evidence.baseline_selection_manifest_sha256,
        label="baseline validation selection",
        verify_hash=verify_manifest_hashes,
    )
    _cross_validate_manifests(combination_rules, national_rules, ml_manifest, baseline_manifest)

    eligibility_registry = _load_eligibility_registry(
        evidence.eligibility_cohort_csv,
        scope.district_cohort_rule,
        strict_cohort_counts=strict_cohort_counts,
    )

    policy_version = str(raw["policy_metadata"].get("policy_version", DEFAULT_POLICY_VERSION))
    return DecisionPolicyBundle(
        policy_version=policy_version,
        policy_path=resolved_policy_path,
        policy_sha256=policy_sha,
        project_root=root,
        metadata=metadata,
        evidence_sources=evidence,
        supported_scope=scope,
        routing_status_enums=routing_enums,
        forecast_status_enums=forecast_enums,
        eligibility_status_enums=eligibility_enums,
        uncertainty_status_enums=uncertainty_enums,
        abstention_reason_codes=reason_codes,
        tie_breaking_and_guardrails=guardrails,
        combination_rules=combination_rules,
        national_standalone_ml_allowed=False,
        national_rules=national_rules,
        primary_metrics_required=tuple(str(x) for x in safeguards["primary_metrics_required"]),
        low_volume_wape_warning_actual_sum_threshold=float(safeguards["low_volume_wape_warning_actual_sum_threshold"]),
        prohibited_interpretations=tuple(str(x) for x in safeguards["prohibited_interpretations"]),
        eligibility_registry=eligibility_registry,
        ml_manifest=ml_manifest,
        ml_manifest_sha256=ml_sha,
        baseline_manifest=baseline_manifest,
        baseline_manifest_sha256=bl_sha,
    )
