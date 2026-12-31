"""Pydantic response schemas for health and system information endpoints."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Liveness and approved artifact root accessibility status."""

    model_config = ConfigDict(frozen=True)

    status: str
    service: str
    version: str
    environment: str
    production_active: bool
    read_only_mode: bool
    timestamp_utc: str
    approved_directories_accessible: int
    approved_directories_total: int
    missing_critical_artifacts: int


class GovernanceInfo(BaseModel):
    """Non-production governance and truthfulness disclosures."""

    model_config = ConfigDict(frozen=True)

    production_active: bool
    read_only_mode: bool
    official_uidai_affiliation: bool
    ground_truth_anomaly_labels: bool
    arbitrary_file_paths_accepted: bool
    sensitive_env_vars_exposed: bool
    data_caveat: str


class DatasetScopeInfo(BaseModel):
    """Verified static study dimensions from Phases 1-6.8."""

    model_config = ConfigDict(frozen=True)

    study_date_start: str
    study_date_end: str
    dense_modeling_window: str
    canonical_states: int
    canonical_districts: int
    tier1_forecast_districts: int
    forecast_targets: list[str]
    forecast_horizons: list[int]
    anomaly_targets: list[str]


class ArtifactStatusItem(BaseModel):
    """Availability status of a single registered read-only artifact."""

    model_config = ConfigDict(frozen=True)

    artifact_id: str
    relative_path: str
    category: str
    file_format: str
    critical: bool
    exists: bool
    readable: bool
    size_bytes: int | None
    sha256_prefix: str | None
    note: str


class EndpointGroupStatus(BaseModel):
    """Phase 8 roadmap status per API endpoint group."""

    model_config = ConfigDict(frozen=True)

    group: str
    prefix: str
    status: str
    target_phase: str


class SystemInfoResponse(BaseModel):
    """Complete system diagnostics without leaking host OS secrets or paths."""

    model_config = ConfigDict(frozen=True)

    platform_name: str
    api_version: str
    environment: str
    timestamp_utc: str
    approved_relative_roots: list[str]
    governance: GovernanceInfo
    dataset_scope: DatasetScopeInfo
    artifacts_total: int
    artifacts_available: int
    artifacts_missing: int
    artifacts_checked: list[ArtifactStatusItem]
    endpoint_groups: list[EndpointGroupStatus]
