"""Read-only system health and artifact availability service."""

from __future__ import annotations

from datetime import datetime, timezone

from ..core.config import BackendSettings
from ..core.security import APPROVED_ARTIFACT_CATALOG, ArtifactRegistry
from ..schemas.system import (
    ArtifactStatusItem,
    DatasetScopeInfo,
    EndpointGroupStatus,
    GovernanceInfo,
    HealthResponse,
    SystemInfoResponse,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SystemService:
    """Inspects approved read-only artifact roots cleanly without bulk RAM loads."""

    def __init__(self, settings: BackendSettings, registry: ArtifactRegistry) -> None:
        self._settings = settings
        self._registry = registry

    def get_health(self) -> HealthResponse:
        """Compute non-blocking liveness status and check approved directories."""
        accessible, total = self._registry.check_approved_directories()
        missing_critical = 0
        for spec in APPROVED_ARTIFACT_CATALOG:
            if not spec.critical:
                continue
            status = self._registry.inspect_registered_artifact(spec)
            if not bool(status["exists"]):
                missing_critical += 1

        overall = "ok" if (accessible == total and missing_critical == 0) else "degraded"
        return HealthResponse(
            status=overall,
            service="uidai-intelligence-dashboard-api",
            version=self._settings.api_version,
            environment=self._settings.environment,
            production_active=self._settings.production_active,
            read_only_mode=self._settings.read_only_mode,
            timestamp_utc=_utc_now_iso(),
            approved_directories_accessible=accessible,
            approved_directories_total=total,
            missing_critical_artifacts=missing_critical,
        )

    def get_system_info(self) -> SystemInfoResponse:
        """Return safe system metadata, governance notices, and artifact audit."""
        items: list[ArtifactStatusItem] = []
        available = 0
        missing = 0
        for spec in APPROVED_ARTIFACT_CATALOG:
            raw = self._registry.inspect_registered_artifact(spec)
            item = ArtifactStatusItem(**raw)
            items.append(item)
            if item.exists:
                available += 1
            else:
                missing += 1

        return SystemInfoResponse(
            platform_name=self._settings.app_name,
            api_version=self._settings.api_version,
            environment=self._settings.environment,
            timestamp_utc=_utc_now_iso(),
            approved_relative_roots=list(self._registry.approved_relative_dirs),
            governance=GovernanceInfo(
                production_active=self._settings.production_active,
                read_only_mode=self._settings.read_only_mode,
                official_uidai_affiliation=False,
                ground_truth_anomaly_labels=self._settings.ground_truth_anomaly_labels,
                arbitrary_file_paths_accepted=False,
                sensitive_env_vars_exposed=False,
                data_caveat=(
                    "Operational Aadhaar transaction counts do not measure unique residents, "
                    "population-normalized demand, or verified fraud incidents."
                ),
            ),
            dataset_scope=DatasetScopeInfo(
                study_date_start="2025-03-01",
                study_date_end="2025-12-31",
                dense_modeling_window="2025-09-01 to 2025-12-31",
                canonical_states=36,
                canonical_districts=807,
                tier1_forecast_districts=759,
                forecast_targets=["total_bio", "total_demo"],
                forecast_horizons=[1, 7],
                anomaly_targets=["total_bio", "total_demo", "total_enroll"],
            ),
            artifacts_total=len(items),
            artifacts_available=available,
            artifacts_missing=missing,
            artifacts_checked=items,
            endpoint_groups=[
                EndpointGroupStatus(
                    group="system",
                    prefix="/health, /api/v1/system/info",
                    status="implemented",
                    target_phase="8.1",
                ),
                EndpointGroupStatus(
                    group="overview",
                    prefix="/api/v1/overview",
                    status="implemented",
                    target_phase="8.2",
                ),
                EndpointGroupStatus(
                    group="forecasting",
                    prefix="/api/v1/forecast/*",
                    status="implemented",
                    target_phase="8.3",
                ),
                EndpointGroupStatus(
                    group="anomalies",
                    prefix="/api/v1/anomalies/*",
                    status="implemented",
                    target_phase="8.3",
                ),
                EndpointGroupStatus(
                    group="geography",
                    prefix="/api/v1/geography/*",
                    status="implemented",
                    target_phase="8.3",
                ),
                EndpointGroupStatus(
                    group="evaluation",
                    prefix="/api/v1/evaluation/*",
                    status="implemented",
                    target_phase="8.3",
                ),
            ],
        )
