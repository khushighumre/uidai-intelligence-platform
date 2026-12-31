"""Health and system diagnostic endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas.system import HealthResponse, SystemInfoResponse
from ..services.system_service import SystemService

router = APIRouter(tags=["System"])


def _get_system_service(request: Request) -> SystemService:
    return request.app.state.system_service


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Backend liveness and read-only artifact root health check",
)
def get_health(request: Request) -> HealthResponse:
    """Return service liveness and availability count of approved read-only directories."""
    return _get_system_service(request).get_health()


@router.get(
    "/api/v1/system/info",
    response_model=SystemInfoResponse,
    summary="System metadata, governance disclosures, and artifact availability audit",
)
def get_system_info(request: Request) -> SystemInfoResponse:
    """Return safe platform configuration and availability status of registered artifacts."""
    return _get_system_service(request).get_system_info()
