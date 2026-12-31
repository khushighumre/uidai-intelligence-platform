"""FastAPI router for Phase 8.3 Geographic Intelligence endpoints."""

from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Query, Request

from ..schemas.geography import (
    GeographyDistrictsResponse,
    GeographyStatesResponse,
    GeographySummaryResponse,
)
from ..services.geography_service import GeographyService

router = APIRouter(prefix="/api/v1/geography", tags=["Geographic Intelligence"])


def _svc(request: Request) -> GeographyService:
    return request.app.state.geography_service


@router.get("/summary", response_model=GeographySummaryResponse)
def get_geography_summary(request: Request) -> GeographySummaryResponse:
    """Return canonical state/district counts, volume totals, and GeoJSON status."""
    return _svc(request).get_summary()


@router.get("/states", response_model=GeographyStatesResponse)
def get_geography_states(
    request: Request,
    category: Literal["all", "biometric", "demographic", "enrolment"] = Query(default="all"),
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    sort_by: Literal[
        "total_operations",
        "total_bio",
        "total_demo",
        "total_enroll",
        "reporting_days",
        "anomaly_events",
        "state",
    ] = Query(default="total_operations"),
    order: Literal["desc", "asc"] = Query(default="desc"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> GeographyStatesResponse:
    """Return ranked state-level operational activity and December anomaly counts."""
    return _svc(request).get_states(
        category=category,
        start_date=start_date,
        end_date=end_date,
        sort_by=sort_by,
        order=order,
        limit=limit,
        offset=offset,
    )


@router.get("/districts", response_model=GeographyDistrictsResponse)
def get_geography_districts(
    request: Request,
    state: str | None = Query(default=None),
    cohort_tier: str | None = Query(default=None),
    category: Literal["all", "biometric", "demographic", "enrolment"] = Query(default="all"),
    search: str | None = Query(default=None),
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    sort_by: Literal[
        "total_operations",
        "total_bio",
        "total_demo",
        "total_enroll",
        "reporting_coverage_pct",
        "anomaly_events",
        "district",
    ] = Query(default="total_operations"),
    order: Literal["desc", "asc"] = Query(default="desc"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> GeographyDistrictsResponse:
    """Return paginated district-level activity, eligibility tiers, and anomaly counts."""
    return _svc(request).get_districts(
        state=state,
        cohort_tier=cohort_tier,
        category=category,
        search=search,
        start_date=start_date,
        end_date=end_date,
        sort_by=sort_by,
        order=order,
        limit=limit,
        offset=offset,
    )
