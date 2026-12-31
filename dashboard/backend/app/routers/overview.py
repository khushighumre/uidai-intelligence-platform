"""Overview API router exposing artifact-backed platform KPIs and snapshots."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Query, Request

from ..schemas.overview import OverviewResponse
from ..services.overview_service import OverviewService

router = APIRouter(prefix="/api/v1", tags=["Overview"])


def _get_overview_service(request: Request) -> OverviewService:
    return request.app.state.overview_service


@router.get(
    "/overview",
    response_model=OverviewResponse,
    summary="Verified platform KPIs, architecture, forecasting & anomaly snapshots",
)
def get_overview(
    request: Request,
    start_date: date | None = Query(
        default=None, description="Optional inclusive start date filter (YYYY-MM-DD)."
    ),
    end_date: date | None = Query(
        default=None, description="Optional inclusive end date filter (YYYY-MM-DD)."
    ),
) -> OverviewResponse:
    """Return verified dataset, feature-store, forecasting, and anomaly summaries."""
    return _get_overview_service(request).get_overview(
        start_date=start_date,
        end_date=end_date,
    )
