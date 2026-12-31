"""FastAPI router for Phase 8.3 Forecasting endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query, Request

from ..schemas.forecasting import (
    ForecastComparisonResponse,
    ForecastMetadataResponse,
    ForecastSeriesResponse,
    ForecastSummaryResponse,
)
from ..services.forecast_service import ForecastService

router = APIRouter(prefix="/api/v1/forecast", tags=["Forecasting"])


def _svc(request: Request) -> ForecastService:
    return request.app.state.forecast_service


@router.get("/metadata", response_model=ForecastMetadataResponse)
def get_forecast_metadata(request: Request) -> ForecastMetadataResponse:
    """Return supported forecasting scopes, cohorts, routing matrix, and purge audit."""
    return _svc(request).get_metadata()


@router.get("/summary", response_model=ForecastSummaryResponse)
def get_forecast_summary(
    request: Request,
    split: Literal["heldout_december", "validation"] = Query(default="heldout_december"),
    target_name: Literal["total_bio", "total_demo"] | None = Query(default=None),
    forecast_horizon: int | None = Query(default=None),
    geography_level: Literal["district", "state", "national"] | None = Query(default=None),
) -> ForecastSummaryResponse:
    """Return exact validation or held-out December benchmark comparison metrics."""
    return _svc(request).get_summary(
        split=split,
        target_name=target_name,
        forecast_horizon=forecast_horizon,
        geography_level=geography_level,
    )


@router.get("/series", response_model=ForecastSeriesResponse)
def get_forecast_series(
    request: Request,
    geography_level: Literal["district", "state", "national"] = Query(...),
    geography_id: str = Query(..., min_length=1),
    target_name: Literal["total_bio", "total_demo"] = Query(...),
    forecast_horizon: int = Query(...),
    split: Literal["heldout_december", "validation"] = Query(default="heldout_december"),
) -> ForecastSeriesResponse:
    """Return chronological actual vs ML vs frozen baseline series for one geography."""
    return _svc(request).get_series(
        geography_level=geography_level,
        geography_id=geography_id,
        target_name=target_name,
        forecast_horizon=forecast_horizon,
        split=split,
    )


@router.get("/comparison", response_model=ForecastComparisonResponse)
def get_forecast_comparison(
    request: Request,
    geography_level: Literal["district", "state", "national"] | None = Query(default=None),
    target_name: Literal["total_bio", "total_demo"] | None = Query(default=None),
    forecast_horizon: int | None = Query(default=None),
    parent_state: str | None = Query(default=None),
    search: str | None = Query(default=None),
    sort_by: Literal["error_volume_rank", "ml_wape", "ml_mae", "actual_sum", "wape_delta_pp"] = Query(
        default="error_volume_rank"
    ),
    order: Literal["asc", "desc"] = Query(default="asc"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> ForecastComparisonResponse:
    """Return paginated per-geography December error breakdowns and candidate validation rankings."""
    return _svc(request).get_comparison(
        geography_level=geography_level,
        target_name=target_name,
        forecast_horizon=forecast_horizon,
        parent_state=parent_state,
        search=search,
        sort_by=sort_by,
        order=order,
        limit=limit,
        offset=offset,
    )
