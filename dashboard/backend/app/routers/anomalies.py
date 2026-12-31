"""FastAPI router for Phase 8.3 Anomaly Detection endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query, Request

from ..schemas.anomalies import (
    AnomalyAlertsResponse,
    AnomalyMetadataResponse,
    AnomalySeriesResponse,
    AnomalySummaryResponse,
)
from ..services.anomaly_service import AnomalyService

router = APIRouter(prefix="/api/v1/anomalies", tags=["Anomaly Detection"])


def _svc(request: Request) -> AnomalyService:
    return request.app.state.anomaly_service


@router.get("/metadata", response_model=AnomalyMetadataResponse)
def get_anomaly_metadata(request: Request) -> AnomalyMetadataResponse:
    """Return Phase 6 detector definitions, thresholds, cohorts, and caveats."""
    return _svc(request).get_metadata()


@router.get("/summary", response_model=AnomalySummaryResponse)
def get_anomaly_summary(
    request: Request,
    period: Literal["all", "dec_holdout", "nov_val"] = Query(default="all"),
    geography_level: Literal["all", "district", "state"] = Query(default="all"),
    target_name: Literal["all", "total_bio", "total_demo", "total_enroll"] = Query(default="all"),
) -> AnomalySummaryResponse:
    """Return severity distribution, detector evaluation quantiles, and reliability stats."""
    return _svc(request).get_summary(
        period=period,
        geography_level=geography_level,
        target_name=target_name,
    )


@router.get("/alerts", response_model=AnomalyAlertsResponse)
def get_anomaly_alerts(
    request: Request,
    source_view: Literal["state_daily", "district_rollup", "dec23_posthoc"] = Query(
        default="state_daily"
    ),
    period: Literal["dec_holdout", "nov_val", "all"] = Query(default="dec_holdout"),
    state: str | None = Query(default=None),
    district: str | None = Query(default=None),
    target_name: Literal["total_bio", "total_demo", "total_enroll"] | None = Query(default=None),
    category: Literal["biometric", "demographic", "enrolment"] | None = Query(default=None),
    min_severity: Literal["CRITICAL", "HIGH", "WATCH", "NORMAL", "NOT_SCORABLE"] | None = Query(
        default=None
    ),
    multi_district_only: bool = Query(default=False),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> AnomalyAlertsResponse:
    """Return paginated anomaly alerts and geographic rollups from locked Phase 6 outputs."""
    return _svc(request).get_alerts(
        source_view=source_view,
        period=period,
        state=state,
        district=district,
        target_name=target_name,
        category=category,
        min_severity=min_severity,
        multi_district_only=multi_district_only,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
        offset=offset,
    )


@router.get("/series", response_model=AnomalySeriesResponse)
def get_anomaly_series(
    request: Request,
    geography_level: Literal["state", "district"] = Query(...),
    geography_id: str = Query(..., min_length=1),
    target_name: Literal["total_bio", "total_demo", "total_enroll"] = Query(default="total_bio"),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
) -> AnomalySeriesResponse:
    """Return single-geography causal anomaly trajectory using frozen Phase 6 scorers."""
    return _svc(request).get_series(
        geography_level=geography_level,
        geography_id=geography_id,
        target_name=target_name,
        start_date=start_date,
        end_date=end_date,
    )
