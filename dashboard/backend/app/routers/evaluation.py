"""FastAPI router for Phase 8.3 Evaluation & Robustness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas.evaluation import (
    AnomalyEvaluationResponse,
    ForecastingEvaluationResponse,
    RobustnessEvaluationResponse,
)
from ..services.evaluation_service import EvaluationService

router = APIRouter(prefix="/api/v1/evaluation", tags=["Model Evaluation"])


def _svc(request: Request) -> EvaluationService:
    return request.app.state.evaluation_service


@router.get("/forecasting", response_model=ForecastingEvaluationResponse)
def get_forecasting_evaluation(request: Request) -> ForecastingEvaluationResponse:
    """Return held-out December forecasting comparison, bias, and parity diagnostics."""
    return _svc(request).get_forecasting_evaluation()


@router.get("/anomaly-detection", response_model=AnomalyEvaluationResponse)
def get_anomaly_evaluation(request: Request) -> AnomalyEvaluationResponse:
    """Return synthetic sensitivity benchmarks and real Nov vs Dec severity rates."""
    return _svc(request).get_anomaly_evaluation()


@router.get("/robustness", response_model=RobustnessEvaluationResponse)
def get_robustness_evaluation(request: Request) -> RobustnessEvaluationResponse:
    """Return Phase 6.7 source-quality invariants, Dec 23 audit, and hash verification."""
    return _svc(request).get_robustness_evaluation()
