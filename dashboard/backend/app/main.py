"""FastAPI application factory and isolated read-only middleware setup."""

from __future__ import annotations

from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .core.config import BackendSettings, get_settings
from .core.errors import register_exception_handlers
from .core.security import ArtifactRegistry
from .routers import anomalies, evaluation, forecasting, geography, overview, system
from .services.anomaly_service import AnomalyService
from .services.data_access import ReadOnlyArtifactStore
from .services.evaluation_service import EvaluationService
from .services.forecast_service import ForecastService
from .services.geography_service import GeographyService
from .services.overview_service import OverviewService
from .services.system_service import SystemService


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    """Construct the read-only FastAPI backend application."""
    cfg = settings or get_settings()

    app = FastAPI(
        title=cfg.app_name,
        description=cfg.app_description,
        version=cfg.api_version,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    registry = ArtifactRegistry(
        repo_root=cfg.repo_root,
        approved_relative_dirs=cfg.approved_relative_dirs,
        forbidden_relative_roots=cfg.forbidden_relative_roots,
    )
    store = ReadOnlyArtifactStore(settings=cfg, registry=registry)
    app.state.settings = cfg
    app.state.artifact_registry = registry
    app.state.artifact_store = store
    app.state.system_service = SystemService(settings=cfg, registry=registry)
    app.state.overview_service = OverviewService(settings=cfg, registry=registry)
    app.state.forecast_service = ForecastService(store=store)
    app.state.anomaly_service = AnomalyService(store=store)
    app.state.geography_service = GeographyService(store=store)
    app.state.evaluation_service = EvaluationService(store=store)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_allow_origins),
        allow_credentials=False,
        allow_methods=list(cfg.cors_allow_methods),
        allow_headers=list(cfg.cors_allow_headers),
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or f"req_{uuid4().hex[:12]}"
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response

    register_exception_handlers(app)
    app.include_router(system.router)
    app.include_router(overview.router)
    app.include_router(forecasting.router)
    app.include_router(anomalies.router)
    app.include_router(geography.router)
    app.include_router(evaluation.router)
    return app


app = create_app()
