"""Configuration management for the UIDAI Intelligence Platform Dashboard API."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[4]
ALLOWED_ENVIRONMENTS = frozenset({"local-dev", "test", "staging-readonly"})


class BackendSettings(BaseModel):
    """Immutable settings container excluding sensitive environment variables."""

    model_config = ConfigDict(frozen=True)

    app_name: str = "UIDAI Intelligence Platform — Dashboard API"
    app_description: str = (
        "Read-only analytics and model artifact serving API for the independent "
        "UIDAI Intelligence Platform (Phases 1-6.8). Not affiliated with UIDAI; "
        "strictly non-production research dashboard."
    )
    api_version: str = "0.1.0"
    api_v1_prefix: str = "/api/v1"
    environment: str = "local-dev"
    repo_root: Path = Field(default=DEFAULT_REPO_ROOT)

    approved_relative_dirs: tuple[str, ...] = (
        "data/processed",
        "experiments/phase5",
        "experiments/phase6",
        "configs",
        "reports",
    )
    forbidden_relative_roots: tuple[str, ...] = (
        "UIDAI",
        "data/raw",
        ".git",
        "src",
    )

    cors_allow_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )
    cors_allow_methods: tuple[str, ...] = ("GET", "OPTIONS")
    cors_allow_headers: tuple[str, ...] = ("Content-Type", "Accept", "X-Request-ID")

    read_only_mode: bool = True
    production_active: bool = False
    ground_truth_anomaly_labels: bool = False
    max_page_size: int = 500
    default_page_size: int = 50


@lru_cache(maxsize=1)
def get_settings() -> BackendSettings:
    """Return cached non-secret backend settings."""
    raw_env = os.getenv("UIDAI_DASHBOARD_ENV", "local-dev").strip().lower()
    safe_env = raw_env if raw_env in ALLOWED_ENVIRONMENTS else "local-dev"
    return BackendSettings(environment=safe_env)
