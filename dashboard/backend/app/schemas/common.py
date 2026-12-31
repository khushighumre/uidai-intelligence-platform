"""Shared response envelopes and pagination schema contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class ErrorDetail(BaseModel):
    """Structured error detail payload."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    details: dict[str, Any]


class ApiErrorResponse(BaseModel):
    """Canonical error response envelope across all endpoints."""

    model_config = ConfigDict(frozen=True)

    status: str = "error"
    error: ErrorDetail
    timestamp_utc: str
    request_id: str


class PaginationMeta(BaseModel):
    """Pagination metadata contract for future table endpoints."""

    model_config = ConfigDict(frozen=True)

    total: int
    limit: int
    offset: int
    has_more: bool
