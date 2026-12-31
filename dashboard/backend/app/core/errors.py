"""Structured JSON error models and global exception handlers."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class ErrorCode(str, Enum):
    """Canonical machine-readable API error codes."""

    ARTIFACT_NOT_FOUND = "ARTIFACT_NOT_FOUND"
    ARTIFACT_ACCESS_DENIED = "ARTIFACT_ACCESS_DENIED"
    ARTIFACT_READ_ERROR = "ARTIFACT_READ_ERROR"
    RESOURCE_NOT_FOUND = "RESOURCE_NOT_FOUND"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    HTTP_ERROR = "HTTP_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class DashboardApiError(Exception):
    """Base domain exception producing structured JSON error responses."""

    def __init__(
        self,
        *,
        status_code: int,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}


class ArtifactNotFoundError(DashboardApiError):
    """Raised gracefully when a registered read-only artifact is missing on disk."""

    def __init__(self, artifact_id: str, detail: str | None = None) -> None:
        super().__init__(
            status_code=503,
            code=ErrorCode.ARTIFACT_NOT_FOUND,
            message=detail or f"Required read-only artifact '{artifact_id}' is unavailable.",
            details={"artifact_id": artifact_id},
        )


class ArtifactAccessDeniedError(DashboardApiError):
    """Raised when path traversal, unapproved roots, or arbitrary paths are requested."""

    def __init__(self, reason: str = "Requested path violates read-only directory policy.") -> None:
        super().__init__(
            status_code=403,
            code=ErrorCode.ARTIFACT_ACCESS_DENIED,
            message=reason,
            details={},
        )


class ArtifactReadError(DashboardApiError):
    """Raised when an approved artifact cannot be parsed cleanly."""

    def __init__(self, artifact_id: str, reason: str) -> None:
        super().__init__(
            status_code=500,
            code=ErrorCode.ARTIFACT_READ_ERROR,
            message=f"Failed to inspect artifact '{artifact_id}': {reason}",
            details={"artifact_id": artifact_id},
        )


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    return str(rid) if rid else f"req_{uuid4().hex[:12]}"


def build_error_payload(
    *,
    request: Request,
    code: ErrorCode,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build uniform JSON error body omitting OS paths and stack traces."""
    return {
        "status": "error",
        "error": {
            "code": code.value,
            "message": message,
            "details": details or {},
        },
        "timestamp_utc": _utc_iso(),
        "request_id": _request_id(request),
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Attach structured exception handlers to the FastAPI application."""

    @app.exception_handler(DashboardApiError)
    async def handle_domain_error(request: Request, exc: DashboardApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                request=request,
                code=exc.code,
                message=exc.message,
                details=exc.details,
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=build_error_payload(
                request=request,
                code=ErrorCode.VALIDATION_ERROR,
                message="Request parameter validation failed.",
                details={"issues": safe_errors},
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = ErrorCode.RESOURCE_NOT_FOUND if exc.status_code == 404 else ErrorCode.HTTP_ERROR
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                request=request,
                code=code,
                message=str(exc.detail),
                details={},
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content=build_error_payload(
                request=request,
                code=ErrorCode.INTERNAL_ERROR,
                message="An internal server error occurred while serving the request.",
                details={},
            ),
        )
