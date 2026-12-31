"""Unit and integration tests for UIDAI Dashboard API Phase 8.1 foundation."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dashboard.backend.app.core.config import BackendSettings
from dashboard.backend.app.core.errors import ArtifactAccessDeniedError, ArtifactNotFoundError
from dashboard.backend.app.core.security import APPROVED_ARTIFACT_CATALOG, ArtifactRegistry
from dashboard.backend.app.main import app as default_app
from dashboard.backend.app.main import create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """TestClient bound cleanly to the live read-only repository app."""
    return TestClient(default_app)


def test_health_endpoint_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.headers.get("X-Request-ID")

    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "uidai-intelligence-dashboard-api"
    assert payload["production_active"] is False
    assert payload["read_only_mode"] is True
    assert payload["approved_directories_accessible"] == 5
    assert payload["approved_directories_total"] == 5
    assert payload["missing_critical_artifacts"] == 0


def test_system_info_reports_real_artifacts_and_hides_secrets(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SECRET_TEST_TOKEN_DO_NOT_LEAK", "super-secret-value-12345")
    response = client.get("/api/v1/system/info")
    assert response.status_code == 200

    body_text = response.text
    assert "super-secret-value-12345" not in body_text
    assert "SECRET_TEST_TOKEN_DO_NOT_LEAK" not in body_text
    assert "C:\\" not in body_text

    payload = response.json()
    assert payload["governance"]["production_active"] is False
    assert payload["governance"]["ground_truth_anomaly_labels"] is False
    assert payload["governance"]["arbitrary_file_paths_accepted"] is False
    assert payload["governance"]["sensitive_env_vars_exposed"] is False
    assert payload["dataset_scope"]["canonical_states"] == 36
    assert payload["dataset_scope"]["canonical_districts"] == 807
    assert payload["dataset_scope"]["tier1_forecast_districts"] == 759
    assert payload["artifacts_total"] == len(APPROVED_ARTIFACT_CATALOG)
    assert payload["artifacts_available"] == len(APPROVED_ARTIFACT_CATALOG)
    assert payload["artifacts_missing"] == 0


def test_openapi_and_api_docs_load(client: TestClient) -> None:
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    paths = openapi_resp.json()["paths"]
    assert "/health" in paths
    assert "/api/v1/system/info" in paths

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200
    assert "Swagger UI" in docs_resp.text

    redoc_resp = client.get("/redoc")
    assert redoc_resp.status_code == 200


def test_cors_allows_local_frontend_and_rejects_unknown_origin(client: TestClient) -> None:
    allowed = client.options(
        "/api/v1/system/info",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    get_allowed = client.get("/health", headers={"Origin": "http://127.0.0.1:3000"})
    assert get_allowed.status_code == 200
    assert get_allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:3000"

    blocked = client.get("/health", headers={"Origin": "https://untrusted.example.com"})
    assert blocked.status_code == 200
    assert "access-control-allow-origin" not in blocked.headers


def test_filesystem_access_restrictions(tmp_path: Path) -> None:
    approved_dir = tmp_path / "data" / "processed"
    approved_dir.mkdir(parents=True)
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    registry = ArtifactRegistry(
        repo_root=tmp_path,
        approved_relative_dirs=("data/processed", "configs"),
    )

    valid_resolved = registry.validate_internal_relative_path("data/processed/sample.parquet")
    assert valid_resolved == (approved_dir / "sample.parquet").resolve()

    blocked_inputs = [
        "",
        "   ",
        "data/processed/bad\x00.parquet",
        "/etc/passwd",
        "C:/Windows/win.ini",
        "~/secret.txt",
        "../secret.txt",
        "data/processed/../../secret.txt",
        "%2e%2e/secret.txt",
        "UIDAI/analysis/codes/csv_cleaner.py",
        "data/raw/biometric/sample.csv",
        ".git/HEAD",
        "src/forecasting/ml_features.py",
        "unknown_dir/file.json",
    ]
    for bad in blocked_inputs:
        with pytest.raises(ArtifactAccessDeniedError):
            registry.validate_internal_relative_path(bad)

    with pytest.raises(ArtifactAccessDeniedError):
        registry.resolve_registered_artifact("non_existent_arbitrary_id")

    # Symlink escape check (skip gracefully only if OS blocks symlink creation without privileges)
    symlink_path = approved_dir / "escape_link.txt"
    try:
        os.symlink(outside_file, symlink_path)
    except (OSError, NotImplementedError):
        return
    with pytest.raises(ArtifactAccessDeniedError):
        registry.validate_internal_relative_path("data/processed/escape_link.txt")


def test_graceful_handling_of_missing_artifacts(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    settings = BackendSettings(repo_root=tmp_path)
    isolated_app = create_app(settings=settings)
    isolated_client = TestClient(isolated_app)

    health_resp = isolated_client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "degraded"
    assert health_data["approved_directories_accessible"] == 1
    expected_missing_critical = sum(1 for spec in APPROVED_ARTIFACT_CATALOG if spec.critical)
    assert health_data["missing_critical_artifacts"] == expected_missing_critical

    info_resp = isolated_client.get("/api/v1/system/info")
    assert info_resp.status_code == 200
    info_data = info_resp.json()
    assert info_data["artifacts_available"] == 0
    assert info_data["artifacts_missing"] == len(APPROVED_ARTIFACT_CATALOG)

    registry = isolated_app.state.artifact_registry
    with pytest.raises(ArtifactNotFoundError):
        registry.resolve_registered_artifact("ml_validation_selection_manifest")


def test_structured_error_handling_and_request_id() -> None:
    test_app = create_app(BackendSettings(repo_root=default_app.state.settings.repo_root))

    @test_app.get("/_test/missing-artifact")
    def _raise_missing() -> None:
        raise ArtifactNotFoundError("demo_missing_id")

    @test_app.get("/_test/access-denied")
    def _raise_denied() -> None:
        raise ArtifactAccessDeniedError("Access denied in test")

    tc = TestClient(test_app, raise_server_exceptions=False)

    not_found_route = tc.get("/api/v1/nonexistent-route", headers={"X-Request-ID": "req-custom-404"})
    assert not_found_route.status_code == 404
    err_404 = not_found_route.json()
    assert err_404["status"] == "error"
    assert err_404["error"]["code"] == "RESOURCE_NOT_FOUND"
    assert err_404["request_id"] == "req-custom-404"

    missing_art = tc.get("/_test/missing-artifact")
    assert missing_art.status_code == 503
    assert missing_art.json()["error"]["code"] == "ARTIFACT_NOT_FOUND"

    denied = tc.get("/_test/access-denied")
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "ARTIFACT_ACCESS_DENIED"
