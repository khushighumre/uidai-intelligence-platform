"""Tests for GET /api/v1/overview artifact-backed dashboard endpoint."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dashboard.backend.app.core.config import BackendSettings
from dashboard.backend.app.main import app as default_app
from dashboard.backend.app.main import create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(default_app)


def test_overview_returns_verified_dataset_and_feature_store_counts(client: TestClient) -> None:
    resp = client.get("/api/v1/overview")
    assert resp.status_code == 200
    data = resp.json()

    assert data["product_name"] == "UIDAI Intelligence Platform"
    assert data["backend_status"] == "ok"

    ds = data["dataset"]
    assert ds["raw_records"] == 4938837
    assert ds["cleaned_records"] == 4347294
    assert ds["duplicates_removed"] == 591454
    assert ds["quarantined_records"] == 89
    assert ds["states_uts"] == 36
    assert ds["districts"] == 807
    assert ds["operational_events"] == 110189952
    assert ds["reconciliation_checks_passed"] == 21
    assert ds["reconciliation_checks_total"] == 21

    fs = data["feature_store"]
    assert fs["district_daily_rows"] == 81446
    assert fs["state_daily_rows"] == 3831
    assert fs["national_daily_rows"] == 115
    assert fs["district_summary_rows"] == 807


def test_overview_returns_verified_forecasting_and_anomaly_snapshots(client: TestClient) -> None:
    data = client.get("/api/v1/overview").json()

    fc = data["forecasting"]
    assert fc["targets"] == ["total_bio", "total_demo"]
    assert fc["horizons"] == [1, 7]
    assert fc["december_heldout_observations"] == 69801
    assert fc["total_comparisons"] == 8
    assert fc["ml_wins_count"] == 4
    assert fc["baseline_wins_count"] == 4
    assert fc["policy_production_active"] is False
    assert len(fc["comparisons"]) == 8

    anom = data["anomaly_detection"]
    assert len(anom["statistical_detectors"]) == 4
    assert anom["isolation_forest_levels"] == ["district", "state"]
    assert anom["calibration_locked"] is True
    assert anom["no_refit_verified"] is True
    assert anom["ground_truth_labels_available"] is False
    assert anom["dec_district_bio_high_crit"] == 61
    assert anom["dec_district_demo_high_crit"] == 37
    assert anom["dec_district_enroll_high_crit"] == 0

    assert len(data["architecture_stages"]) == 5
    assert len(data["coverage_regimes"]) == 10
    assert len(data["national_daily_series"]) == 115
    assert data["governance"]["production_active"] is False


def test_overview_date_filtering_and_validation(client: TestClient) -> None:
    sep_only = client.get(
        "/api/v1/overview",
        params={"start_date": "2025-09-01", "end_date": "2025-09-30"},
    )
    assert sep_only.status_code == 200
    series = sep_only.json()["national_daily_series"]
    assert len(series) == 30
    assert all("2025-09-01" <= row["date"] <= "2025-09-30" for row in series)

    bad_dates = client.get(
        "/api/v1/overview",
        params={"start_date": "2025-12-01", "end_date": "2025-11-01"},
    )
    assert bad_dates.status_code == 422
    assert bad_dates.json()["error"]["code"] == "VALIDATION_ERROR"


def test_overview_handles_missing_artifacts_gracefully(tmp_path: Path) -> None:
    (tmp_path / "reports").mkdir(parents=True)
    isolated_app = create_app(BackendSettings(repo_root=tmp_path))
    tc = TestClient(isolated_app)
    resp = tc.get("/api/v1/overview")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "ARTIFACT_NOT_FOUND"
