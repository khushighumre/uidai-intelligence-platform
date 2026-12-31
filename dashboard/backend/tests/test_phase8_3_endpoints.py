"""Automated tests for Phase 8.3 Forecasting, Anomaly, Geography, and Evaluation APIs."""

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


def test_forecast_metadata_and_summary_exact_counts(client: TestClient) -> None:
    meta_resp = client.get("/api/v1/forecast/metadata")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert meta["targets"] == ["total_bio", "total_demo"]
    assert meta["horizons"] == [1, 7]
    assert len(meta["states"]) == 36
    assert len(meta["routing_matrix"]) == 8
    assert meta["production_active"] is False

    sum_resp = client.get("/api/v1/forecast/summary", params={"split": "heldout_december"})
    assert sum_resp.status_code == 200
    summary = sum_resp.json()
    assert summary["ml_wins_count"] == 4
    assert summary["ml_comparisons_count"] == 8
    assert len(summary["national_baseline_rows"]) == 4

    val_resp = client.get("/api/v1/forecast/summary", params={"split": "validation"})
    assert val_resp.status_code == 200
    assert val_resp.json()["ml_comparisons_count"] == 8


def test_forecast_series_filtering_and_error_guards(client: TestClient) -> None:
    # District ML + Baseline Dec series
    d_resp = client.get(
        "/api/v1/forecast/series",
        params={
            "geography_level": "district",
            "geography_id": "Maharashtra | Pune",
            "target_name": "total_demo",
            "forecast_horizon": 1,
            "split": "heldout_december",
        },
    )
    assert d_resp.status_code == 200
    d_data = d_resp.json()
    assert d_data["ml_available_for_scope"] is True
    assert d_data["active_policy_route"] == "ML_CANDIDATE"
    assert len(d_data["points"]) > 15

    # National baseline-only check
    nat_resp = client.get(
        "/api/v1/forecast/series",
        params={
            "geography_level": "national",
            "geography_id": "ALL_INDIA",
            "target_name": "total_bio",
            "forecast_horizon": 1,
            "split": "heldout_december",
        },
    )
    assert nat_resp.status_code == 200
    assert nat_resp.json()["ml_available_for_scope"] is False
    assert nat_resp.json()["active_policy_route"] == "BASELINE_ONLY"

    # Unknown geography -> 404
    unknown = client.get(
        "/api/v1/forecast/series",
        params={
            "geography_level": "district",
            "geography_id": "FakeState | FakeDistrict",
            "target_name": "total_bio",
            "forecast_horizon": 1,
        },
    )
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "RESOURCE_NOT_FOUND"


def test_forecast_comparison_pagination(client: TestClient) -> None:
    resp = client.get(
        "/api/v1/forecast/comparison",
        params={"geography_level": "district", "target_name": "total_bio", "forecast_horizon": 1, "limit": 15, "offset": 0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["pagination"]["limit"] == 15
    assert len(body["geography_rows"]) == 15
    assert body["pagination"]["total"] == 759
    assert len(body["candidate_models"]) == 12


def test_anomaly_metadata_summary_and_alerts_pagination(client: TestClient) -> None:
    meta = client.get("/api/v1/anomalies/metadata").json()
    assert len(meta["detectors"]) == 6
    assert meta["ground_truth_labels_available"] is False
    assert meta["missing_december_enrolment_days"] == 20

    summary = client.get("/api/v1/anomalies/summary", params={"period": "dec_holdout"}).json()
    assert summary["ground_truth_labels_available"] is False
    assert len(summary["daily_december_pattern"]) == 29
    assert len(summary["reliability_rows"]) == 6

    alerts = client.get(
        "/api/v1/anomalies/alerts",
        params={"source_view": "dec23_posthoc", "category": "biometric", "limit": 10, "offset": 0},
    ).json()
    assert alerts["pagination"]["total"] == 40
    assert len(alerts["alerts"]) == 10
    assert all(a["target_name"] == "total_bio" for a in alerts["alerts"])
    assert alerts["alerts"][0]["interpretation_caveat"] == "OPERATIONAL_ANOMALY_INDICATOR_NOT_FRAUD_OR_DEMAND"

    md_alerts = client.get(
        "/api/v1/anomalies/alerts",
        params={"source_view": "state_daily", "multi_district_only": True, "limit": 20},
    ).json()
    assert md_alerts["pagination"]["total"] == 3


def test_anomaly_lazy_series_preserves_missingness(client: TestClient) -> None:
    # Single district lazy frozen scoring (Maharashtra | Thane, Dec 23 expected CRITICAL)
    dist_series = client.get(
        "/api/v1/anomalies/series",
        params={
            "geography_level": "district",
            "geography_id": "Maharashtra | Thane",
            "target_name": "total_bio",
            "start_date": "2025-12-01",
            "end_date": "2025-12-31",
        },
    )
    assert dist_series.status_code == 200
    d_body = dist_series.json()
    assert d_body["ground_truth_labels_available"] is False
    dec23 = [p for p in d_body["points"] if p["date"] == "2025-12-23"]
    assert len(dec23) == 1
    assert dec23[0]["severity_tier"] == "CRITICAL"

    # Enrolment series preserves missing December days cleanly as NOT_SCORABLE and null raw_value
    enr = client.get(
        "/api/v1/anomalies/series",
        params={
            "geography_level": "state",
            "geography_id": "Maharashtra",
            "target_name": "total_enroll",
            "start_date": "2025-12-01",
            "end_date": "2025-12-31",
        },
    )
    assert enr.status_code == 200
    unobs = [p for p in enr.json()["points"] if not p["source_observed"]]
    assert len(unobs) > 0
    assert all(p["raw_value"] is None and p["severity_tier"] == "NOT_SCORABLE" for p in unobs)


def test_geography_endpoints(client: TestClient) -> None:
    summary = client.get("/api/v1/geography/summary").json()
    assert summary["canonical_states"] == 36
    assert summary["canonical_districts"] == 807
    assert summary["tier1_forecast_districts"] == 759
    assert summary["map_boundary_status"]["geojson_available"] is False

    states = client.get(
        "/api/v1/geography/states",
        params={"start_date": "2025-12-01", "end_date": "2025-12-31", "limit": 10},
    )
    assert states.status_code == 200
    st_body = states.json()
    assert st_body["date_filtered"] is True
    assert st_body["pagination"]["total"] == 36
    assert len(st_body["states"]) == 10

    districts = client.get(
        "/api/v1/geography/districts",
        params={"state": "Maharashtra", "search": "Pune", "limit": 10},
    )
    assert districts.status_code == 200
    d_body = districts.json()
    assert d_body["pagination"]["total"] == 1
    assert d_body["districts"][0]["geography_id"] == "Maharashtra | Pune"


def test_evaluation_endpoints_exact_metrics(client: TestClient) -> None:
    fc_eval = client.get("/api/v1/evaluation/forecasting").json()
    assert fc_eval["total_matched_dec_rows"] == 69801
    assert fc_eval["ml_wins_count"] == 4
    assert fc_eval["total_comparisons"] == 8

    anom_eval = client.get("/api/v1/evaluation/anomaly-detection").json()
    assert anom_eval["ground_truth_labels_available"] is False
    assert anom_eval["district_synthetic_roc_auc"] == 0.9761
    assert anom_eval["district_synthetic_pr_auc"] == 0.6051
    assert anom_eval["combined_mixed_synthetic_roc_auc"] == 0.8353

    rob = client.get("/api/v1/evaluation/robustness").json()
    assert rob["protected_hash_count_verified"] == 16
    assert rob["protected_hash_mismatches"] == 0
    assert rob["december_missing_enrolment_rows"] == 13830
    assert rob["december_enrolment_false_alerts"] == 0
    assert len(rob["invariant_checks"]) == 7
    assert all(c["passed"] for c in rob["invariant_checks"])


def test_missing_artifacts_and_invalid_params(tmp_path: Path) -> None:
    (tmp_path / "reports").mkdir()
    isolated_app = create_app(BackendSettings(repo_root=tmp_path))
    tc = TestClient(isolated_app)

    for path in (
        "/api/v1/forecast/metadata",
        "/api/v1/anomalies/metadata",
        "/api/v1/geography/summary",
        "/api/v1/evaluation/forecasting",
    ):
        resp = tc.get(path)
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "ARTIFACT_NOT_FOUND"

    bad_geo = tc.get("/api/v1/geography/states", params={"start_date": "2025-12-10", "end_date": "2025-12-01"})
    assert bad_geo.status_code == 422
    assert bad_geo.json()["error"]["code"] == "VALIDATION_ERROR"
