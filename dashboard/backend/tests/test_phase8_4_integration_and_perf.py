"""Phase 8.4 full-contract 17-endpoint integration, security, and caching verification tests."""

from __future__ import annotations

import time
from fastapi.testclient import TestClient

from dashboard.backend.app.core.errors import ArtifactAccessDeniedError
from dashboard.backend.app.main import app as default_app


def test_all_17_active_endpoints_200_ok() -> None:
    tc = TestClient(default_app)
    endpoints = [
        ("/health", {}),
        ("/api/v1/system/info", {}),
        ("/api/v1/overview", {}),
        ("/api/v1/forecast/metadata", {}),
        ("/api/v1/forecast/summary", {"split": "heldout_december"}),
        (
            "/api/v1/forecast/series",
            {
                "geography_level": "district",
                "geography_id": "Maharashtra | Pune",
                "target_name": "total_demo",
                "forecast_horizon": 1,
                "split": "heldout_december",
            },
        ),
        ("/api/v1/forecast/comparison", {"geography_level": "district", "target_name": "total_bio", "forecast_horizon": 1, "limit": 10}),
        ("/api/v1/anomalies/metadata", {}),
        ("/api/v1/anomalies/summary", {"period": "dec_holdout"}),
        ("/api/v1/anomalies/alerts", {"source_view": "state_daily", "limit": 10}),
        (
            "/api/v1/anomalies/series",
            {"geography_level": "district", "geography_id": "Maharashtra | Thane", "target_name": "total_bio"},
        ),
        ("/api/v1/geography/summary", {}),
        ("/api/v1/geography/states", {"limit": 10}),
        ("/api/v1/geography/districts", {"limit": 10}),
        ("/api/v1/evaluation/forecasting", {}),
        ("/api/v1/evaluation/anomaly-detection", {}),
        ("/api/v1/evaluation/robustness", {}),
    ]
    assert len(endpoints) == 17
    for path, params in endpoints:
        resp = tc.get(path, params=params)
        assert resp.status_code == 200, f"{path} failed with {resp.status_code}: {resp.text}"


def test_empty_results_and_pagination_boundaries() -> None:
    tc = TestClient(default_app)

    # Search with no match -> clean empty items list and total == 0
    empty_dist = tc.get("/api/v1/geography/districts", params={"search": "NoSuchDistrictXYZ123"})
    assert empty_dist.status_code == 200
    assert empty_dist.json()["districts"] == []
    assert empty_dist.json()["pagination"]["total"] == 0
    assert empty_dist.json()["pagination"]["has_more"] is False

    empty_comp = tc.get("/api/v1/forecast/comparison", params={"search": "NoSuchDistrictXYZ123"})
    assert empty_comp.status_code == 200
    assert empty_comp.json()["geography_rows"] == []
    assert empty_comp.json()["pagination"]["total"] == 0

    # Offset past total -> empty slice cleanly, has_more False
    past_offset = tc.get("/api/v1/anomalies/alerts", params={"source_view": "dec23_posthoc", "limit": 20, "offset": 9999})
    assert past_offset.status_code == 200
    assert past_offset.json()["alerts"] == []
    assert past_offset.json()["pagination"]["has_more"] is False

    # Limit exceeding max 500 -> 422 VALIDATION_ERROR
    too_large = tc.get("/api/v1/anomalies/alerts", params={"limit": 501})
    assert too_large.status_code == 422
    assert too_large.json()["error"]["code"] == "VALIDATION_ERROR"


def test_invalid_parameters_and_excluded_geographies() -> None:
    tc = TestClient(default_app)

    # Invalid horizon in summary & comparison
    bad_h_sum = tc.get("/api/v1/forecast/summary", params={"forecast_horizon": 14})
    assert bad_h_sum.status_code == 422
    assert bad_h_sum.json()["error"]["code"] == "VALIDATION_ERROR"

    bad_h_comp = tc.get("/api/v1/forecast/comparison", params={"forecast_horizon": 30})
    assert bad_h_comp.status_code == 422

    # Invalid district format / missing state in anomalies series
    bad_fmt = tc.get(
        "/api/v1/anomalies/series",
        params={"geography_level": "district", "geography_id": "MissingPipeFormat", "target_name": "total_bio"},
    )
    assert bad_fmt.status_code == 422

    missing_st = tc.get(
        "/api/v1/anomalies/series",
        params={"geography_level": "state", "geography_id": "NonExistentState", "target_name": "total_bio"},
    )
    assert missing_st.status_code == 404


def test_cache_stability_and_read_only_security() -> None:
    tc = TestClient(default_app)
    registry = default_app.state.artifact_registry

    for bad in ("UIDAI/README.md", "data/raw/biometric/test.csv", "../secrets.json", ".git/config"):
        try:
            registry.validate_internal_relative_path(bad)
            raise AssertionError(f"Expected ArtifactAccessDeniedError for {bad}")
        except ArtifactAccessDeniedError:
            pass

    # Warm & measure repeated cached calls
    r1 = tc.get(
        "/api/v1/forecast/series",
        params={
            "geography_level": "state",
            "geography_id": "Maharashtra",
            "target_name": "total_demo",
            "forecast_horizon": 1,
            "split": "heldout_december",
        },
    )
    t0 = time.perf_counter()
    r2 = tc.get(
        "/api/v1/forecast/series",
        params={
            "geography_level": "state",
            "geography_id": "Maharashtra",
            "target_name": "total_demo",
            "forecast_horizon": 1,
            "split": "heldout_december",
        },
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json() == r2.json()
    assert elapsed_ms < 200.0

    # Verification: cached repeated evaluation call matches bitwise cleanly
    e1 = tc.get("/api/v1/evaluation/robustness")
    e2 = tc.get("/api/v1/evaluation/robustness")
    assert e1.status_code == 200 and e2.json() == e1.json()
