# Phase 8.1 — Interactive Dashboard System Architecture

**Project:** UIDAI Intelligence Platform  
**Scope:** Backend Foundation & Frontend-Ready Decoupled Architecture (`dashboard/`)

---

## 1. Architectural Stack & Layering

```text
+-------------------------------------------------------------------+
|  React + Vite + TypeScript + Tailwind CSS + Recharts + Leaflet    |  (Phase 8.2 - 8.4)
|  - Dark/Light ThemeProvider (CSS Custom Properties + Storage)     |
|  - Typed API Client -> /api/v1/* + /health                        |
+-------------------------------------------------------------------+
                                  |
                         HTTP / JSON (CORS)
                                  |
+-------------------------------------------------------------------+
|  FastAPI Backend (dashboard/backend/app/)             [Phase 8.1] |
|  - Routers: system (/health, /api/v1/system/info) + planned v1   |
|  - Pydantic v2 Schemas & Structured Error Envelope                |
|  - Strict Config & Security Guardrails (Read-Only Allowlist)      |
+-------------------------------------------------------------------+
                                  |
              Artifact / Data Access Layer (PyArrow + Pandas)
       - Predicate pushdown + column projection (no full RAM loads)
       - Server-side whitelisted logical artifact registry
       - Graceful missing-artifact degradation + LRU metadata cache
                                  |
+-------------------------------------------------------------------+
|  Frozen UIDAI Project Artifacts (STRICTLY READ-ONLY)              |
|  - data/processed/{feature_store,analysis,forecasting}/           |
|  - experiments/phase5/{baselines,ml}/                             |
|  - experiments/phase6/{anomaly_models,calibration,december_*,post}|
|  - configs/  &  reports/                                          |
+-------------------------------------------------------------------+
```

### Selected Technologies
- **Frontend (Phase 8.2–8.4 — Deferred):** React, Vite, TypeScript, Tailwind CSS (CSS-variable dark/light semantic tokens), Recharts (responsive themed time-series/bar/comparison plots), Leaflet (interactive geographic view with graceful tabular fallback where polygons are absent), React Router.
- **Backend (`dashboard/backend/` — Implemented in Phase 8.1):** Python `3.13`, FastAPI (`0.135.2`), Pydantic (`2.12.3`), PyArrow (`21.0.0`), Pandas (`2.3.3`), PyYAML (`6.0.3`), tested with `pytest` + `httpx` (`TestClient`).

---

## 2. Backend Package Organization (`dashboard/backend/app/`)

1. **`app/core/config.py` (`BackendSettings`):** Resolves repository root deterministically, loads non-secret runtime defaults (CORS localhost origins for Vite `5173` / `4173` and React dev `3000`, governance flags `is_production_active=False`, approved artifact root allowlist), and excludes sensitive environment variables.
2. **`app/core/security.py` (`ArtifactRegistry` & `safe_resolve_approved_path`):** Maintains an explicit server-side map of logical artifact keys (`national_daily_features`, `ml_validation_selection_manifest`, `phase6_6_integrity_manifest`, `phase6_7_integrity_audit`, etc.) to immutable relative paths inside `APPROVAL_ROOTS` (`data/processed`, `experiments/phase5`, `experiments/phase6`, `configs`, `reports`). Blocks traversal (`..`), arbitrary external paths, `UIDAI/`, `data/raw/`, and outbound symlink escapes.
3. **`app/core/errors.py`:** Defines structured `ApiErrorResponse` (`status`, `error.code`, `error.message`, `error.details`, `timestamp_utc`, `request_id`) across domain exceptions (`ArtifactNotFoundError`, `ArtifactAccessDeniedError`, `ArtifactCorruptedError`), `HTTPException`, `RequestValidationError` (`422`), and unhandled `500` traps (scrubbing internal stack traces/filesystem paths).
4. **`app/schemas/`:** Strictly typed Pydantic v2 models (`common.py`, `system.py`) specifying nullable semantics (`null` rather than synthetic zero substitution) and governance indicators (`production_active: false`, `ground_truth_labels_available: false`).
5. **`app/services/system_service.py`:** Metadata-first health and inventory verification using `os.stat` + `pyarrow.parquet.ParquetFile` schema reads + JSON manifest header reads without materializing multi-hundred-thousand-row Parquets in memory.
6. **`app/routers/`:** `system.py` implements `GET /health` and `GET /api/v1/system/info`; reserved router structure under `app/routers/` supports clean modular addition of `overview`, `forecasting`, `anomalies`, `geography`, and `evaluation` routers in Phases 8.2–8.3.

---

## 3. Data Access & Performance Strategy

1. **Zero Full-Dataset Reloads:** Endpoints for `/overview` and `/geography/summary` read tiny pre-aggregated summaries (`national_daily_features.parquet` `67 KB`, `district_summary_features.parquet` `128 KB`, `state_descriptive_statistics.csv` `12 KB`).
2. **PyArrow Predicate Pushdown & Column Projection:** Future `/api/v1/forecast/series` filters `baseline_test_predictions.parquet` and `ml_heldout_december_predictions.parquet` by `(geography_level, geography_id, target_name, forecast_horizon)` at the Arrow scanner layer before Pandas serialization.
3. **Anomaly Single-Entity Evaluation:** `/api/v1/anomalies/series` queries precomputed state rollups (`phase6_6_geographic_rollup.csv`, `phase6_5_validation_state_geo_rollup.csv`) directly for `geography_level=state`, and executes single-district cached projection against frozen `src/anomaly_detection` scorers when `geography_level=district` is requested (explicitly flagging non-persisted cache computation).
4. **Strict Immutability:** All open calls use read-only modes (`"r"` / `"rb"` / `pyarrow.parquet.read_table`). Startup computes zero writes inside `data/`, `experiments/`, `configs/`, or `reports/`.

---

## 4. Security & Governance Guardrails

- **No Arbitrary Path Parameters:** No HTTP query or body field ever maps to a user-provided file path. All lookups select from controlled enums (`target_name`, `geography_level`, `geography_id`, `split`) or server-side registry IDs.
- **No Secret Leakage:** `os.environ` is never serialized into `/api/v1/system/info` or error responses. Absolute Windows filesystem roots are omitted from public HTTP JSON payloads (`relative_path` only).
- **Truthful Non-Production Caveats:** Every response metadata envelope carries `production_active: false` and explicit missing-vs-zero & non-fraud governance notices matching Phases 5.5 and 6.6–6.7.
