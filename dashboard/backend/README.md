# UIDAI Intelligence Platform — Dashboard Backend (`Phase 8.1`)

Isolated, strictly read-only FastAPI backend serving verified research artifacts, manifests, and diagnostics for the Phase 8 interactive dashboard.

---

## Governance & Safety Principles

- **Strictly Read-Only:** Never mutates `data/`, `experiments/`, `configs/`, `reports/`, or upstream `UIDAI/`.
- **Non-Production Scope:** Exposes `production_active = false` and explicit non-fraud / event-count disclosures across API responses.
- **No Arbitrary Path Access:** All filesystem access is bound to curated server-registered artifacts inside approved read-only directories (`data/processed`, `experiments/phase5`, `experiments/phase6`, `configs`, `reports`). `data/raw/`, `UIDAI/`, `.git/`, and `src/` are blocked.
- **No Secret Leakage:** Neither `os.environ` nor absolute local host paths are returned by public endpoints.

---

## Directory Structure

```text
dashboard/backend/
├── README.md
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI create_app() factory, CORS, request ID middleware
│   ├── core/
│   │   ├── config.py            # Frozen non-secret BackendSettings
│   │   ├── errors.py            # Structured ApiErrorResponse envelope & handlers
│   │   └── security.py          # ArtifactRegistry & path-traversal / root guardrails
│   ├── schemas/
│   │   ├── common.py            # Shared ApiErrorResponse & PaginationMeta
│   │   └── system.py            # HealthResponse & SystemInfoResponse
│   ├── services/
│   │   └── system_service.py    # Metadata-first health & artifact inspection
│   └── routers/
│       └── system.py            # GET /health & GET /api/v1/system/info
└── tests/
    └── test_backend_foundation.py
```

---

## Running Locally

From `uidai-intelligence-platform/dashboard/backend/`:

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Or from `uidai-intelligence-platform/`:

```bash
python -m uvicorn dashboard.backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

### Verified Endpoints (`Phases 8.1 – 8.3`)
- `GET /health` & `GET /api/v1/system/info` — Liveness, governance disclosures, and SHA-256/artifact registry audit (`54` registered artifacts).
- `GET /api/v1/overview` — Artifact-backed dataset, feature-store, forecasting, and anomaly summaries + national trajectory.
- `GET /api/v1/forecast/{metadata,summary,series,comparison}` — PyArrow-projected Phase 5 forecasting benchmarks and series (`heldout_december` & `validation`).
- `GET /api/v1/anomalies/{metadata,summary,alerts,series}` — Phase 6 detector summaries, paginated alerts (`state_daily`, `district_rollup`, `dec23_posthoc`), and cached single-entity frozen scoring.
- `GET /api/v1/geography/{summary,states,districts}` — Canonical `36`-state & `807`-district metrics, date filtering, and map boundary provenance notice.
- `GET /api/v1/evaluation/{forecasting,anomaly-detection,robustness}` — Real forecasting metrics, synthetic anomaly sensitivity benchmarks, and Phase 6.7 robustness invariants.
- `GET /docs` / `GET /redoc` / `GET /openapi.json` — Interactive OpenAPI documentation.

---

## Running Backend Tests

From `uidai-intelligence-platform/`:

```bash
python -m pytest dashboard/backend/tests/ -v
```
