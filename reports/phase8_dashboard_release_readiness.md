# UIDAI Intelligence Platform — Dashboard Release Readiness

**Assessment Date:** 2026-12-31  
**Policy Status:** Research Demonstration Ready (**`production_active = false`**, Non-Production / No Official UIDAI Affiliation)

---

## 1. Final Architecture & Pages

- **Backend:** FastAPI + Pydantic v2 + PyArrow + Pandas (`dashboard/backend/app/`), strictly read-only over curated server-registered IDs in `data/processed`, `experiments/phase5`, `experiments/phase6`, `configs`, and `reports` (`54` registered artifacts; arbitrary paths, `UIDAI/`, `data/raw/`, `.git/`, and `src/` blocked).
- **Frontend:** React `18` + Vite `5` + TypeScript `5` + Tailwind CSS `3` + Recharts + Lucide React (`dashboard/frontend/src/`), route-level `React.lazy` splitting with `Suspense`, CSS-variable Dark Navy & Light themes with OS detection + `localStorage` persistence (`uidai_theme_preference`).
- **Six Live Pages:**
  1. **Overview (`/`):** Audited KPIs (`4,938,837` raw / `4,347,294` cleaned / `36` States / `807` districts / `110,189,952` events / `69,801` forecast eval obs), architecture pipeline, national trends, forecasting (`4/8` wins) & anomaly snapshots, governance notice.
  2. **Forecasting (`/forecasting`):** Split/Grain/State/District/Target/Horizon selectors, Actual vs ML vs Baseline curves, 8-combo benchmark matrix, paginated geography errors.
  3. **Anomaly Detection (`/anomalies`):** Non-fraud disclaimer, single-unit lazy causal series preserving `NOT_SCORABLE`, Dec daily pattern, paginated multi-view alerts (`state_daily`, `district_rollup`, `dec23_posthoc`), Alert Evidence Inspector.
  4. **Geographic Intelligence (`/geography`):** 36-state / 807-district analytics, dynamic date filtering, category mix & Dec alert concentration bar charts, paginated district explorer, map provenance disclosure.
  5. **Model Evaluation (`/evaluation`):** Held-out Dec forecasting table, synthetic anomaly benchmarks (`ROC-AUC 0.9761`, `PR-AUC 0.6051`, combined `0.8353`), `Dec 21–24` breadth forensics, `7/7` invariants, detector reliability.
  6. **About (`/about`):** Architecture provenance, reproducibility commands, live artifact registry (`54/54` verified), research limitations, non-affiliation statement.

---

## 2. All 17 Active API Endpoints

| Group | Endpoints |
|---|---|
| **System (`2`)** | `GET /health`, `GET /api/v1/system/info` |
| **Overview (`1`)** | `GET /api/v1/overview` |
| **Forecasting (`4`)** | `GET /api/v1/forecast/metadata`, `/summary`, `/series`, `/comparison` |
| **Anomaly Detection (`4`)** | `GET /api/v1/anomalies/metadata`, `/summary`, `/alerts`, `/series` |
| **Geography (`3`)** | `GET /api/v1/geography/summary`, `/states`, `/districts` |
| **Evaluation (`3`)** | `GET /api/v1/evaluation/forecasting`, `/anomaly-detection`, `/robustness` |

---

## 3. Known Limitations & Governance Disclosures

1. **Research-Only Governance (`production_active = false`):** This repository is an independent technical analytics platform with zero official affiliation or endorsement from UIDAI.
2. **Zero Ground-Truth Operational Anomaly / Fraud Labels:** Phase 6 anomaly scores are unsupervised statistical/multivariate indicators; synthetic `ROC-AUC` (`0.9761`, `0.8353`) and `PR-AUC` (`0.6051`) measure perturbation sensitivity only, never real-world precision or fraud accuracy.
3. **No Local Verified GeoJSON Polygons:** `map_boundary_status.geojson_available = false`; Leaflet maps are omitted until post-2020 canonical 36-state / 807-district boundaries are sourced without polygon mismatches.
4. **Missing Telemetry & Forecast Intervals:** Operational counts exclude population denominators and upstream ETL sync logs (`Dec 21–24`), and forecast prediction intervals stay locked as `UNAVAILABLE_NOT_CALIBRATED`.
5. **Pre-Existing Frozen Test Note:** Core research suite tests outside `dashboard/` retain the untouched frozen Phase 5.5.2D `3e-14` ULP `RandomForestRegressor` float-equality assertion disclosed in Phases 5.5/6.8.
6. **Live Visual QA Pending Local Chrome Debugging:** Live HTTP/CORS and Vite production bundle checks passed `100%`, while rendered Dark/Light DOM screenshots across desktop/tablet/mobile viewports await local Chrome remote debugging (`chrome://inspect/#remote-debugging`).

---

## 4. Startup & Reproducibility Instructions

**Backend (Terminal 1, from `uidai-intelligence-platform/`):**
```bash
pip install -r dashboard/backend/requirements.txt
python -m uvicorn dashboard.backend.app.main:app --host 127.0.0.1 --port 8000
```

**Frontend (Terminal 2, from `uidai-intelligence-platform/dashboard/frontend/`):**
```bash
npm install
npm run dev
```
Open `http://127.0.0.1:5173` (or `npm run build && npm run preview` at `http://127.0.0.1:4173`).

**Automated Verification:**
```bash
# Backend integration & unit tests (23 passed, 0 failed)
python -m pytest dashboard/backend/tests/ -v

# Frontend strict TypeScript + Vite production build (0 errors, 0 chunk warnings)
cd dashboard/frontend && npm run build
```
