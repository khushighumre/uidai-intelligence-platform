# UIDAI Intelligence Platform — Dashboard Frontend (`Phase 8.2`)

Interactive React + TypeScript + Tailwind CSS dashboard frontend for the independent UIDAI Intelligence Platform.

---

## Tech Stack

- **Framework:** React `18` + TypeScript `5.6` + Vite `5.4`
- **Routing:** `react-router-dom` `v6`
- **Styling & Icons:** Tailwind CSS `3.4` (CSS-variable Dark/Light theme tokens) + `lucide-react`
- **Charts:** `recharts` (`LineChart`, `BarChart` with theme-aware palette and null-preserving lines)

---

## Directory Structure

```text
dashboard/frontend/
├── .env.example
├── index.html                   # Pre-paint theme initialization script (no flash of wrong theme)
├── package.json
├── tailwind.config.js           # Semantic CSS-variable color bindings (class-based dark mode)
├── tsconfig.json
├── vite.config.ts               # Local /api and /health dev proxy to 127.0.0.1:8000
└── src/
    ├── App.tsx                  # React Router routes (Overview + Phase 8.3 placeholders)
    ├── index.css                # Light (:root) and Dark (.dark) CSS variables from Phase 8.1 spec
    ├── context/ThemeContext.tsx # System theme detection, manual toggle, localStorage & chart palette
    ├── services/apiClient.ts    # Typed fetch client for /health and /api/v1/overview
    ├── types/api.ts             # Strict TypeScript contracts mirroring Pydantic schemas
    ├── utils/formatters.ts      # Locale formatting preserving "Not Observed" on nulls
    ├── components/
    │   ├── layout/AppShell.tsx  # Collapsible desktop sidebar, mobile drawer, topbar & theme switch
    │   ├── overview/
    │   │   ├── ArchitectureFlow.tsx
    │   │   └── OverviewCharts.tsx
    │   └── ui/
    │       ├── KpiCard.tsx
    │       └── StateFeedback.tsx # LoadingSkeleton, ErrorState, EmptyState
    └── pages/
        ├── OverviewPage.tsx     # Live KPIs, architecture, trends & snapshots
        ├── ForecastingPage.tsx  # Interactive ML vs baseline trajectories & metrics
        ├── AnomaliesPage.tsx    # Lazy causal traces, Dec daily pattern & alert inspector
        ├── GeographyPage.tsx    # 36-state / 807-district analytics & GeoJSON notice
        ├── EvaluationPage.tsx   # Forecasting, synthetic anomaly & robustness audits
        └── AboutPage.tsx        # Architecture, stack, caveats & artifact registry
```

---

## Running Locally

1. Start the Phase 8.1/8.2 FastAPI backend from `uidai-intelligence-platform/`:
   ```bash
   python -m uvicorn dashboard.backend.app.main:app --host 127.0.0.1 --port 8000
   ```
2. Install dependencies & launch Vite dev server from `uidai-intelligence-platform/dashboard/frontend/`:
   ```bash
   npm install
   npm run dev
   ```
3. Open `http://127.0.0.1:5173`. Optionally set `VITE_API_BASE_URL` in `.env` (defaults to `http://127.0.0.1:8000`).

---

## Production Build Verification

```bash
npm run build
```

Runs `tsc -b` strict TypeScript checking followed by `vite build` into `dist/`.
