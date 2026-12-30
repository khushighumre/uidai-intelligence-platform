# Project Architecture (`uidai-intelligence-platform`)

This document details the modular layout, streaming data engineering architecture, unified feature store, and strict freezing boundaries separating upstream datasets from Phase 4–6 analytical subsystems.

Back to [README](../README.md).

---

## 1. Repository Layout

```text
uidai-intelligence-platform/
├── configs/
│   ├── geography/                   # Canonical 36-state & 807-district alias tables
│   ├── phase5_4_ml.yaml             # Phase 5 ML feature & grid configuration
│   ├── phase5_5_decision_policy.yaml # Frozen routing policy & manifest SHA-256 locks
│   └── phase6/
│       └── phase6_5_anomaly_calibration.yaml # Frozen Phase 6.5 calibration & severity policy
├── data/
│   ├── raw/                         # 12 immutable source CSVs (biometric, demographic, enrolment)
│   └── processed/
│       ├── *_clean.parquet          # Phase 2 cleaned tables
│       ├── quarantine/              # 89 auditable rejected rows
│       ├── aggregated/              # 12 per-category daily aggregate Parquets
│       ├── feature_store/           # 5 unified feature-store Parquets
│       ├── analysis/                # Phase 4 EDA, hypothesis, & outlier CSVs
│       └── forecasting/             # Phase 5.1-5.2 feasibility & cached panel Parquets
├── docs/                            # Technical subsystem documentation (Phase 6.8)
├── experiments/
│   ├── phase5/                      # Frozen Phase 5 baselines, 20 ML artifacts & Dec test results
│   └── phase6/                      # Anomaly models, calibration, Dec eval & post-eval diagnostics
├── notebooks/phase5/                # Google Colab CPU setup, readiness & baseline notebooks
├── reports/                         # Phase 1-6.7 analytical reports, figures, and CSV/JSON logs
├── src/
│   ├── data_engineering/            # Phases 1-3 ingestion, cleaning, aggregation, integration
│   ├── features/                    # Phase 3 operational, demographic, geo, temporal builders
│   ├── analysis/ & visualization/   # Phase 4 EDA, block bootstrap, FDR, MAD outliers & plots
│   ├── forecasting/                 # Phase 5.1-5.4 baselines, splits, ML features/training/eval
│   ├── decision_layer/              # Phase 5.5 fail-closed policy loader, verifier, router, engine
│   └── anomaly_detection/           # Phase 6.2-6.7 causal prep, 6 detectors, fusion, severity, audits
└── tests/                           # 153 automated pytest tests (test_data_cleaning .. test_phase6_7)
```

---

## 2. Data Engineering Pipeline (Phases 1–3)

### Phase 1: Dataset Discovery & Verification (`src/data_engineering/inspect_datasets.py`)
- Streams all `12` source CSVs in `100,000`-row chunks (`209.75 MB`, **`4,938,837` raw rows**).
- Confirms `%d-%m-%Y` dates (`2025-03-01` to `2025-12-31`), zero unparseable dates, zero missing cells, zero negative values, and logs SHA-256 checksums in [reports/phase1_validation_report.md](../reports/phase1_validation_report.md).

### Phase 2: Cleaning, Standardisation & Quarantine (`src/data_engineering/clean_datasets.py` & sub-modules)
- **Exact Deduplication (`duplicate_handler.py`):** Drops `591,454` full-row duplicates (`94,896` bio, `473,601` demo, `22,957` enroll) while intentionally preserving non-exact `(date, state, district, pincode)` key collisions across legacy spellings (`Orissa`/`Odisha`, `Ananthapur`/`Ananthapuramu`) for additive aggregation.
- **Geographic & Pincode Validation (`geographic_cleaner.py`, `pincode_validator.py`, `quarantine_manager.py`):** Collapses raw spellings into **`36` canonical States/UTs** and canonical district names via [configs/geography/](../configs/geography/geography_mapping_metadata.md), quarantining `89` malformed rows (`56` cross-state district mismatches, `23` placeholder `100000` geographies, `7` unmapped non-state tokens, `2` pincode conflicts, `1` `'?'` district). Retained rows reconcile identically to **`4,347,294`**.

### Phase 3: Additive Aggregation & Feature Store (`src/data_engineering/aggregation.py`, `geographic_integrator.py`, `src/features/`)
- Aggregates each cleaned category independently via chunked PyArrow batches (`200,000`-row batches; peak `926.85 MB`), then outer-joins by geography key (`110,189,952` total events: `68,261,022` biometric, `36,597,530` demographic, `5,331,400` enrolment; `21/21` reconciliation checks passed).
- Materializes five Parquet tables in `data/processed/feature_store/`:
  - `district_daily_features.parquet`: `81,446 × 69` (`7.54 MB`)
  - `state_daily_features.parquet`: `3,831 × 64` (`0.75 MB`)
  - `national_daily_features.parquet`: `115 × 64` (`0.07 MB`)
  - `district_summary_features.parquet`: `807 × 36` (`0.13 MB`, blocked from causal daily ML predictors)
  - `district_calendar_features.parquet`: `246,942 × 70` (`7.95 MB`, `807 districts × 306 days`; `165,496` unobserved slots preserved as `pd.NA`)

---

## 3. Analytical & Downstream Subsystems (Phases 4–6)

1. **Statistical Audit (`src/analysis/`, `src/visualization/`):** Quantifies severe right-skewness (`3.12` bio, `4.39` demo), Gini inequality (`0.6170` state, `0.4959` district), `B = 2,000` moving-block bootstrap weekday effect (`total_demo` significant `+111,182.0`, FDR `p = 3.998e-03`), and `540` cross-sectional IQR/MAD flags ([phase4_research_findings.md](../reports/phase4/phase4_research_findings.md)).
2. **Forecasting & Decision Routing (`src/forecasting/`, `src/decision_layer/`):** Consumes selective Sep–Dec feature-store projections (`388,448 × 36` panel) without modifying Phase 1–3 outputs; enforces `h=7` December purging and SHA-256 artifact routing. See [FORECASTING_SYSTEM.md](FORECASTING_SYSTEM.md).
3. **Anomaly Detection (`src/anomaly_detection/`):** Strictly decoupled from `src/forecasting/`, using PyArrow column projection (`21/69` district cols, `18/64` state cols) and contiguous NumPy `sliding_window_view` (`float32` outputs) to stay well within an `8 GB` CPU laptop memory budget. See [ANOMALY_DETECTION_SYSTEM.md](ANOMALY_DETECTION_SYSTEM.md).

---

## 4. Artifact Freezing & Decoupling Boundaries

- **Read-Only Upstream:** `data/raw/`, Phase 2/3 Parquets, `configs/phase5_*.yaml`, `experiments/phase5/`, `configs/phase6/phase6_5_anomaly_calibration.yaml`, `experiments/phase6/anomaly_models/`, `experiments/phase6/calibration/`, and `experiments/phase6/december_evaluation/` are SHA-256 locked (`16/16` protected Phase 5 & Phase 6 checksums verified intact).
- **Non-Production State:** Both decision routing (`configs/phase5_5_decision_policy.yaml`) and anomaly monitoring (`experiments/phase6/december_evaluation/phase6_6_integrity_manifest.json`) enforce `production_active = false`.
