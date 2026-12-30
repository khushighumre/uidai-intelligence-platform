# UIDAI Intelligence Platform

An independent, research-grade data engineering, time-series forecasting, policy-driven routing, and causal anomaly detection platform built over aggregated Aadhaar biometric update, demographic update, and new enrolment records (March–December 2025).

> **Research & Governance Notice:** This repository is an independent technical implementation (`production_active = false`). Operational event counts represent recorded Aadhaar update/enrolment transactions—never unique residents, population-normalized demand, or verified fraud incidents. This project is not affiliated with or endorsed by UIDAI.

---

## Navigation

| Document | Focus |
|---|---|
| [Project Architecture](docs/PROJECT_ARCHITECTURE.md) | 11-stage system layout, repository modules, memory-bounded engineering, and artifact lineage |
| [Forecasting System](docs/FORECASTING_SYSTEM.md) | Phase 5 feasibility gates, causal `26`-predictor matrix, baselines vs. ML, and Phase 5.5 decision layer |
| [Anomaly Detection System](docs/ANOMALY_DETECTION_SYSTEM.md) | Phase 6.1–6.5 causal features, 6 detectors, 3-pillar fusion, deterministic severity, and geo rollups |
| [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md) | Complete validation, held-out December 2025 benchmarks, post-hoc diagnostics, runtime, and tests |
| [Reproducibility Guide](docs/REPRODUCIBILITY.md) | Python environment, verification commands, frozen artifacts, and cross-OS parity findings |
| [Known Limitations](docs/KNOWN_LIMITATIONS.md) | Missing ground-truth labels, missing ingestion telemetry, spillover risks, and regression note |

---

## A. Project Overview

### Problem Statement
Administrative Aadhaar transaction feeds exhibit severe right-skewness (`skew = 3.12` biometric, `4.39` demographic), sharp day-of-week cadence shifts, sparse monthly reporting snapshots (March–July 2025), a complete 31-day blackout (August 2025), intermittent source outages (notably 20 missing enrolment calendar days in December 2025 and a Dec 21–24 biometric contraction), and legacy spelling fragmentation across states and districts. Naive modeling or imputation converts missing reporting feeds into fabricated `-100%` operational drops or allows future target leakage across forecast horizons.

### What This Platform Implements
- **Auditable Data Engineering & Feature Store (Phases 1–3):** Exact deduplication, canonical 36-state / 807-district standardisation, quarantine ledger, chunked PyArrow aggregation, and missing-vs-zero semantics across `110,189,952` reconciled events.
- **Statistical & Regime Auditing (Phase 4 / 4.1–4.4):** Distributional inequality diagnostics, Benjamini–Hochberg FDR testing, and calendar-scaffold moving-block bootstrap weekday inference (`B = 2,000`).
- **Leakage-Safe Demand Forecasting (Phase 5.1–5.4.3):** Expanding chronological evaluation (`Sep–Nov` development -> untouched `Dec` test) comparing five stateless statistical baselines against pooled supervised ML ensembles across `8` approved `(grain × target × horizon)` scopes.
- **Fail-Closed Forecast Decision Layer (Phase 5.5.1–5.5.2):** Deterministic YAML-governed champion–challenger routing, live SHA-256 artifact checks, `16` explicit abstention codes, and strict non-fabrication of uncalibrated confidence intervals (`production_active = false`).
- **Causal Multi-Pillar Anomaly Detection (Phase 6.1–6.7):** Four causal statistical detectors plus two grain-separated `IsolationForest` models, empirical calibration without refitting on December, deterministic 5-tier severity assignment, multi-district state rollups, and post-evaluation robustness diagnostics.

---

## B. System Architecture

The end-to-end platform executes across **11 strictly separated layers**:

1. **Raw Data Ingestion (`Phase 1`):** Streamed discovery, schema auditing, and byte/SHA-256 verification of 12 immutable CSV files under `data/raw/`.
2. **Data Cleaning & Geographic Standardisation (`Phase 2`):** Deduplication, `%d-%m-%Y` date normalization, 6-digit pincode checks, canonical 36-state / 807-district mapping, and explicit quarantining (`data/processed/quarantine/`).
3. **Feature Engineering & Feature Store (`Phase 3`):** Category-independent additive aggregation from pincode-day upward to unified district, state, national, and 306-day calendar Parquets (`data/processed/feature_store/`).
4. **Exploratory & Statistical Analysis (`Phase 4`):** Inequality (`Gini`), within-district residual correlations, IQR/MAD outlier checks, and time-aware block-bootstrap tests (`reports/phase4/`).
5. **Demand Forecasting (`Phase 5.1–5.4`):** Feasibility gating (`759` Tier-1 districts, `36` states), `388,448 × 36` forecasting panel with `h=7` December purging, `5` statistical baselines, and `26`-predictor pooled ML checkpoints (`experiments/phase5/`).
6. **Forecast Decision Layer (`Phase 5.5`):** Policy loader, input/finiteness validator, deterministic router (`ML_CANDIDATE`, `CONDITIONAL_CANDIDATE`, `BASELINE_PREFERRED`), SHA-256 artifact verifier, and `24`-field canonical output contract (`src/decision_layer/`).
7. **Statistical Anomaly Detection (`Phase 6.2–6.3`):** Strictly `<= t-1` causal features feeding `Rolling Median + MAD`, `Weekday-Stratified MAD`, two-sided `CUSUM` with gap decay/reset, and `Two-Window Median Shift`.
8. **Isolation Forest Anomaly Detection (`Phase 6.4`):** Pooled `SimpleImputer(median, add_indicator=True) -> RobustScaler -> IsolationForest` pipelines separated strictly between district (`9` predictors) and state (`10` predictors) grains.
9. **Empirical Calibration & Severity Scoring (`Phase 6.5`):** `Sep 1–Nov 9` empirical CDF normalization, non-redundant 3-pillar fusion (`point`, `shift`, `multivariate`), anti-single-detector `CRITICAL` guard, and `5` severity tiers.
10. **Geographic Aggregation (`Phase 6.5`):** Source-conditioned district rollups and state concurrent multi-district alerts (`>= 3` districts and `>= 25%` scorable share, without inferring unverified spatial adjacency).
11. **Held-Out Evaluation & Post-Evaluation Review (`Phase 6.6–6.7`):** Locked December 1–31 out-of-sample scoring without refitting, paired with `POST-HOC` reporting-breadth, `Dec 23` alert, and source-quality robustness audits.

```mermaid
flowchart TB
    RAW["1. Raw CSV Ingestion (12 files, 4.94M rows)"] --> CLN["2. Cleaning & Geo Std (4.35M rows; 89 quarantined)"]
    CLN --> FS["3. Feature Store (district / state / national / calendar Parquets)"]
    FS --> EDA["4. Statistical & Regime Audits (Phase 4 & 5.1 Feasibility)"]

    FS --> FC_DATA["5a. Causal Forecasting Panel (388,448 x 36, h=7 Purged)"]
    FC_DATA --> FC_BASE["5b. 5 Statistical Baselines (12 Combos)"]
    FC_DATA --> FC_ML["5c. Pooled ML Models: RF / XGB / HistGBR (8 Combos)"]
    FC_BASE --> DL["6. Phase 5.5 Decision Layer (YAML Routing + SHA-256 + 16 Abstention Gates)"]
    FC_ML --> DL

    FS --> AN_FE["7a. Phase 6.2 Causal Anomaly Features (Sep-Dec, NaN!=0)"]
    AN_FE --> AN_STAT["7b. 4 Statistical Detectors (Rolling / Weekday / CUSUM / Two-Window)"]
    AN_FE --> AN_IF["8. District & State Isolation Forests (Sep 1-Nov 9 Fit, Locked SHA-256)"]
    AN_STAT --> AN_CAL["9. Phase 6.5 Calibration CDFs, 3-Pillar Fusion & Severity Tiers"]
    AN_IF --> AN_CAL
    AN_CAL --> AN_GEO["10. State & Source-Conditioned Geo Aggregation"]
    AN_GEO --> EVAL["11. Phase 6.6-6.7 Locked December Evaluation & Post-Hoc Robustness Review"]
```

---

## C. Technology Stack

Verified directly against repository source imports and [requirements-colab.txt](requirements-colab.txt):

| Component | Verified Package / Version | Actual Role in Repository |
|---|---|---|
| **Language & Testing** | `Python 3.13.1`, `pytest 9.1.1` | Core pipeline execution and `153`-test automated suite |
| **Dataframes & Numerics** | `pandas 2.3.3`, `numpy 2.6.0` | Vectorized sliding-window feature math, alignment, reconciliation |
| **Columnar Storage** | `pyarrow 21.0.0` (Parquet Snappy) | Chunked streaming, selective column projection, date predicate pushdown |
| **Classical ML & Preprocessing** | `scikit-learn 1.8.0` | `RandomForestRegressor`, `HistGradientBoostingRegressor`, `Ridge`, `TargetEncoder`, `RobustScaler`, `SimpleImputer`, `IsolationForest` |
| **Gradient Boosting** | `xgboost 3.2.0` (`tree_method="hist"`) | Pooled supervised forecasting in Phase 5 (`4` winning validation selections) |
| **Statistical Computation** | `scipy 1.18.1` | Rank tests, Spearman correlation, FDR helpers |
| **Serialization & Config** | `joblib 1.5.3`, `PyYAML 6.0.3`, `json`, `hashlib` | Compressed model persistence, policy/calibration YAML, SHA-256 manifests |
| **Visualization & Profiling** | `matplotlib 3.11.2`, `seaborn 0.13.2`, `psutil 6.1.1` | Phase 4 EDA figures and pipeline RSS / `tracemalloc` monitoring |

*Note:* Statistical estimators (Rolling/Weekday MAD, two-sided CUSUM, and Two-Window Shift) are implemented natively in vectorized NumPy and Pandas using no third-party time-series or change-point wrappers.

---

## D. Data Engineering

Chunked (`100,000`–`200,000` rows) streaming pipelines in [src/data_engineering/](src/data_engineering/__init__.py) and [src/features/](src/features/__init__.py) reconcile every input row cleanly:

- **Input Inventory (`data/raw/`):** `12` immutable CSV files (`209.75 MB`), **`4,938,837` raw rows** (`1,861,108` biometric, `2,071,700` demographic, `1,006,029` enrolment; `2025-03-01` to `2025-12-31`).
- **Deduplication & Quarantine (`Phase 2`):** **`591,454`** exact within-category duplicates removed (`94,896` bio, `473,601` demo, `22,957` enroll); **`89`** malformed records quarantined (`56` cross-state district mismatches, `23` placeholder `100000` geographies, `7` unmapped non-state strings, `2` pincode conflicts, `1` `'?'` district); **`4,347,294`** cleaned rows retained with exact integer balance.
- **Geographic & Collision Policy (`Phase 3`):** Consolidated legacy aliases (`configs/geography/`) into **`36` canonical States/UTs** and **`807` state–district keys**. Confirmed post-standardisation key collisions (`Orissa`/`Odisha`, etc.) were genuine additive sub-batches and summed cleanly before building the 5 feature-store Parquets (`110,189,952` total events; `21/21` reconciliation checks passed; peak traced memory `926.85 MB`). See [Project Architecture](docs/PROJECT_ARCHITECTURE.md).

---

## E. Forecasting System & F. Decision Layer

- **Scope (`Phase 5.1–5.2`):** Dense `Sep–Dec 2025` window (`101/122` active dates) for targets `total_bio` and `total_demo` at horizons `h=1` and `h=7`, covering **`759` sufficiently observed Tier-1 districts**, **`36` states**, and **`1` national reference** (excluding `total_enroll` due to `20/31` missing December days and `48` sparse districts). All `9,552` `h=7` Nov 24–29 rows targeting December were purged from validation.
- **Models & Frozen Results (`Phase 5.3.2–5.4.2`):** Evaluated `5` statistical baselines (`12` combos) and `12` ML configurations (`240` cutoff fits over a causal `26`-predictor matrix). On untouched held-out December (`69,801` aligned rows), frozen validation-selected ML models **beat frozen baselines on `4 / 8` combinations** (notably `-5.56 pp` WAPE on `district | total_demo | h=1` via `random_forest__d10` and `-2.86 pp` on `state | total_demo | h=1` via `xgb_hist__l2_d4`) while trailing adaptive `dow_median`/`expanding_mean` baselines (`+1.71` to `+4.59 pp`) on `total_bio` and `district | total_demo | h=7` due to December level shifts and universal positive ML bias (`+7.69` to `+1,139.71`).
- **Fail-Closed Decision Layer (`Phase 5.5`):** Governed by [configs/phase5_5_decision_policy.yaml](configs/phase5_5_decision_policy.yaml) (`proposed_design_only`, `is_production_active = false`), enforcing hybrid routing (`2 ML_CANDIDATE`, `2 CONDITIONAL_CANDIDATE` defaulting to conservative baseline, `4 BASELINE_PREFERRED`, national `BASELINE_ONLY`), live SHA-256 verification, `16` explicit abstention reason codes, and a `24`-field canonical output contract with `uncertainty_status = UNAVAILABLE_NOT_CALIBRATED`. See [Forecasting System](docs/FORECASTING_SYSTEM.md).

---

## G. Anomaly Detection System

Built cleanly in [src/anomaly_detection/](src/anomaly_detection/__init__.py) decoupled from `src/forecasting/`, operating purely unsupervised without ground-truth incident labels:

- **Six Causal Detectors:** `Rolling Median + MAD`, `Weekday-Stratified MAD`, two-sided `log1p CUSUM` (`gap_attenuation=0.5`, `reset_gap_days=4`), `Two-Window Median Shift` (`[t-7, t-1]` vs. `[t-28, t-1]`), `District Isolation Forest` (`dual_update_core`, `9` scale-invariant predictors, `c=0.02`), and separate `State Isolation Forest` (`state_dual_update`, `10` predictors, `c=0.02`).
- **Strict Safeguards & Calibration (`Phase 6.5`):** Unobserved days remain `NOT_SCORABLE` (`NaN`, zero missing-to-zero coercion), genuine observed `0.0` days stay `SCORABLE`, and all empirical CDF percentiles + robustness floors are locked strictly on `2025-09-01..2025-11-09` prior to fusion (`0.40 point + 0.30 shift + 0.30 multivariate`). Five deterministic severity tiers (`NOT_SCORABLE`, `NORMAL`, `WATCH`, `HIGH`, `CRITICAL`) enforce an anti-single-detector `CRITICAL` guarantee (`pillars >= 2` and `>= 14d` history) and non-fraud tagging. See [Anomaly Detection System](docs/ANOMALY_DETECTION_SYSTEM.md).

---

## H. Evaluation Results Summary

| Subsystem & Split | Scope | Key Empirical Result (Verified) |
|---|---|---|
| **Forecasting — Held-Out Dec 2025 (`ML Wins`, `4/8`)** | `district total_demo h=1` (`random_forest__d10`) | `37.72%` WAPE vs `43.28%` baseline (**`-5.56 pp`**), MAE `127.65`, Bias `+7.69` |
| **Forecasting — Held-Out Dec 2025 (`Baseline Wins`, `4/8`)** | `state total_bio h=7` (`dow_median` vs `hist_gbr`) | `49.81%` WAPE vs `54.41%` ML (**`-4.59 pp`** baseline edge), ML Bias `+1,139.71` |
| **Anomaly — Synthetic Sensitivity (`Sep–Nov` Benchmark)** | `district dual_update_core` IF (`ROC` / `PR-AUC`) | `0.9761` ROC-AUC / `0.6051` PR-AUC; 3-pillar fusion `0.8353` ROC-AUC on mixed suite *(synthetic sensitivity only)* |
| **Anomaly — Pre-Dec Validation (`Nov 10–29`)** | `district bio / demo / enroll`, `state` IF | `H+C`: `0.23%` bio, `0.20%` demo, `0.00%` enroll; state IF `0/396` (`0.00%`, max `0.5721 < 0.5916`); `0.00%` Sunday `H+C` |
| **Anomaly — Locked Held-Out Dec (`Dec 1–31`, No Refit)** | `district` & `state` across 6 detectors | District `H+C`: `0.33%` bio, `0.18%` demo, `0.00%` enroll (`13,830` missing rows -> `0` alerts); State `total_bio` `2.00%` (`18/900`), State IF `9.12%` (`82/899`) |
| **Verification Suite (`tests/`)** | Full repository (`153` tests) | **`152 passed, 1 failed, 0 skipped`** (`497.99s`); **`47 / 47`** Phase 6 tests passed (`106.96s`) |

*(See [Evaluation & Results](docs/EVALUATION_AND_RESULTS.md) for complete tables across every baseline, ML model, detector, and temporal split.)*

---

## I. Key Engineering Discoveries

1. **Cross-OS Estimator Variance (`XGBoost hist`):** Controlled reproducibility audits proved preprocessing inputs are bitwise identical (`100%` SHA-256 parity) between Windows 11 and Google Colab Linux and `HistGBR` matched bit-for-bit on the tested fold, whereas `XGBoost (tree_method="hist")` diverged across OS binaries/OpenMP even at `n_jobs=1` (`MAE 2,364.89` vs `2,226.13`), pinning canonical lineage to platform-stamped manifests ([closure report](reports/phase5_windows_colab_reproducibility_final_closure.md)).
2. **State Isolation Forest Calibration Realism:** Zero validation alerts in calm `Nov 10–29` (`val_max = 0.5721`) resulted from genuine dispersion contraction rather than a broken cutoff; keeping the frozen `0.5916` cutoff caught `82 / 899 (9.12%)` genuine state shifts in December (`Dec 18`, `Dec 23`).
3. **Post-Hoc December 21–24 Biometric Contraction:** `POST-HOC` Phase 6.7 forensics proved `total_demo` (`742–756` districts) and `total_enroll` (`726–737` districts) reported normally across `Dec 21–24`, while biometric reporting went completely absent on `Dec 21`/`24` (`0 / 759`) and trickled `1–7` transactions across `32`/`188` districts on `Dec 22–23` before restoring (`505,035`) on `Dec 25`.
4. **Shared Dual-Update IF Attribution Spillover:** All `56` Dec 23 district `H+C` alerts (`40` bio, `16` demo) occurred during that biometric trickle; the `16` demographic alerts showed normal marginal demographic counts (`rolling_mad` median `+0.64`) but escalated via shared `dual_update_core` IF + background `CUSUM` negative drift.
5. **Two-Window Standalone Noise:** `two_window_median_shift` produced `83.12%` solo uncorroborated triggers in December `bio+demo` (`87.75%` solo on `total_bio`), contained safely at `WATCH` by the anti-single-detector rule.
6. **Low-Volume Volatility:** Jurisdictions with small counts (`Lakshadweep`, `North Sikkim`, island/NE territories) inflate percentage WAPE (`>1,000%`) and demographic anomaly rates (`2.2x` higher `total_demo` `H+C` rate when `median28 < 100`), requiring explicit `low_volume_flag` and `MAE` companion metrics.

---

## J. Limitations and Future Work

- **No Ground-Truth Incident Labels:** Zero verified operational anomaly or fraud labels exist; synthetic scores measure sensitivity only, never real-world precision/recall/F1 or fraud accuracy.
- **No Population Denominators or External Sync Telemetry:** Raw operational counts cannot distinguish citizen demand from upstream API/ingestion drops (such as `Dec 21–24` or missing `Dec` enrolment).
- **Non-Production Status & Frozen Test Failure Disclosed:** Both forecasting decision routing and anomaly monitoring remain strictly **`production_active = false`**. In full-repository pytest execution (`tests/`), one frozen Phase 5.5.2D assertion (`test_phase5_5_2d_output_contract_and_engine.py::test_engine_executes_verified_frozen_ml_and_is_deterministic`) fails by a `3e-14` ULP floating-point variance (`96.22461734325226 != 96.22461734325229`) across multi-threaded `RandomForestRegressor` summation and is preserved untouched under strict Phase 1–5.5 freeze rules. See [Known Limitations](docs/KNOWN_LIMITATIONS.md).

---

## K. Reproducibility & Verification

Run from inside `uidai-intelligence-platform/` (`Windows 11 / Python 3.13.1`, dependencies pinned in [requirements-colab.txt](requirements-colab.txt)):

```bash
# Run Phase 6 anomaly detection regression suite (47/47 passing)
python -m pytest tests/test_phase6_*.py -v

# Run full repository test suite (153 tests total; inspect frozen Phase 5.5.2D 3e-14 ULP note)
python -m pytest tests/ -v
```

For full step-by-step pipeline commands, required datasets, frozen SHA-256 artifact manifests, and Google Colab CPU readiness notebooks, see [Reproducibility Guide](docs/REPRODUCIBILITY.md).
