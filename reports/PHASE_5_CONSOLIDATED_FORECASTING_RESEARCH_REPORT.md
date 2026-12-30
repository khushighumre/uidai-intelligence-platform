# UIDAI Intelligence Platform — Phase 5 Consolidated Forecasting Research Report

- **Document Status:** Final Phase 5.4.3 Research Consolidation (Documentation-Only; Zero Existing Files Modified)
- **Generated Date:** `2026-12-30`
- **Repository:** `uidai-intelligence-platform/` (`UIDAI/` maintained strictly as read-only reference)
- **Random Seed / Determinism:** `42` across stochastic estimation and evaluation scripts
- **Test & Integrity Baseline:** `49 / 49` Phase 5 automated tests passing; `186 / 186` protected artifact SHA-256 checksums verified (`MISMATCHES=0`)

---

## 1. Executive Summary

Across Phases 1 through 5.4.2, the UIDAI Intelligence Platform constructed an auditable, end-to-end administrative forecasting pipeline from `12` raw Aadhaar operational CSV files (`4,938,837` raw rows spanning `2025-03-01` to `2025-12-31`) through deduplication, canonical geographic standardisation, unified feature-store engineering (`110,189,952` total reconciled operational events), statistical regime/dependence auditing, forecasting feasibility gating, leakage-safe feature construction, controlled validation benchmarking, and untouched held-out December 2025 evaluation.

Three empirical results define the Phase 5 research outcome:

1. **Structural Data Regimes Dictated Scope:** Only `115` of `306` calendar days (`2025-03-01` to `2025-12-31`) have operational reporting (`14/153` snapshot days in March–July 2025, `0/31` days in August 2025, and `101/122` dense near-daily dates in September–December 2025). Short-horizon forecasting is scientifically defensible only on the September–December 2025 dense regime for `total_bio` and `total_demo` across `h=1` and `h=7` at the pooled `district` (`759 / 807` Tier-1 sufficiently observed districts) and `state` (`36` states/UTs) grains, alongside `national` statistical baseline references (`1` series).
2. **Validation Superiority Does Not Guarantee Out-of-Sample ML Superiority:** Across the `8` approved `(grain × target × horizon)` combinations on held-out December 2025 (`69,801` total observed target rows aligned 1-to-1 with frozen Phase 5.3.2 baselines; `100.0%` coverage), frozen validation-selected ML models **outperformed the frozen baseline on December WAPE in `4` of `8` combinations** and **underperformed the baseline in `4` of `8` combinations**.
   - **Where ML Won Strongly (`total_demo` `h=1` and state `h=7`, plus marginal `district` `total_bio` `h=1`):** `random_forest__d10` lowered `district | total_demo | h=1` December WAPE by **`-5.56 pp`** (`37.72%` vs. `43.28%`; MAE `127.65` vs. `146.46`); `xgb_hist__l2_d4` lowered `state | total_demo | h=1` WAPE by **`-2.86 pp`** (`34.41%` vs. `37.27%`); `random_forest__d14` lowered `state | total_demo | h=7` WAPE by **`-1.72 pp`** (`37.35%` vs. `39.07%`); and `xgb_hist__l2_d4` edged `district | total_bio | h=1` by **`-0.24 pp`** (`43.32%` vs. `43.56%`).
   - **Where Statistical Baselines Won (`h=7` `district` models and state `total_bio`):** Frozen `dow_median` and `expanding_mean` outperformed ML in `state | total_bio | h=1` (`+2.38 pp` ML deterioration), `district | total_bio | h=7` (`+1.71 pp`), `state | total_bio | h=7` (`+4.59 pp`), and `district | total_demo | h=7` (`+3.35 pp`).
3. **Distribution Shift and Positive ML Bias Explain Performance Divergence:** Every one of the `8` frozen ML models exhibited positive mean prediction bias in December (`+7.69` to `+56.21` at district grain; `+537.59` to `+1,139.71` at state grain). Because Batch 3 strictly froze pre-December artifacts trained through `2025-11-23` (`h=1`) or `2025-11-16` (`h=7`), models could not re-center downward when December biometric volumes fell below November validation levels (`+7.67` to `+16.86 pp` ML validation-to-test drift on `total_bio`). Consequently, **hybrid deployment (model selection per regime)** rather than blanket ML adoption is the evidence-backed recommendation.

---

## 2. Research Problem and Objectives

Aadhaar operational workloads vary across districts, states, day-of-week schedules, and reporting batches. Before building operational capacity tools or downstream planning heuristics, a rigorous empirical foundation is required to determine **what can be forecast reliably, at what horizon and geographic resolution, under what leakage safeguards, and whether supervised ML justifies its complexity over simple statistical baselines**.

Phase 5 established six concrete objectives:

1. **Audit temporal and geographic feasibility (`Phase 5.1`):** Quantify missingness, zero inflation, skew, and reporting-regime breaks across `national`, `state`, and `district` grains before writing predictive code.
2. **Build leakage-safe forecasting infrastructure (`Phases 5.2, 5.2.1, 5.2.2`):** Enforce strictly causal origin-`t` features, preserve missing-versus-zero semantics, eliminate `h=7` boundary overlap into December, and isolate split evaluation masks.
3. **Establish reproducible execution & benchmark baselines (`Phases 5.3.1, 5.3.1.1, 5.3.2`):** Construct portable Colab/local artifacts and evaluate five stateless statistical baselines identically across `12` `(target × horizon × grain)` combinations.
4. **Design and harden supervised ML pipelines (`Phases 5.4.1, 5.4.2 Batch 1 / 1.1`):** Audit every candidate predictor against `h=1`/`h=7` leakage, enforce composite identity and numeric finiteness invariants, and specify a bounded CPU/RAM-safe model family suite.
5. **Execute validation-only model selection & pre-test audit (`Phase 5.4.2 Batch 2`):** Train pooled `district` and `state` models strictly on `target_date <= cutoff < 2025-12-01`, freeze winning configurations, verify December non-influence, and explain pathological failure modes (`ridge_log1p`).
6. **Evaluate frozen models once on untouched December 2025 (`Phase 5.4.2 Batch 3`):** Compare the `8` frozen ML selections 1-to-1 against frozen baselines on held-out December data and diagnose error concentration across Indian states and districts.

---

## 3. Dataset Description and Data Provenance

### 3.1 Verified Raw Inventory (Phase 1)

Independent byte-level and chunked (`100,000`-row) inspection in `reports/phase1_validation_report.md` and `reports/phase1_dataset_inventory.csv` verified **`12` immutable source CSV files** totaling **`209.75 MB` (`219,934,416` bytes)** and **`4,938,837` raw rows** copied verbatim from read-only `UIDAI/Dataset/` into `data/raw/`. Every file was verified by byte count and SHA-256 checksum. Raw dates across all `12` files use `%d-%m-%Y` formatting and contain **zero missing cells (`0`)**, **zero unparseable dates (`0`)**, and **zero negative operational counts (`0`)**.

| Category | CSV Files | Raw Rows | Size (MB) | Schema Columns | Raw Date Span | Exact Category Dups |
|---|---:|---:|---:|---|---|---:|
| **Biometric** | 4 | 1,861,108 | 78.62 | `date, state, district, pincode, bio_age_5_17, bio_age_17_` | `2025-03-01` to `2025-12-29` | 94,896 (`5.10%`) |
| **Demographic** | 5 | 2,071,700 | 87.37 | `date, state, district, pincode, demo_age_5_17, demo_age_17_` | `2025-03-01` to `2025-12-29` | 473,601 (`22.86%`) |
| **Enrolment** | 3 | 1,006,029 | 43.76 | `date, state, district, pincode, age_0_5, age_5_17, age_18_greater` | `2025-03-02` to `2025-12-31` | 22,957 (`2.28%`) |
| **Total** | **12** | **4,938,837** | **209.75** | Separate category schemas | **`2025-03-01` to `2025-12-31`** | **591,454 (`11.98%`)** |

### 3.2 Provenance Discrepancies Audited

Phase 1 documented that upstream repository documentation (`UIDAI/README.md`, `UIDAI/analysis/codes/config.py`) referenced derived figures (`~6.11M` augmented records and intermediate `cleaned/`/`corrected_dataset/` folders) absent from `UIDAI/Dataset/`. Only the `12` verified raw API CSV exports (`4,938,837` rows vs. the approximate `4.94M` audit note, a `-1,163` row rounding difference) serve as source truth.

---

## 4. Data Cleaning and Geographic Standardisation

Phase 2 (`reports/phase2_cleaning_report.md`, `reports/phase2_winner_cleaning_review.md`) replaced ad-hoc legacy cleaning logic with deterministic deduplication, canonical Indian state/UT (`36`) and district standardisation, pincode validation, and explicit quarantine accounting—balancing every raw input row to the exact integer:

| Category | Original Raw Rows | Exact Dups Removed (Within / Cross File) | Quarantined Rows | Cleaned Rows Retained | Accounted Balance |
|---|---:|---:|---:|---:|---|
| **Biometric** | 1,861,108 | 94,896 (`93,431` / `1,465`) | 34 | 1,766,178 | Exact (`True`) |
| **Demographic** | 2,071,700 | 473,601 (`109,036` / `364,565`) | 30 | 1,598,069 | Exact (`True`) |
| **Enrolment** | 1,006,029 | 22,957 (`21,840` / `1,117`) | 25 | 983,047 | Exact (`True`) |
| **Total** | **4,938,837** | **591,454** (`224,307` / `367,147`) | **89** | **4,347,294** | **Exact (`True`)** |

Key Phase 2 transformations (`data/processed/*_clean.parquet`):

- **Exact Deduplication Without Key Destruction:** Only exact full-row duplicates within a category were removed (`591,454`). Post-standardisation key collisions sharing `(date, state, district, pincode)` across distinct legacy labels (`149,879` biometric, `120,037` demographic, `46,846` enrolment) were **preserved intentionally** for additive batch reconciliation in Phase 3 rather than arbitrarily dropped.
- **Quarantine Transparency (`89` rows):** Isolated strictly documented errors—`cross_state_district_mismatch` (`31` bio, `21` demo, `4` enroll), placeholder `100000` geography/pincode (`2` demo, `21` enroll), unmapped non-state labels (`7` demo such as `BALANAGAR`, `Jaipur`, `Nagpur` appearing in state field), `district='?'` (`1` bio), and non-adjacent pincode-state conflict on `431010` (`2` bio `Bihar` rows vs. `31` `Maharashtra` rows).
- **Canonical Geographic Collapse:** Standardised states from `57`/`65`/`55` raw labels down to canonical **`36` States/UTs** across all three categories, and collapsed raw district spellings (`973`/`982`/`984`) down to **`784` / `789` / `778`** canonical category districts (`807` canonical state–district pairs in the unified store). Multi-state border/split pincodes (`698` / `694` / `638`) were retained and metadata-flagged rather than corrupted.

---

## 5. Feature Store Architecture

Phase 3 (`reports/phase3_aggregation_report.md`, `reports/phase3_temporal_feature_report.md`, `reports/phase3_data_quality_report.md`) aggregated each cleaned dataset independently from pincode-day to district-day, state-day, and national-day grains—never joining raw rows positionally—after empirically confirming that post-standardisation key collisions represented additive sub-batches on different legacy spellings (`Orissa`/`Odisha`, `Ananthapur`/`Ananthapuramu`).

### 5.1 Unified Feature Store Tables & Volume Reconciliation

All **`21`** source-to-aggregate reconciliation checks passed with **zero discrepancies** (`runtime = 156.86s`, `peak traced memory = 926.85 MB`):

| Parquet Table (`data/processed/feature_store/`) | Rows | Columns | Size (Bytes) | Role |
|---|---:|---:|---:|---|
| `district_daily_features.parquet` | 81,446 | 69 | 7,542,009 | Observed `(date, state, district)` feature panel |
| `state_daily_features.parquet` | 3,831 | 64 | 754,243 | Observed `(date, state)` panel |
| `national_daily_features.parquet` | 115 | 64 | 68,761 | Observed `(date)` national panel (`115` union dates) |
| `district_summary_features.parquet` | 807 | 36 | 131,693 | Canonical `807`-district metadata & full-study summary (excluded from causal ML predictors) |
| `district_calendar_features.parquet` | 246,942 | 70 | 7,951,895 | Dense `807 districts × 306 calendar days` scaffold (`165,496` gap rows kept strictly as `NA`) |

Unified event totals reconciled identically across pincode, district, state, and national levels: **`68,261,022`** biometric updates (`33,456,638` age 5–17; `34,804,384` age 17+), **`36,597,530`** demographic updates (`3,597,736` age 5–17; `32,999,794` age 17+), and **`5,331,400`** new enrolments (`3,474,373` age 0–5; `1,690,837` age 5–17; `166,190` age 18+), totaling **`110,189,952` operational events**.

### 5.2 Calendar Gap & Missing-versus-Zero Semantics

Unobserved `(date, state, district)` cells retain `*_observed = False` and `pd.NA` in source counts, whereas genuine observed zero records (`11` biometric rows, `1,653` demographic rows at cleaned batch level) retain `*_observed = True` and `0`. Phase 3 lags (`lag_1`, `lag_7`, `rolling_mean_7`, etc.) were shifted strictly relative to calendar row date `t`, which later motivated Phase 5.1/5.2's strict exclusion of Phase 3 lags from multi-step `h=7` ML inputs.

---

## 6. Exploratory Data Analysis and Statistical Findings

Phase 4 (`reports/phase4/phase4_research_findings.md`, `phase4_statistical_analysis.md`, `phase4_outlier_analysis.md`, and Phases 4.1–4.4 inferential audits) established core empirical regularities and methodological guardrails directly shaping forecasting design:

- **Extreme Concentration & Skew:** Across `36` states/UTs and `807` districts, the top `5` states account for **`48.95%`** of all operational events (`state Gini = 0.6170`, `district Gini = 0.4959`), with Kruskal–Wallis confirming significant cross-state differences in median district daily volume (`H = 378.17`, `epsilon^2 = 0.4772`, family FDR `p = 7.09e-64`). District-level daily distributions exhibit severe right skew (`total_bio` skew `3.12`, `total_demo` skew `4.39` in Sep–Dec), warning against unguarded `L2`-only or naive log-linear extrapolation and justifying `WAPE`/`MAE` alongside `RMSE` and `macro_geo_mae`.
- **Demographics vs. Enrolments vs. Biometrics:** New enrolments are predominantly ages `0–5` (`65.17%`) and `5–17` (`31.71%`), with `>=18` comprising only `3.12%` (`73.96%` observed district-days equal zero for `age_18_greater`). Demographic updates are `90.17%` ages `>17`, whereas biometric updates divide nearly evenly (`49.01%` age `5–17`; `50.99%` age `>17`).
- **Between-District Scale vs. Within-District Co-Movement:** Cross-sectionally (`n = 769` comparable districts), mean daily biometric and demographic volumes correlate strongly (`Spearman rho = 0.8974`, FDR `p = 9.51e-274`). Controlling for district identity and daily national shocks reduces within-district `total_bio` vs. `total_demo` co-movement to `date_demeaned_log_pearson_median = 0.3072` (`IQR [0.181, 0.437]`, `n = 775`; exploratory state-clustered Wilcoxon FDR `p = 4.99e-11` due to `0.966` median cross-state shock correlation).
- **Time-Aware Weekday Effect (`L=7` Moving-Block Bootstrap, `B=2,000`, `122`-day scaffold):** Accounting for serial dependence (`acf1 = 0.596`, `n_eff = 25.6` on `total_operations`) and multiplicity control (`m = 4`), **only `total_demo` exhibited a statistically significant weekday–weekend median difference** (`+111,182.0`, `Weekday med = 317,332.0` vs. `Weekend med = 206,150.0`, equal-tailed mean-centered 95% CI `[71,058.7, 175,637.2]`, family FDR `p_eq = 3.998e-03`), dropping under the 91-day December-exclusion sensitivity check (`+91,749.0`, BH sensitivity `p = 0.1719`), while `total_bio` (`+21,243.0`, FDR `p = 0.7106`), `total_enroll` (`+5,986.0`, FDR `p = 0.6024`), and `total_operations` (`+147,362.5`, FDR `p = 0.2079`) were non-significant. This directly foreshadowed why weekday calendar covariates aid `total_demo` models more than `total_bio`.
- **Outliers (`540` method-metric district records across `796` comparable districts; `401` daily demographic spikes `>=10,000`):** Statistical outliers (e.g., `Pune`, `Thane`, `Nashik` exceeding MAD upper thresholds) reflect extreme administrative scale rather than confirmed errors or fraud.

---

## 7. Forecasting Feasibility Assessment

Phase 5.1 (`reports/phase5/phase5_1_forecasting_feasibility_report.md`, `phase5_1_target_design.md`, `phase5_1_validation_strategy.md`; `runtime = 19.52s`) evaluated temporal coverage, target suitability, horizon sample sizes, and leakage risks before any modelling code existed:

### 7.1 Temporal Regime Separation (`2025-03-01` to `2025-12-31`)

| Regime | National Union Days (`obs/cal`, %) | Longest Missing Run | Biometric / Demographic / Enrolment Days | Forecasting Decision |
|---|---:|---:|---:|---|
| **Full Mar–Dec 2025** | `115 / 306` (`37.6%`) | 61 days | `89` / `95` / `92` | Rejected as homogeneous daily series |
| **Sparse Mar–Jul 2025** | `14 / 153` (`9.2%`) | 30 days | `5` / `5` / `13` | Monthly batch snapshots only; excluded |
| **August 2025 Outage** | `0 / 31` (`0.0%`) | 31 days | `0` / `0` / `0` | Complete 31-day reporting blackout |
| **Dense Sep–Dec 2025** | `101 / 122` (`82.8%`) | 12 days | `84` / `90` / `79` | **Selected study window (`122` days)** |

### 7.2 Geographic Tiering, Target Selection & Horizon Gate (Sep–Dec 2025)

- **Targets Approved (`Tier 1 Primary`):** **`total_bio`** (`0.00%` district zeros; mean `412.3`, median `256.0`, skew `3.12`; `55,994` `h=1` and `44,681` `h=7` district pairs) and **`total_demo`** (`0.01%` [`6/69,429`] district zeros; mean `345.8`, median `190.0`, skew `4.39`; `63,783` `h=1` and `53,133` `h=7` district pairs). `total_enroll` was deferred (`20/31` December days missing; `0` districts `>=80` Sep–Dec days); `total_operations` (confounded by absent sources) and `age_18_greater` (`73.96%` zeros) were rejected.
- **Horizons Approved:** **`h=1`** (primary; `76` bio / `84` demo national pairs) and **`h=7`** (secondary conditional; `63` bio / `70` demo national pairs). `h=14` (`46–56` national pairs) and `h=30` (`34–42` national pairs, zero annual cycle) were rejected.
- **District Eligibility Cohorts (`807` total):**
  - **`sufficiently_observed` (`union >= 80`, `bio >= 60`, `demo >= 60`):** **`759` districts (`94.1%`)** — approved primary district cohort.
  - **Excluded (`48` districts):** `19` `limited_observations`, `18` `highly_intermittent`, `11` `insufficient_observations`.
- **State (`36 / 36` eligible):** `93–101` union days (`77–84` bio, `85–90` demo), suited for pooled state modeling.
- **National (`1` series):** `84` bio / `90` demo days; viable only for lightweight statistical baselines (too small for ML training).

---

## 8. Forecasting Dataset Construction

Phase 5.2 (`src/forecasting/dataset_builder.py`, `src/forecasting/feature_engineering.py`, `reports/phase5/phase5_2_forecasting_framework.md`; `runtime = 19.34s`) materialized the canonical Sep–Dec panel from selective Parquet reads (`4` feature-store Parquets, `7.96 MB` cached Parquet) with dimensions **`(388,448 rows × 36 columns)`** (`122` calendar days × `2` targets × `2` horizons × `796` eligible units):

- **Strict Origin-to-Target Mapping:** Every row maps `target_date = forecast_origin_date + h calendar days` (`target_observed == True` on **`257,847`** rows; `False` preserved as `NaN` on **`130,601`** unobserved/out-of-range rows; **`10`** genuine observed zero targets preserved).
- **Per-Origin History Gating (`>= 14 / 30d`):** An origin `t` is marked `eligible_origin == True` only when the unit has `>= 14` observed target values in the trailing 30 calendar days `[t - 29, t]` prior to forecast time.
- **Causal Origin Features Constructed:** `hist_at_t`, `hist_at_t_minus_1`, `hist_at_t_minus_7`, `hist_at_t_minus_14`, `trailing_7d_mean`/`median`/`std`/`obs_count`, `trailing_14d_mean`/`median`/`obs_count`, `trailing_30d_obs_count`, `last_obs_value`, `days_since_last_obs`, plus deterministic origin/target day-of-week and weekend flags.

```mermaid
flowchart LR
    A["Phase 1: 12 Raw CSVs (4,938,837 rows)"] --> B["Phase 2: Cleaning & Geo Std (4,347,294 rows; 89 quarantined)"]
    B --> C["Phase 3: Additive Aggregation & Feature Store (81,446 district-days; 306-day scaffold)"]
    C --> D["Phase 5.1: Sep-Dec Feasibility Gate (759 Districts, 36 States, total_bio & total_demo, h=1 & h=7)"]
    D --> E["Phase 5.2 / 5.2.2: Causal Forecasting Panel (388,448 x 36) & Split Isolation"]
    E --> F["Phase 5.3.2: 5 Statistical Baselines Across 12 Combos"]
    E --> G["Phase 5.4.2 Batch 1/1.1: Hardened 26-Predictor ML Matrix"]
    G --> H["Phase 5.4.2 Batch 2: Pooled Expanding-Cutoff ML Training & Frozen Selection (8 Combos)"]
    F --> I["Phase 5.4.2 Batch 3: Held-Out Dec 2025 Alignment & Comparison (69,801 Rows)"]
    H --> I
```

---

## 9. Temporal Validation Strategy

Phases 5.1, 5.2, 5.2.1 (`phase5_2_1_horizon_boundary_audit.md`), and 5.2.2 (`phase5_2_2_split_isolation_audit.md`) hardened the expanding-window chronological boundary in `src/forecasting/split_generator.py`:

### 9.1 Boundary Purging & Split Isolation (`h=1` vs. `h=7`)

```mermaid
flowchart LR
    M["Mar-Jul 2025 (14 Snapshot Days) + Aug 2025 (0 Days) -- EXCLUDED"] --> T0["Sep 1 - Nov 9: Initial Train Window (target_date <= cutoff)"]
    T0 --> V1["Nov 10 - Nov 29 Validation Origins (h=1: targets Nov 11-29; 0 purged)"]
    T0 --> V7["Nov 10 - Nov 23 Validation Origins (h=7: targets Nov 17-29)"]
    V7 -. "Purged Dec Overlap" .-> P["Nov 24 - Nov 29 h=7 Origins Targeting Dec 1-6 (9,552 rows purged from Val)"]
    G["Nov 30 Boundary Gap (Unobserved in bio/demo)"] --> TE["Dec 1 - Dec 28 Origins / Dec 2 - Dec 29 Observed Test Targets (Dec 30-31 unobserved)"]
```

- **Why `Nov 24–29` Required Purging at `h=7`:** For `h=7`, origins `2025-11-24..2025-11-29` realize `target_date` in `2025-12-01..2025-12-06`—overlapping the held-out December test window. Phase 5.2.1 tagged **`9,552` eligible rows** (`9,496` observed December targets: `4,548` bio district, `216` bio state, `6` bio national, `4,505` demo district, `215` demo state, `6` demo national) as `effective_split == 'validation_purged_dec_overlap'`, removing them from validation without touching `h=1` (`0` purged rows).
- **Split-Isolation Invariant (Phase 5.2.2):** `get_validation_eval_mask` requires `effective_split == 'validation'`, `origin_split == 'validation'`, `~validation_purged_dec_overlap`, `target_date < 2025-12-01`, `target_in_study_range`, `target_observed`, and `eligible_origin` (`28,474` total rows: `18,989` at `h=1`, `9,485` at `h=7`). `get_test_eval_mask` enforces `effective_split == 'test'`, `target_date >= 2025-12-01`, and the matching completeness invariants (`69,893` total rows: `39,697` at `h=1`, `30,196` at `h=7`). Validation/test overlap is **`0`**, and `get_expanding_training_mask(df, eval_origin_date)` strictly enforces `target_date <= eval_origin_date`.

---

## 10. Statistical Baseline Models

Phase 5.2 (`src/forecasting/baselines.py`) and Phase 5.3.2 (`src/forecasting/baseline_experiment.py`) evaluated five stateless causal estimators, each computing predictions strictly from history observed on or before `forecast_origin_date`:

1. **`LastObservationBaseline` (`last_observation`):** Most recent non-missing observed target value at `<= t`.
2. **`ExpandingMeanBaseline` (`expanding_mean`):** Mean of all observed target values in `[Sep 1, t]`.
3. **`ExpandingMedianBaseline` (`expanding_median`):** Median of all observed target values in `[Sep 1, t]`.
4. **`DayOfWeekMedianBaseline` (`dow_median`):** Median of historical observations matching `dayofweek(target_date)` in `[Sep 1, t]` (falling back smoothly to expanding median if insufficient matching weekday counts).
5. **`SeasonalNaiveLag7Baseline` (`seasonal_naive_lag7`):** Exact observed target on `target_date - 7 days` whenever present; **explicitly emits `NaN` (`prediction_available = False`) rather than fabricating an arbitrary nearby date when the lag-7 anchor is missing**, isolating accuracy from coverage gating.

---

## 11. Baseline Experiment Results

Phase 5.3.2 (`reports/phase5/phase5_3_2_baseline_validation_report.md`, `phase5_3_2_baseline_test_report.md`, `phase5_3_2_baseline_comparison.md`; `runtime = 1,852.39s`, `peak traced RAM = 467.86 MB`) selected frozen winners strictly via minimum validation common-cohort WAPE subject to **`individual prediction_coverage_pct >= 90%`** (`baseline_validation_selection_manifest.json`, SHA-256 `863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809`).

*(Colab preparation in Phases 5.3.1 / 5.3.1.1 staged the `7` lightweight Parquet/CSV inputs (`8.57 MB`) with verified local SHA-256 parity and notebook schema tests; live Google Colab VM + Drive execution remains `PENDING` in the offline Windows sandbox.)*

### 11.1 Complete `12`-Combination Baseline Benchmark Ledger

| Target | H | Grain | Frozen Winner | Val Common WAPE (`Common N`) | Val Indiv WAPE (`Full N`) | Dec Test WAPE (`Full N`, `100%` Cov) | Val→Dec WAPE Drift | Dec MAE | Dec Macro Geo MAE |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `total_bio` | `1` | `district` | `expanding_mean` | `37.47%` (`7,531`) | `37.48%` (`7,557`) | `43.56%` (`17,538`) | `+6.09 pp` | 193.5 | 190.3 |
| `total_bio` | `1` | `state` | `dow_median` | `33.30%` (`360`) | `33.30%` (`360`) | `43.70%` (`864`) | `+10.40 pp` | 3,940.9 | 3,820.0 |
| `total_bio` | `1` | `national` | `expanding_mean` | `21.80%` (`10`) | `21.80%` (`10`) | `41.25%` (`25`) | `+19.44 pp` | 128,535.7 | 128,535.7 |
| `total_bio` | `7` | `district` | `dow_median` | `38.82%` (`3,010`) | `38.83%` (`3,022`) | `46.13%` (`12,995`) | `+7.31 pp` | 198.3 | 194.0 |
| `total_bio` | `7` | `state` | `dow_median` | `34.01%` (`144`) | `34.01%` (`144`) | `49.81%` (`648`) | `+15.81 pp` | 4,295.2 | 4,119.9 |
| `total_bio` | `7` | `national` | `last_observation` | `22.17%` (`4`) | `22.17%` (`4`) | `54.15%` (`19`) | `+31.98 pp` | 159,229.9 | 159,229.9 |
| `total_demo` | `1` | `district` | `expanding_mean` | `49.71%` (`8,236`) | `47.16%` (`10,544`) | `43.28%` (`20,271`) | `-6.44 pp` (vs common) | 146.5 | 145.0 |
| `total_demo` | `1` | `state` | `expanding_mean` | `44.07%` (`396`) | `41.86%` (`504`) | `37.27%` (`972`) | `-6.80 pp` (vs common) | 2,632.7 | 2,632.7 |
| `total_demo` | `1` | `national` | `dow_median` | `23.84%` (`11`) | `23.02%` (`14`) | `26.27%` (`27`) | `+2.44 pp` | 66,808.1 | 66,808.1 |
| `total_demo` | `7` | `district` | `expanding_mean` | `52.49%` (`3,742`) | `46.82%` (`6,019`) | `45.21%` (`15,757`) | `-7.28 pp` (vs common) | 148.7 | 147.2 |
| `total_demo` | `7` | `state` | `expanding_mean` | `46.18%` (`180`) | `41.28%` (`288`) | `39.07%` (`756`) | `-7.10 pp` (vs common) | 2,681.5 | 2,681.5 |
| `total_demo` | `7` | `national` | `expanding_median` | `27.35%` (`5`) | `28.05%` (`8`) | `31.86%` (`21`) | `+4.51 pp` | 78,715.3 | 78,715.3 |

*Methodological Audit Note on `Common N` vs. `Full N`:* For `total_demo`, `seasonal_naive_lag7` achieved only `62.17%–78.57%` validation coverage due to prior outages (`Nov 1–7`), causing its exclusion under the `>=90%` coverage gate (`experiments/phase5/baselines/baseline_validation_selection.csv`) and reducing the 5-way common-cohort intersection (`Common N = 8,236` vs. full `10,544` for district `h=1`). When Batch 2 and Batch 3 benchmarked ML against the selected baseline (`100%` coverage), they compared identically on the full `individual_available` mask (`baseline_validation_metrics.csv`, e.g., `47.16%` on `10,544` rows), guaranteeing zero population mismatch.

---

## 12. ML Architecture and Feature Leakage Prevention

Phase 5.4.1 (`reports/phase5_4_1_ml_architecture_report.md`, `phase5_4_1_feature_leakage_audit.csv`, `phase5_4_1_model_comparison_design.csv`, `configs/phase5_4_ml.yaml`) and Phase 5.4.2 Batch 1 / 1.1 (`src/forecasting/ml_features.py`, `reports/phase5_4_2_batch1_1_hardening_report.md`) established strict supervised learning safeguards:

### 12.1 Audited `26`-Predictor Schema vs. Prohibited Columns

Out of `102` Phase 3 feature-store columns and `36` forecasting panel columns, `53` ML candidate items were formally audited (`phase5_4_1_feature_leakage_audit.csv`), leaving exactly **`26` strictly causal predictors**:

- **`20` Origin & Causal Derived Numeric Columns:** `hist_at_t`, `hist_at_t_minus_1`, `hist_at_t_minus_7`, `hist_at_t_minus_14`, `trailing_7d_mean`, `trailing_7d_median`, `trailing_7d_std`, `trailing_7d_obs_count`, `trailing_14d_mean`, `trailing_14d_median`, `trailing_14d_obs_count`, `trailing_30d_obs_count`, `last_obs_value`, `days_since_last_obs`, `origin_day_of_week`, `target_day_of_week`, `hist_at_t_is_observed`, `hist_at_t_minus_7_is_observed`, `trailing_7d_vs_14d_ratio`, `target_day_of_month`.
- **`4` Boolean Calendar Indicators:** `origin_is_weekend`, `target_is_weekend`, `target_is_month_start`, `target_is_month_end`.
- **`2` Categorical Geographic Identifiers:** `parent_state` (`geography_id.split(" | ", 1)[0]` for district, `geography_id` for state) and `geography_id`.
- **Explicitly Prohibited Columns Asserted Absent from `X`:** Target labels (`target_value`, `target_observed`), split indicators (`origin_split`, `effective_split`, `target_window`, `validation_purged_dec_overlap`), full-period `Mar–Dec` district summaries (`district_reporting_days`, `district_active_days`), contemporaneous `t+h` metrics (`active_pincodes`, `total_operations`, Phase 3 `*_lag_1`), and **`origin_month` / `target_month`** (excluded because pre-December training sees only `{9, 10, 11}`, turning `month == 12` into an extrapolated out-of-domain threshold).

### 12.2 Defensive Hardening (`Batch 1.1` through `1.1.3`)

`src/forecasting/ml_features.py` enforces three runtime integrity guards before any feature matrix leaves construction:
1. **Composite Identity Uniqueness (`validate_unique_identities`):** Rejects duplicate `(geography_level, geography_id, target_name, forecast_horizon, forecast_origin_date)` keys without silent deduplication, and rejects null, boolean, non-numeric, infinite, fractional (`1.5`), and out-of-`int64`-range horizons across both `numpy.uint64` and pandas nullable `UInt64` dtypes.
2. **Numerical Finiteness (`validate_numerical_finiteness`):** Rejects `+inf` / `-inf` across all numeric predictors and observed targets while **preserving legitimate `NaN` predictor values** (`9.01%–19.86%` reporting-gap missingness across lags).
3. **Target Semantics Integrity (`validate_target_integrity`):** Enforces boolean `target_observed`, finite non-negative `target_value` (preserving `0.0`) when `target_observed == True`, and strictly `NaN` when `target_observed == False`.

---

## 13. ML Training and Preprocessing Infrastructure

Phases 5.4.1 and 5.4.2 Batch 2 implemented four approved model families in `src/forecasting/ml_models.py`, `src/forecasting/ml_preprocessing.py`, `src/forecasting/ml_training.py`, and `src/forecasting/run_ml_experiments.py` across the `8` pooled `(district/state × total_bio/total_demo × h=1/7)` scopes (`national` standalone ML rejected due to `n_train = 8..19` and `n_val = 4..14`; `759` isolated district models rejected due to `6..34` observations each):

```mermaid
flowchart TD
    Panel["Prepared Panel + Causal 26-Predictor Matrix (X, y, meta)"] --> Cutoff["Expanding Cutoff Slice via get_expanding_training_mask(cutoff)"]
    Cutoff --> TrainSlice["Train Fold Only (target_date <= cutoff < 2025-12-01)"]
    Cutoff --> EvalMask["Eval Mask: Batch 2 get_validation_eval_mask / Batch 3 get_test_eval_mask"]
    TrainSlice --> PrepLin["Linear Pipeline: SimpleImputer(median, add_indicator=True) + StandardScaler + OneHot(parent_state) + TargetEncoder(geography_id)"]
    TrainSlice --> PrepTree["Tree Pipeline: OrdinalEncoder(parent_state) + TargetEncoder(geography_id) + Native NaN"]
    PrepLin --> FitModels["Fit Candidate Grid (12 Configs) Strictly on Train Fold (seed=42)"]
    PrepTree --> FitModels
    FitModels --> Freeze["Batch 2: Freeze Top Config per Combo & Persist 20 .joblib Artifacts + SHA-256"]
    Freeze --> Infer["Batch 3: Load Frozen Cutoff Artifact, Verify SHA-256, Predict EvalMask Rows (clip>=0)"]
    EvalMask --> Infer
```

- **Candidate Grid (`12` Configs Executed):** `ridge_raw` (`alpha=10.0`), `ridge_log1p` (`alpha in [1, 10, 100]` with `TransformedTargetRegressor(log1p, expm1)`), `hist_gbr` (`loss in [squared_error, absolute_error]`, depth `4/6`), `random_forest` (`n_estimators=100`, `max_depth in [10, 14]`), and `xgb_hist` (`tree_method="hist"`, `objective in [reg:squarederror, reg:absoluteerror]`, `max_depth=4`, `n_estimators=200`).
- **Train-Fold-Only Fit Guarantee:** Every `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`, and estimator (including `HistGradientBoostingRegressor`'s `10%` internal early-stopping validation) was fitted **inside each cutoff's training slice**, never touching validation targets or December data.

---

## 14. Controlled ML Validation Experiments

Batch 2 (`reports/phase5_4_2_batch2_implementation_report.md`, `phase5_4_2_batch2_validation_results.csv`, `phase5_4_2_batch2_model_comparison.csv`; `runtime = 616.86s`, `max RSS = 298.68 MB`) executed **`240` cutoff fits** (`12 configs × [4 h=1 combos × 3 cutoffs + 4 h=7 combos × 2 cutoffs]`) over cutoffs `2025-11-09`, `2025-11-16`, and `2025-11-23`, aggregating into **`96` validation comparison records**.

### 14.1 Validation Family Trends (`28,438` Validated Rows Across the `8` Combos)

1. **Tree GBDTs & Random Forests Dominated Validation:** Across all `8` combinations, `xgb_hist` (`4` combos), `random_forest` (`3` combos), and `hist_gbr` (`1` combo) ranked #1, far ahead of linear `ridge_raw` (`rank 3` in `state | total_demo | h=1` at `39.63%`, `rank 9` elsewhere at `39.66%–96.83%`).
2. **`ridge_log1p` Root-Cause Failure Investigation (`phase5_4_2_batch2_final_audit.md`):** `ridge_log1p` ranked `10–12` everywhere, producing extreme validation errors (up to `1.44e10` on `Maharashtra` in `state | total_demo | h=7`). Read-only root-cause inspection confirmed `nonfinite = 0` and clean `>=0` clipping (`2.25%` zeros); the blow-up resulted from fitting linear Ridge between **unlogged linear volume predictors** (`trailing_7d_mean`, `TargetEncoder`) + `trailing_30d_obs_count` (`coef = +1.0345`) and `log1p(y)` (`train max = 11.53`). Linear extrapolation in log-space produced `z_hat = 19.06..23.39`, which `expm1` exploded exponentially. `ridge_log1p` was cleanly filtered out by validation selection and barred from Batch 3.
3. **Validation ML vs. Baseline Reality Check:** Even on November validation before December shifting, **ML beat the winning baseline in only `3` of `8` combinations** (`district | total_bio | h=1`: `-1.82 pp`; `district | total_demo | h=1`: `-6.88 pp`; `state | total_demo | h=1`: `-5.61 pp`), while losing slightly or moderately on all four `h=7` settings and `state | total_bio | h=1` (`+0.61` to `+5.63 pp`).

### 14.2 Precision Statement on December Isolation During Batch 2

As documented in `reports/phase5_4_2_batch2_final_audit.md`:
> December 2025 rows were loaded into RAM during `dataset_builder` assembly of the `122`-day `Sep–Dec` panel, contributed to Phase 5.1/5.2's upstream `759`-district presence/eligibility cohort definition, and underwent structural schema validation in `validate_source_panel`. **However, zero December rows, predictors, or target values entered any Batch 2 preprocessor `.fit()`, model training fold, internal early-stopping split, hyperparameter ranking, saved `.joblib` artifact, or frozen selection** (`ml_validation_predictions.parquet` has `341,256` rows with `dec_rows = 0` and `max_target = 2025-11-29`; bitwise invariance under extreme December value corruption was regression-tested in `test_december_test_mutation_produces_identical_batch2_results`).

---

## 15. Frozen Model Selection Results

Validation selection froze `8` configurations in `experiments/phase5/ml/ml_validation_selection_manifest.json` (`SHA-256: 5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b`), persisting **`20` winning cutoff `.joblib` models + `20` `.metadata.json` files** under `experiments/phase5/ml/artifacts/` (`december_test_accessed: false` on all 20; `20/20` SHA-256 verified):

| Combination Key | Frozen ML Config (`Model Family`) | Batch 3 Loaded Cutoff | Frozen `.joblib` Artifact SHA-256 (Prefix) | Batch 2 Train Rows (`Last Cutoff`) | Val WAPE (%) | Val MAE | Val RMSE |
|---|---|---|---|---:|---:|---:|---:|
| `total_bio__h1__district` | `xgb_hist__l2_d4` (`xgb_hist`) | `2025-11-23` | `396819f64b844543...` | 20,914 | 35.65% | 159.31 | 267.92 |
| `total_bio__h1__state` | `random_forest__d10` (`random_forest`) | `2025-11-23` | `4e46d09a8d9c659a...` | 1,031 | 33.91% | 3,182.04 | 6,408.55 |
| `total_bio__h7__district` | `xgb_hist__l2_d4` (`xgb_hist`) | `2025-11-16` | `375a529ac08ea269...` | 10,259 | 39.72% | 193.58 | 333.40 |
| `total_bio__h7__state` | `hist_gbr__l2_d6` (`hist_gbr`) | `2025-11-16` | `fc6271e2235d807c...` | 526 | 37.55% | 3,842.04 | 7,028.17 |
| `total_demo__h1__district` | `random_forest__d10` (`random_forest`) | `2025-11-23` | `35205ff9842eeb72...` | 21,561 | 40.28% | 151.80 | 331.18 |
| `total_demo__h1__state` | `xgb_hist__l2_d4` (`xgb_hist`) | `2025-11-23` | `5a4daeda2b668b04...` | 1,039 | 36.25% | 2,859.13 | 7,306.38 |
| `total_demo__h7__district` | `xgb_hist__l1_d4` (`xgb_hist`) | `2025-11-16` | `b3436dbce75ad8c3...` | 11,029 | 48.08% | 183.13 | 389.99 |
| `total_demo__h7__state` | `random_forest__d14` (`random_forest`) | `2025-11-16` | `dfe0c6885550d785...` | 536 | 46.91% | 3,735.56 | 8,714.91 |

---

## 16. Held-Out December 2025 Evaluation

Batch 3 (`src/forecasting/ml_heldout_evaluation.py`, `reports/phase5_4_2_batch3_heldout_test_results.csv`, `phase5_4_2_batch3_test_manifest.json`; `runtime = 33.65s`, `max RSS = 194.15 MB`) evaluated the frozen latest pre-December cutoff `.joblib` models on the held-out December 2025 test set (`forecast_origin_date` `2025-12-01..2025-12-28`, `target_date` `2025-12-02..2025-12-29`):

- **Unobserved Targets Excluded (Zero-vs-Missing Integrity Preserved):** Across `85,656` in-range test candidates, **`15,855`** unobserved target rows (`5,230` bio district `h=1`; `216` bio state `h=1`; `5,219` bio district `h=7`; `216` bio state `h=7`; `2,499` demo district `h=1`; `108` demo state `h=1`; `2,459` demo district `h=7`; `108` demo state `h=7`) were excluded cleanly while preserving `100.0%` coverage across all **`69,801`** scorable observed target rows (`759` districts and `36` states). Zero refitting, zero hyperparameter updates, and zero December feature leakage occurred.

| Grain | Target | H | Origins Span | Targets Span | In-Range Cand / Unobs Excl / Scored | ML WAPE (%) | ML MAE | ML RMSE | ML Bias | Macro Geo MAE | Median Geo MAE |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `district` | `total_bio` | `1` | `12-01..12-28` | `12-02..12-29` | 22,768 / 5,230 / **17,538** | 43.32% | 192.42 | 330.74 | +56.21 | 189.50 | 141.70 |
| `state` | `total_bio` | `1` | `12-01..12-28` | `12-02..12-29` | 1,080 / 216 / **864** | 46.08% | 4,155.50 | 8,348.80 | +959.90 | 4,027.53 | 2,513.15 |
| `district` | `total_bio` | `7` | `12-01..12-22` | `12-08..12-29` | 18,214 / 5,219 / **12,995** | 47.84% | 205.67 | 345.61 | +33.04 | 201.25 | 154.09 |
| `state` | `total_bio` | `7` | `12-01..12-22` | `12-08..12-29` | 864 / 216 / **648** | 54.41% | 4,691.24 | 8,710.50 | +1,139.71 | 4,522.47 | 2,944.12 |
| `district` | `total_demo` | `1` | `12-01..12-28` | `12-02..12-29` | 22,770 / 2,499 / **20,271** | 37.72% | 127.65 | 220.46 | +7.69 | 126.40 | 89.87 |
| `state` | `total_demo` | `1` | `12-01..12-28` | `12-02..12-29` | 1,080 / 108 / **972** | 34.41% | 2,430.54 | 5,054.34 | +537.59 | 2,430.54 | 1,271.24 |
| `district` | `total_demo` | `7` | `12-01..12-22` | `12-08..12-29` | 18,216 / 2,459 / **15,757** | 48.56% | 159.77 | 306.43 | +29.44 | 158.15 | 96.09 |
| `state` | `total_demo` | `7` | `12-01..12-22` | `12-08..12-29` | 864 / 108 / **756** | 37.35% | 2,563.26 | 5,671.87 | +544.26 | 2,563.26 | 1,366.71 |

---

## 17. ML versus Baseline Final Comparison

Matching predictions strictly 1-to-1 on identical observed December target rows (`reports/phase5_4_2_batch3_ml_vs_baseline_comparison.csv`):

| Grain | Target | H | Frozen ML Config | Baseline Winner | ML Val WAPE | Base Val WAPE (`Full N`) | ML Dec WAPE | Base Dec WAPE | WAPE Delta (`ML−Base`) | ML Dec MAE | Base Dec MAE | ML Dec RMSE | Base Dec RMSE | ML Beats Base (Dec)? |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `district` | `total_bio` | `1` | `xgb_hist__l2_d4` | `expanding_mean` | 35.65% | 37.48% | 43.32% | 43.56% | **`-0.24 pp`** | 192.42 | 193.46 | 330.74 | 320.46 | **`True`** |
| `state` | `total_bio` | `1` | `random_forest__d10` | `dow_median` | 33.91% | 33.30% | 46.08% | 43.70% | **`+2.38 pp`** | 4,155.50 | 3,940.85 | 8,348.80 | 7,819.66 | `False` |
| `district` | `total_bio` | `7` | `xgb_hist__l2_d4` | `dow_median` | 39.72% | 38.83% | 47.84% | 46.13% | **`+1.71 pp`** | 205.67 | 198.33 | 345.61 | 334.44 | `False` |
| `state` | `total_bio` | `7` | `hist_gbr__l2_d6` | `dow_median` | 37.55% | 34.01% | 54.41% | 49.81% | **`+4.59 pp`** | 4,691.24 | 4,295.18 | 8,710.50 | 8,528.04 | `False` |
| `district` | `total_demo` | `1` | `random_forest__d10` | `expanding_mean` | 40.28% | 47.16% | 37.72% | 43.28% | **`-5.56 pp`** | 127.65 | 146.46 | 220.46 | 252.11 | **`True`** |
| `state` | `total_demo` | `1` | `xgb_hist__l2_d4` | `expanding_mean` | 36.25% | 41.86% | 34.41% | 37.27% | **`-2.86 pp`** | 2,430.54 | 2,632.73 | 5,054.34 | 5,437.63 | **`True`** |
| `district` | `total_demo` | `7` | `xgb_hist__l1_d4` | `expanding_mean` | 48.08% | 46.82% | 48.56% | 45.21% | **`+3.35 pp`** | 159.77 | 148.74 | 306.43 | 255.46 | `False` |
| `state` | `total_demo` | `7` | `random_forest__d14` | `expanding_mean` | 46.91% | 41.28% | 37.35% | 39.07% | **`-1.72 pp`** | 2,563.26 | 2,681.50 | 5,671.87 | 5,602.86 | **`True`** |

*(Note: Full December macro-geography MAE matched identical win/loss direction across all `8` pairs—ML lower than baseline on the exact `4` winning combos (`189.50 vs 190.29`, `126.40 vs 145.05`, `2,430.54 vs 2,632.73`, `2,563.26 vs 2,681.50`), higher on the `4` losing combos.)*

### 17.1 Why ML Wins Where It Wins — and Loses Elsewhere

1. **Short-Horizon `total_demo` (`h=1`) Has Strong Learnable Autoregressive + Weekday Signal:** Phase 4.4 proved `total_demo` exhibits a significant weekday–weekend contrast (`+111k`), and `h=1` causal lags (`hist_at_t`, `trailing_7d_mean`, `trailing_7d_vs_14d_ratio`) capture momentum directly. Combined with `expanding_mean` carrying higher bias under non-stationary `total_demo` shifts, pooled `RandomForest` (`-5.56 pp` district) and `XGBoost` (`-2.86 pp` state) captured joint lag-weekday interactions cleanly.
2. **State `total_bio` and District `h=7` Lose Because of Regime Shift + Small `h=7` Training Samples:**
   - First, pre-December `total_bio` cutoffs learned higher November biometric scale; without December refitting, ML predicted systematically high in December (`Bias = +56.21`, `+959.90`, `+33.04`, `+1,139.71`). Meanwhile, `dow_median` (which continuously incorporates observed December dates up to origin `t`) adapted naturally as `total_bio` declined (`Bias = -18.81` to `+362.75`, and `dow_median` beat `expanding_mean` on retrospective test for `district bio h=1` too at `42.24%`).
   - Second, `h=7` validation cutoffs end on `2025-11-16`, yielding only `526–536` training rows at state grain and `10,259–11,029` rows at district grain (`~48%` fewer training points than `h=1`), weakening tree splits relative to robust `dow_median` and `expanding_mean` estimators.
3. **Validation Rank Generalization:** All `3` combinations where ML won on November validation (`district bio h=1`, `district demo h=1`, `state demo h=1`) also won in December, plus `state demo h=7` flipped to a win (`-1.72 pp`) as demographic volumes stabilized in December relative to mid-November shifts.

---

## 18. Geographic Error Analysis

`reports/phase5_4_2_batch3_geography_error_analysis.csv` (`3,180` rows across `759` districts and `36` states per combo) decomposed December errors spatially:

- **District Error Distribution (Moderate Top-Unit Share; State Concentration Driven by Volume):**
  - Top `3` error-contributing districts account for **`2.3%` to `4.1%`** of total district combo absolute error (`2.6%–2.8%` of actual volume), confirming that district errors are **broadly distributed rather than dominated by 1–2 corrupted districts**.
  - State-aggregated error from district predictions mirrors national population/operational concentration:
    - `district | total_bio | h=1`: `Maharashtra` (`14.6%` error / `13.2%` vol), `Uttar Pradesh` (`14.4%` / `13.0%`), `Bihar` (`7.2%` / `7.4%`). Top individual districts by absolute error (`Maharashtra | Thane`: MAE `1,214.6`, Bias `+804.6`; `Maharashtra | Pune`: MAE `1,163.8`, Bias `+647.2`; `Maharashtra | Nashik`: MAE `1,139.2`, Bias `+908.9`). Note how Pune ML actually beat the baseline by `-8.79 pp` (`34.19%` vs. `42.98%`) while smaller Maharashtra districts (`Buldhana`, `Amravati`) overpredicted heavily (`+37.79 pp` / `+35.48 pp` vs. baseline).
    - `district | total_demo | h=7`: `Maharashtra` error share spiked disproportionately to **`24.1%`** on just **`9.8%`** of actual volume (followed by `Uttar Pradesh` `15.1%` err / `20.4%` vol, `West Bengal` `8.2%` err / `7.0%` vol).
- **State Grain Concentration & Small-Jurisdiction Percentage Blow-Up:**
  - Across `36` states, the top `3` states account for **`32.2%–43.8%`** of total state ML absolute error (`33.5%–40.5%` of volume).
  - Lowest WAPE states included large, smoother territories (`West Bengal` `30.90%` bio `h=1`; `Andhra Pradesh` `25.45%` demo `h=1` and `23.09%` demo `h=7`).
  - Highest percentage WAPE anomalies occurred exclusively in **very low-volume or Northeastern/island territories** where fixed positive predictions met low December denominators (`Sikkim | North Sikkim`: WAPE `2,583.26%`, MAE `177.8`, Bias `+177.8`; `Madhya Pradesh | Pandhurna`: WAPE `386.41%`, MAE `12.2`; `Manipur | Tamenglong` / `Bishnupur`: WAPE `263.51%` / `657.87%`; `Lakshadweep` state bio `h=7` `3,866.80%` [MAE `762.0`] & state demo `h=1` `3,259.46%` [MAE `350.1`]; `Manipur` state demo `h=7` `193.88%`).

---

## 19. Forecasting Limitations and Failure Cases

1. **Aggregate Operational Events Only (Not Unique Individuals or True Demand):** A single Aadhaar update event does not identify unique residents, population denominators, or active enrolment-centre capacity. High volume must never be misconstrued as unmet demand or fraud, nor low volume as underserved status.
2. **Short Observed Study Window & Non-Stationary Regime Shift:** Observed data covers only `Sep–Dec 2025` (`Dec 2–29` realized test targets, `19–27` active days; `Dec 30–31` unobserved in bio/demo). No annual/festival/school-admission yearly cycle is observable, and November→December shifts caused universal positive bias (`+7.69` to `+1,139.71`) on frozen pre-December ML checkpoints.
3. **Positive ML Bias Across All 8 Settings:** Without periodic retraining/online mean recentering (explicitly deferred from Batch 3 to preserve pure frozen evaluation), tree ensembles anchored to November level features systematically overpredicted December volumes.
4. **Low-Volume WAPE Sensitivity:** Small jurisdictions (`Lakshadweep`, `North Sikkim`, `Pandhurna`) exhibit massive WAPE variance even on modest absolute errors (`MAE = 12–762`), reinforcing why `MAE` and `macro_geo_mae` must always accompany pooled `WAPE`.
5. **`h=7` Boundary Sample Compression:** Purging `Nov 24–29` cut `h=7` pre-test cutoff data to `2025-11-16`, reducing training size (~`10.3k`–`11.0k` district; `526`–`536` state) and degrading `h=7` district ML performance below simple baselines.
6. **Live Colab Verification Pending:** Local CPU setup, SHA-256 verification, and dataset caching succeeded (`phase5_3_1`), whereas live Google Colab VM + Drive runtime execution remains unverified (`phase5_3_1_1` `PENDING`).

---

## 20. Computational Efficiency and Reproducibility

- **Measured CPU & Memory Footprint (Windows 11, `12` CPUs, `7.68 GB` RAM):**
  - Phase 5.1 Feasibility Audit: `19.52s`, `72.98 MB` peak traced RAM
  - Phase 5.2 Dataset Assembly (`388,448 × 36`): `19.34s`, `391.19 MB` peak traced RAM (`7.96 MB` Snappy Parquet cache; `0.11s` 12-col reload)
  - Phase 5.3.2 Baseline Evaluation (`5` baselines × `12` combos): `1,852.39s` (`~31 min`), `467.86 MB` peak traced RAM
  - Phase 5.4.2 Batch 2 ML Validation (`240` cutoff fits, `12` configs × `8` combos): `616.86s` (`~10.3 min`), `298.68 MB` max RSS
  - Phase 5.4.2 Batch 3 Held-Out Evaluation (`69,801` predictions + baseline alignment + error report): `33.65s`, `194.15 MB` max RSS
- **Cryptographic Reproducibility & Protected Checksums:**
  - Prepared Dataset Fingerprint SHA-256: `53816c37c9c028146337cdcfdfe79ee3eb6400114c2716116f88c763ba53b1b8`
  - Frozen Baseline Selection Manifest SHA-256: `863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809`
  - Frozen ML Selection Manifest SHA-256: `5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b`
  - `20 / 20` winning `.joblib` cutoff model SHA-256 hashes verified against `.metadata.json` and manifests; `186 / 186` protected repository files verified (`MISMATCHES=0`); `49 / 49` Phase 5 pytest cases passing cleanly.

---

## 21. Final Research Findings

1. **Disciplined Engineering Beats Complex Shortcuts:** Removing `591,454` duplicates, keeping `89` corrupted rows quarantined, separating `NaN` outages from genuine `0`s, purging `9,552` `h=7` validation rows overlapping December, and blocking future `t+1..t+6` Phase 3 lags transformed a noisy administrative export into a provably leakage-free benchmark.
2. **ML Delivers Clear Empirical Gains Only When Signal-to-Noise & Horizon Align:** Pooled `RandomForest` and `XGBoost (hist)` substantially reduce `total_demo` short-horizon (`h=1` district `-5.56 pp`, state `-2.86 pp`) and `state` `h=7` (`-1.72 pp`) forecast error relative to expanding averages, and marginally improve `district | total_bio | h=1` (`-0.24 pp`).
3. **Stateless Adaptive Heuristics Remain Formidable Benchmarks Under Distribution Shifts:** When series undergo abrupt level drops (`total_bio` Nov→Dec) or when multi-step `h=7` training samples shrink at district granularity (`total_demo h=7`), frozen pre-shift ML overpredicts, whereas lightweight adaptive baselines (`dow_median`, `expanding_mean`) achieve superior WAPE and MAE (`+1.71` to `+4.59 pp` margin over ML) at tiny compute cost.
4. **Target-Space Transforms Require Matching Predictor Scales:** Target log-transforms paired with linear unlogged level predictors (`ridge_log1p`) fail catastrophically via exponential extrapolation (`WAPE > 100%–1,200,000%`), validating strict out-of-sample gating and non-linear/native-scale modeling.

---

## 22. Recommended Deployment Strategy

Rather than deploying ML uniformly across every series, adopt an **empirical champion-challenger routing rule** calibrated directly to Batch 3 held-out December evidence (alongside weekly rolling refits when moving beyond frozen evaluation into live production):

```mermaid
flowchart TD
    Q["Incoming Forecast Request (grain, target, horizon)"] --> N{"grain == national?"}
    N -- "Yes" --> NB["Route to Phase 5.3.2 Baseline (expanding_mean / dow_median / expanding_median)"]
    N -- "No (district or state)" --> D1{"target == total_demo?"}
    D1 -- "h=1 district" --> M1["Deploy Pooled RandomForest (random_forest__d10): -5.56 pp WAPE"]
    D1 -- "h=1 state" --> M2["Deploy Pooled XGBoost Hist (xgb_hist__l2_d4): -2.86 pp WAPE"]
    D1 -- "h=7 state" --> M3["Deploy Pooled RandomForest (random_forest__d14): -1.72 pp WAPE"]
    D1 -- "h=7 district" --> B1["Use Baseline (expanding_mean / retrospective dow_median); ML +3.35 pp worse"]
    D1 -- "No (target == total_bio)" --> B2{"horizon == h=1 and grain == district?"}
    B2 -- "Yes" --> M4["Conditional ML (xgb_hist__l2_d4, -0.24 pp) vs Adaptive DOW-Median"]
    B2 -- "No (state h=1 or h=7 any)" --> B3["Deploy Statistical Baseline (dow_median): beats frozen ML by 1.71-4.59 pp"]
```

- **Tier 1 Production ML Candidates (`total_demo` `h=1` `district`/`state` and `state` `h=7`):** Deploy with weekly causal rolling refits (updating training through latest observed `t`), enforcing `>= 14/30d` origin history gates and missing-versus-zero input preservation.
- **Statistical Champion Routes (`total_bio` `state` / `h=7` `district`, `total_demo` `h=7` `district`, and all `national` targets):** Retain `dow_median` and `expanding_mean` as primary operational forecasters until rolling online adaptation or external drivers overcome biometric level drift.
- **Enrolment & Tail Districts (`48` Excluded Districts):** Treat `total_enroll` and intermittent/sparse districts as non-automated monitoring series rather than uncalibrated daily point-forecast consumers.

---

## 23. Future Research Directions

*(All items below represent deferred next-phase research directions; none are implemented in Phase 5.4.3.)*

### A. Forecasting Improvements
- Test **online weekly expanding refits** during Batch 3-equivalent walk-forward horizons (`2025-11-30..2025-12-28`, originally proposed in `phase5_4_ml.yaml`) vs. static frozen cutoffs to measure how much of the `+7.67` to `+16.86 pp` biometric drift disappears once recent December scale updates enter training.
- Evaluate **residual/ratio targets** (`y(t+h) - trailing_14d_mean(t)`) and **log-transformed feature pairs** (`log1p(X)` paired with `log1p(y)`) so linear/tree estimators learn scale-invariant changes rather than raw volume plateaus across small vs. massive districts.
- Expand calendar covariates with verified public holidays and state-level administrative drive schedules if external metadata is curated.

### B. Uncertainty Estimation
- Replace point-only forecasts with **conformal prediction intervals** calibrated strictly on validation residuals (`Nov 10–29`), or quantile-loss GBDT models (`q10`, `q50`, `q90`), conditioned separately by district volume tier (`<100`, `100–500`, `>500` daily events) and `days_since_last_obs`.

### C. Geographic Reconciliation
- Implement and backtest **bottom-up and MinT/OLS hierarchical reconciliation** summing the `759` district forecasts (plus Tier-2 residual allocation) upward to canonical `state` and `national` totals on matching observed days, testing whether pooling `759` district trajectories beats sparse `36`-state direct models.

### D. Monitoring and Drift Detection
- Track rolling **mean bias**, **PSI / feature-distribution shift** on `trailing_7d_vs_14d_ratio` and `days_since_last_obs`, and **API reporting completeness alerts** (`observed_districts / 759`) to detect regime outages (like August 2025 or late-December enrolment gaps) before stale forecasts are surfaced.

### E. Operational Decision-Support Integration
- Combine calibrated forecast ranges (and prediction-coverage confidence flags) with **external census population denominators and verified centre-capacity datasets** (strictly absent today) before building any staffing or mobile-camp prioritization tool—preventing raw event volume from conflating administrative size with service deficit.

### F. Deployment and API Integration
- Execute live Google Colab parity check (`phase5_3_1_1_live_colab_verification_report.md`), package deterministic scikit-learn/XGBoost inference behind a lightweight FastAPI/batch scoring service validating the exact `26`-predictor schema and SHA-256 artifact manifests, and attach model-routing metadata (`ml` vs. `baseline`) per `(grain, target, horizon)`.
