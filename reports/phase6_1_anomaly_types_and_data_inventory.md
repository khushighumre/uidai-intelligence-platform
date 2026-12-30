# Phase 6.1 — Data Inventory & Anomaly Type Taxonomy

- **Phase:** `6.1` (Audit & Taxonomy Only — No Models Trained, No Code Implemented, Zero December Test Rows Read)
- **Date:** `2026-12-30`

---

## 1. Verified Data Asset Inventory (Actual Inspected Schemas & Counts)

All counts and column schemas below were directly verified from PyArrow Parquet metadata and Phase 1–5 artifact audits without altering any existing datasets.

### 1.1 Feature Store Tables ([data/processed/feature_store/](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/feature_store/district_daily_features.parquet))

| File | Rows | Cols | Disk Size | Key Granularity & Phase 6 Suitability |
|---|---:|---:|---:|---|
| `district_daily_features.parquet` | `81,446` | `69` | `7.54 MB` | Observed `(date, state, district)` rows (`2025-03-01`..`2025-12-31`). **Primary Phase 6 analytical input** (filtered to `Sep–Dec` & `759` Tier-1 districts). |
| `district_calendar_features.parquet` | `246,942` | `70` | `7.95 MB` | Complete `807 x 306` daily scaffold (`165,496` NA gap rows + `any_source_observed`). Useful as calendar-gap reference; avoid loading full table unnecessarily on `8 GB` RAM. |
| `state_daily_features.parquet` | `3,831` | `64` | `754 KB` | Observed `(date, state)` across `36` states/UTs. **Primary state monitoring & peer denominator source.** |
| `national_daily_features.parquet` | `115` | `64` | `68.8 KB` | National daily union dates (`14` sparse `Mar–Jul`, `0` `Aug`, `101` dense `Sep–Dec`). Statistical monitoring only. |
| `district_summary_features.parquet` | `807` | `36` | `131.7 KB` | Static full-period (`Mar–Dec`) district summaries (`bio_daily_mean`, `reporting_coverage_pct`, `pincode_multi_state_count`). **Prohibited as causal daily predictor** (future leakage); usable only for metadata flags. |

### 1.2 Upstream Aggregated, Clean, Quarantine & Forecasting Governance Tables

| Dataset Layer | Verified Files & Counts | Phase 6 Role |
|---|---|---|
| **Aggregated Daily** ([data/processed/aggregated/](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/aggregated/biometric_district_daily.parquet)) | `12` Parquets: national (`89` bio / `95` demo / `92` enroll rows), state (`3,155` / `3,359` / `2,918`), district (`66,213` / `71,283` / `57,449`), pincode (`1,616,299` / `1,478,032` / `936,201` = **`4,030,532`** pincode-day rows). | `*_district_daily` & `*_state_daily` already consolidated into feature store. Pincode Parquets preserved for optional secondary drill-down only (`chunked by state`). |
| **Cleaned Transaction Parquets** | `biometric_clean.parquet` (`1,766,178`), `demographic_clean.parquet` (`1,598,069`), `enrolment_clean.parquet` (`983,047`); Total = `4,347,294`. | Read-only provenance; daily operational anomaly detection operates on aggregated/feature-store grain. |
| **Quarantine Ledgers** | `biometric_quarantine` (`34`), `demographic_quarantine` (`30`), `enrolment_quarantine` (`25`); Total = `89` rejected schema/geo rows. | Confirms ingestion hygiene errors already isolated; not anomaly training labels. |
| **Forecasting Eligibility** ([forecast_eligibility_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/forecasting/forecast_eligibility_summary.csv)) | `844` units: `759` `sufficiently_observed` districts (`union >= 80`, `bio >= 60`, `demo >= 60`), `48` excluded districts (`19` limited, `18` highly intermittent, `11` insufficient — including `15` missing `>= 1` source entirely), `36` states, `1` national (`ALL_INDIA`). | Exact governance filter separating well-monitored Tier-1 cohorts from sparse/excluded districts. |
| **Frozen Phase 5 Forecasts & Policy** | `ml_validation_predictions.parquet`, `baseline_validation_predictions.parquet`, [configs/phase5_5_decision_policy.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_5_decision_policy.yaml). | Source of forecast residuals & active/shadow policy metadata (December held-out predictions locked during calibration). |

### 1.3 Verified Temporal Coverage Structure (Constraining All Anomaly Designs)

- **March–July 2025 (`153` cal days):** Only `14` union dates (`5` biometric, `5` demographic, `13` enrolment); `1` snapshot day per month (`1st`) in bio/demo aggregating mega-totals (`9.0M–16.5M` ops/month).
- **August 2025 (`31` cal days):** `0` observed dates across all sources (`100%` reporting blackout).
- **September–December 2025 (`122` cal days):** `101` union days (`82.8%`), `84` biometric (`68.9%`), `90` demographic (`73.8%`), `79` enrolment (`64.8%`), longest missing union run `12` days. Zero inflation (`Sep–Dec` district daily): `total_bio` `0.00%`, `total_demo` `0.01%` (`6/69,429`), `total_enroll` `0.00%`, whereas **`age_18_greater` is `73.96%` zeros** and `age_5_17` is `14.68%` zeros.
- **Partial-Source Coupling in `district_daily_features` (`81,446` rows):** Only `45,796` (`56.23%`) observe all 3 sources simultaneously; `21,907` (`26.90%`) observe 2 sources; `13,743` (`16.87%`) observe only 1 source (`1,864` bio-only, `4,514` demo-only, `7,365` enroll-only).

---

## 2. Supported vs. Unsupported Anomaly Types

### A. Volume Anomalies

| Subtype | Status | Scope & Guardrails |
|---|---|---|
| **Unexpected biometric update spikes (`total_bio`)** | **Supported** | Primary anomaly target across `36` states and `759` Tier-1 districts in `Sep–Dec 2025` (`biometric_observed == True`). Robust median/MAD required due to `skew = 3.12`. |
| **Unexpected demographic update spikes (`total_demo`)** | **Supported** | Primary anomaly target (`demographic_observed == True`). Phase 4 already observed `401` district-days `>= 10,000`; weekday-conditioned baselines prevent Tuesday/Thursday operational peaks from drowning weekend surges. |
| **Unexpected enrolment spikes (`total_enroll`)** | **Conditionally Supported** | Feasible on observed `Sep–Nov` days (`enrolment_observed == True`), but severely coverage-limited in December (`11/31` national days observed, `42.8%` district missingness across `Sep–Dec`). Never treat absent December enrolment days as `0`. |
| **Sudden operational drops** | **Conditionally Supported (Source-Conditioned Only)** | **Valid ONLY** when conditioned strictly on `biometric_observed == True` or `demographic_observed == True` (e.g., an observed low count or `-70%` drop below causal median while the district/pincode reporting pipeline is active). **Rejected on coalesced `total_operations`** because late-Sep bio/demo gaps and `Dec 1–20` enrolment gaps induce artificial pipeline step-drops. |
| **Raw reporting outage detection** | **Supported as Data-Quality / Pipeline Health Signal** | Detectable deterministically via missingness duration (`days_since_last_obs >= 3` or national active-district drop) and kept strictly **separate** from operational transaction anomalies. |

### B. Temporal Anomalies

| Subtype | Status | Scope & Guardrails |
|---|---|---|
| **Deviations from short-term historical trajectory** | **Supported** | Rolling causal `[t-14, t-1]` / `[t-28, t-1]` median & MAD deviations (`>= 14` observed days in trailing `30d`). |
| **Day-of-week pattern deviations** | **Supported (Target-Specific)** | Validated primarily for `total_demo` (Phase 4.4 confirmed `+111,182` national weekday–weekend median effect) and weekend spikes across `total_bio`/`total_enroll`. Requires at least `>= 3` matching weekday or weekend prior observations `<= t - 1`. |
| **Persistent structural breaks & level shifts (`5–14` days)** | **Conditionally Supported** | Detectable inside continuous dense `Sep–Dec` windows (`Oct 13 – Nov 29`, Dec `total_bio`/`total_demo`) using causal CUSUM / two-window median shift ratios—**strictly prohibited across the July -> September cadence jump**. |
| **Annual / multi-quarter seasonal anomalies** | **Unsupported** | Dataset covers `10` months with an empty August and only `14` snapshot days before September; annual/festival-year-over-year baselines cannot be estimated. |

### C. Geographic Anomalies

| Subtype | Status | Scope & Guardrails |
|---|---|---|
| **District deviation vs. own history** | **Supported (`759` Tier-1 Districts)** | Strongest per-unit baseline. The `48` non-eligible districts (`limited`/`intermittent`/`insufficient` observations, including `15` missing `>= 1` source completely) must route to `ABSTAINED / EXCLUDED_DISTRICT_COHORT` or data-coverage monitoring rather than standard anomaly scoring. |
| **District deviation vs. parent state (`state_share` anomaly)** | **Supported** | Evaluates `district_y / parent_state_y` on days when both district and state report, filtering out nationwide or state-wide API batch surges cleanly. |
| **State-level concentration / synchronized regional burst** | **Supported** | Summarizes count & volume share of anomalously elevated districts per parent state on date `t` (plus direct monitoring across all `36` states). |
| **Spatial hotspot / adjacency clustering (Moran's I / Getis-Ord)** | **Unsupported** | No GIS polygon shapefiles or latitude/longitude centroids exist in the repository (`Phase 4 Methodology`). |
| **Legacy & multi-state border artefacts** | **Caveat / Metadata Flagged** | `96` districts contain `pincode_multi_state_count > 0` (heavily concentrated in Telangana `36`, Andhra Pradesh `17`, Tamil Nadu `9`); anomalies on these units must attach border-pincode metadata warnings. |
| **Pincode-level daily scoring (`19,000+` pincodes)** | **Deferred (Secondary Drill-Down Only)** | Aggregated pincode tables (`4.03M` rows) are highly intermittent and strain the `8 GB` memory ceiling; reserve for Phase 6.4+ targeted drill-down inside flagged district-days. |

### D. Cross-Category & Multivariate Anomalies

| Subtype | Status | Scope & Guardrails |
|---|---|---|
| **Bio / Demo / Enrolment proportion decoupling** | **Conditionally Supported (`all_sources_observed == True`)** | Strictly requires simultaneous observation of all involved sources (`45,796` / `56.23%` of district-days). Must **abstain cleanly** (`PARTIAL_SOURCE_MISSING`) whenever any denominator source is `False`/`NaN`. |
| **Biometric–Demographic co-movement breakdown** | **Supported (`>= 2` Sources Observed)** | Builds on Phase 4 finding (`within-district date-demeaned log residual median rho = 0.307`, `between-district rho = 0.897`); flags sudden divergence when `biometric_observed & demographic_observed`. |
| **Age-composition anomalies (`5–17` vs `>17`, `0–5`)** | **Conditionally Supported** | Feasible on `bio_age_5_17`, `bio_age_17_`, `demo_age_17_`, and `age_0_5` (`0–3.2%` zeros). **Unsupported at district grain for `age_18_greater` (`73.96%` zeros) and `age_5_17` enrolment (`14.68%` zeros)** due to discrete low-count ratio instability. |
| **Per-active-pincode operational intensity spikes** | **Supported** | `total_bio / active_pincodes_bio` and `total_demo / active_pincodes_demo` normalize volume spikes by active centre/pincode footprint (`active_pincodes > 0` guarded), distinguishing *localized single-pincode surges* from *broad multi-pincode activity increases*. |

### E. Explicitly Unsupported Claims (Prohibited Interpretations)

1. **Fraud, Ghost Enrolments, or Malicious Activity:** Dataset lacks citizen IDs, rejection/biometric-failure logs, operator IDs, or audit verdicts.
2. **Per-Capita Demand or Underserved Population Claims:** Dataset lacks Census population denominators or age-eligible resident counts.
3. **Centre Accessibility or Infrastructure Capacity Attribution:** `active_pincodes` counts active pincodes with transactions `> 0`, not number of physical Aadhaar Seva Kendras or operator seats.
