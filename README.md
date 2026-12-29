# UIDAI Intelligence Platform

An independent, research-grade data engineering and analytical intelligence platform for Aadhaar biometric updates, demographic updates, and new enrolment operations.

---

## Repository Structure

```text
uidai-intelligence-platform/
├── configs/
│   └── geography/
│       ├── state_aliases.csv
│       ├── district_aliases.csv
│       └── geography_mapping_metadata.md
├── data/
│   ├── raw/                        # Immutable verified source CSVs (12 files, 4,938,837 rows)
│   └── processed/
│       ├── *_clean.parquet         # Phase 2 cleaned datasets (4,347,294 rows)
│       ├── quarantine/             # Phase 2 auditable quarantine records (89 rows)
│       ├── aggregated/             # Phase 3 per-category pincode/district/state/national Parquets
│       └── feature_store/          # Phase 3 unified analytical feature store Parquets
├── reports/                        # Phase 1, Phase 2, and Phase 3 audit reports & dictionaries
├── src/
│   ├── data_engineering/           # Discovery, cleaning, aggregation, integration, calendar, reconciliation
│   └── features/                   # Operational, demographic, geographic, temporal features & orchestrator
└── tests/                          # Automated unit & integration tests
```

---

## Phase 3 Architecture & Data Flow

```text
Phase 2 Cleaned Parquets (one category at a time)
   ├── biometric_clean.parquet   (1,766,178 rows)
   ├── demographic_clean.parquet (1,598,069 rows)
   └── enrolment_clean.parquet   (  983,047 rows)
          │
          ▼  [src/data_engineering/aggregation.py] (chunked PyArrow batch aggregation)
   Category Daily Aggregates (12 Parquet files)
   ├── *_pincode_daily.parquet   (date, state, district, pincode)
   ├── *_district_daily.parquet  (date, state, district)
   ├── *_state_daily.parquet     (date, state)
   └── *_national_daily.parquet  (date)
          │
          ▼  [src/data_engineering/geographic_integrator.py] (1:1 outer join on keys)
   Unified Feature Store (data/processed/feature_store/)
   ├── district_daily_features.parquet     (81,446 rows x 69 cols)
   ├── state_daily_features.parquet        (3,831 rows x 64 cols)
   ├── national_daily_features.parquet     (115 rows x 64 cols)
   ├── district_summary_features.parquet   (807 rows x 36 cols)
   └── district_calendar_features.parquet  (246,942 rows x 70 cols)
```

---

## Aggregation Grain & Collision Policy

- **Primary Analytical Grain:** `date + state + district`.
- **Key Collision Policy:** Phase 2 retained post-standardisation records sharing `(date, state, district, pincode)` where differing raw geographic labels (`Orissa`/`Odisha`, `Ananthapur`/`Ananthapuramu`, etc.) merged onto the same canonical key. Phase 3 confirmed that 100% of collision groups represent distinct raw geographic sub-batches, so operational counts are summed at `(date, state, district, pincode)` before upward aggregation to district, state, and national grains.
- **No Raw Row-by-Row Merging:** Biometric, demographic, and enrolment datasets are never joined on raw row positions; each is aggregated independently, reconciled against source totals, and outer-joined on `(date, state, district)`.

---

## Feature Store Schema & Definitions

Every column across all unified tables is documented in [reports/phase3_feature_dictionary.csv](reports/phase3_feature_dictionary.csv).

- **Observation Indicators:** `biometric_observed`, `demographic_observed`, `enrolment_observed`, `observed_source_count`, `all_sources_observed`, `any_source_observed` (calendar).
- **Operational Volumes & Ratios:**
  - `total_bio = bio_age_5_17 + bio_age_17_` (`68,261,022` total)
  - `total_demo = demo_age_5_17 + demo_age_17_` (`36,597,530` total)
  - `total_enroll = age_0_5 + age_5_17 + age_18_greater` (`5,331,400` total)
  - `total_operations = coalesce(total_bio, 0) + coalesce(total_demo, 0) + coalesce(total_enroll, 0)` when any source is observed (`110,189,952` total events across categories; represents operational event counts, not unique individuals).
  - `total_operations_all_sources`: defined only when `all_sources_observed == True`, else `pd.NA`.
  - `bio_to_enroll_ratio`, `demo_to_enroll_ratio`: defined only when both numerator and denominator sources are observed and `total_enroll > 0`; otherwise `NaN`.
- **Demographic Shares:** `child_enrollment_share`, `school_age_enrollment_share`, `adult_enrollment_share`, `bio_child_share`, `bio_adult_share`, `demo_child_share`, `demo_adult_share` (strictly `[0, 1]`, `NaN` when unobserved or zero denominator).
- **Geographic & Intensity Features:** `active_pincodes` (distinct pincodes with positive activity across the union of all three sources), `observed_pincodes`, `pincode_multi_state_count`, `district_reporting_days`, `district_active_days`, `enroll_per_active_pincode`, `bio_per_active_pincode`, `demo_per_active_pincode`.
- **Calendar & Temporal Features:** `day_of_week`, `day_name`, `is_weekend`, `month`, `quarter`, `day_of_month`, `is_month_start`, `is_month_end`, plus strictly historical lags (`lag_1`, `lag_7`, `lag_14`) and shifted rolling windows (`rolling_mean_7`, `rolling_std_7`, `rolling_mean_14`, `rolling_std_14`) for `total_enroll`, `total_bio`, and `total_demo`.

---

## Missing Reporting Semantics

- **Observed Zero vs. Missing Reporting:** Observed zero-count records (e.g., 11 biometric and 1,653 demographic rows) retain `*_observed = True` and count `0`. Unobserved `(date, state, district)` combinations retain `*_observed = False` and `pd.NA` in source count columns.
- **Calendar Scaffold:** `district_calendar_features.parquet` expands all 807 observed districts across all 306 calendar days (`2025-03-01` to `2025-12-31`), keeping `165,496` unreported district-days as `pd.NA` (`any_source_observed = False`) so daily averages and historical windows are never zero-inflated.

---

## Geographic Limitations

- **State/District Coverage:** 36 canonical states/UTs and 807 canonical state-district pairs (`785` observed in all 3 sources on at least 1 day; `7` districts absent in biometric, `2` in demographic, `13` in enrolment).
- **Historical & Border Ambiguities:** Legacy pre-2014 state tags (Telangana districts appearing under Andhra Pradesh), post-2019 J&K/Ladakh border pincodes, undivided districts (`Andamans`, `Medinipur`), and sub-district/block labels (`Bardez`, `Najafgarh`, `Domjur`) are preserved as state-qualified keys with `pincode_multi_state_count` indicators rather than overwritten by assumptions.

---

## Temporal Feature Methodology

Raw exports contain monthly snapshots in March–July 2025, **no reporting in August 2025**, and dense near-daily reporting in September–December 2025 (`115` total observed dates across `306` calendar days). To prevent sparse months from distorting rolling windows and to prevent future leakage:
1. All lags and rolling statistics are computed on the **contiguous daily calendar** sorted by `(state, district, date)`.
2. Rolling windows strictly apply `shift(1)` with `min_periods=7` (7-day) and `min_periods=14` (14-day), excluding the current date `t` and preserving `NaN` when prior calendar days are missing.

---

## Reproduction Instructions

Run from the `uidai-intelligence-platform/` directory:

```bash
# Phase 1: Dataset Discovery & Verification
python -m src.data_engineering.inspect_datasets --source-dir ../UIDAI/Dataset

# Phase 2: Data Cleaning & Geographic Standardisation
python -m src.data_engineering.clean_datasets

# Phase 3: Unified Aggregation & Feature Store
python -m src.features.feature_store

# Run Automated Test Suite
python -m pytest tests/ -v
```
