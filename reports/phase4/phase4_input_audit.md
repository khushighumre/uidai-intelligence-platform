# Phase 4 Input & Repository Audit

- **Audit Date (UTC):** `2026-12-29T13:25:00+00:00`
- **Repository:** `uidai-intelligence-platform/` (`UIDAI/` verified untouched and read-only)

## 1. Phase 2 Input Fingerprints Verified

| File | Size (bytes) | Verified SHA-256 | Matches Phase 3 Report |
|---|---:|---|---|
| `data/processed/biometric_clean.parquet` | 11,397,607 | `123ac85a9b47683a7541009d5f9150501dc8cd3f576e8b5116426a670f78e706` | `True` |
| `data/processed/demographic_clean.parquet` | 9,761,106 | `35835a412b7e0b2c4c2ceaa3430a282adc90fb6c7099546000ec10a74f2213fc` | `True` |
| `data/processed/enrolment_clean.parquet` | 5,941,123 | `fad7d6431f160eab9e66ddabeedc2eac58285f0ec431e675b4bbb0781c15b7ff` | `True` |

## 2. Phase 3 Feature Store Inventory & Schema Verification

| Feature Store File | Rows | Columns | Size (bytes) | Key Columns | Key Duplicates | Date Coverage | SHA-256 |
|---|---:|---:|---:|---|---:|---|---|
| `district_daily_features.parquet` | 81,446 | 69 | 7,542,009 | `date, state, district` | 0 | `2025-03-01` to `2025-12-31` | `ee73086e4efa16a19a3c8399d620ae36aba1b0c5edca9b20bd53137f1946ee0c` |
| `state_daily_features.parquet` | 3,831 | 64 | 754,243 | `date, state` | 0 | `2025-03-01` to `2025-12-31` | `2d188be5c609f72bdb2d046fb7df1de5c3b14ef4889f8e1307040bdada629030` |
| `national_daily_features.parquet` | 115 | 64 | 68,761 | `date` | 0 | `2025-03-01` to `2025-12-31` | `42b7c5c170ae162e202d0be767ff88bedab86c8ba7d17dc79ed240de7e316df1` |
| `district_summary_features.parquet` | 807 | 36 | 131,693 | `state, district` | 0 | `2025-03-01` to `2025-12-31` | `41665dbb96fe2d41161cacad25a390aefaeec1497818f9ec38921ab4e1c563fe` |
| `district_calendar_features.parquet` | 246,942 | 70 | 7,951,895 | `date, state, district` | 0 | `2025-03-01` to `2025-12-31` | `274dca9512e469e4e02487ad374c5e76ee3d821850d1330dfb5edc175c6ddda3` |

## 3. Data Types, Missingness & Feature Availability

- **Operational counts:** Stored as nullable `Int64` (`bio_age_5_17`, `bio_age_17_`, `total_bio`, `demo_age_5_17`, `demo_age_17_`, `total_demo`, `age_0_5`, `age_5_17`, `age_18_greater`, `total_enroll`, `total_operations`, `total_operations_all_sources`).
- **Observation indicators:** Stored as non-null `bool` (`biometric_observed`, `demographic_observed`, `enrolment_observed`, `all_sources_observed`, plus `any_source_observed` in calendar).
- **Null structure:**
  - `district_daily_features.parquet` has `47` nullable columns due to intentional `pd.NA` when a source is unobserved (`45,796` all-3-sources rows, `35,650` partial-source rows) and `NaN` in early-period shifted rolling windows or zero-denominator ratios.
  - `district_calendar_features.parquet` has `51` nullable columns (`81,446` observed rows + `165,496` unreported gap days preserved as `pd.NA`).
  - `district_summary_features.parquet` has `18` nullable columns corresponding to the `7` districts missing biometric, `2` missing demographic, and `13` missing enrolment, plus `std` undefined when observed days `< 2`.
- **Geographic coverage:** `36` canonical states/UTs, `807` canonical `(state, district)` pairs, `19,814` unique pincodes across `data/processed/aggregated/`.
- **Feature dictionary alignment:** Verified all fields in `reports/phase3_feature_dictionary.csv` and all 21 reconciliation rows in `reports/phase3_reconciliation_report.csv` (`all_grains_reconciled == True`).
- **Audit Conclusion:** All Phase 3 outputs are present, intact, and internally consistent. No Phase 3 rebuild is required.
