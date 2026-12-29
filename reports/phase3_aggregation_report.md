# Phase 3 Aggregation & Reconciliation Report

- **Generated (UTC):** `2026-12-29T13:15:24.252200+00:00`
- **Environment:** Python `3.13.1`, Pandas `2.3.3`, NumPy `2.6.0`, PyArrow `21.0.0`
- **Chunk/Batch Size:** `200,000` rows | **Runtime:** `156.86s` | **Peak Traced Memory:** `926.85 MB`

## 1. Key Collision Resolution Policy

Phase 2 retained post-standardisation key collisions sharing `(date, state, district, pincode)`. Empirical inspection confirmed that 100% of collision groups correspond to distinct raw geographic spellings (e.g., `Orissa` vs. `Odisha`, `Ananthapur` vs. `Ananthapuramu`, `Andaman & Nicobar Islands` vs. `Andaman and Nicobar Islands`) reporting additive operational sub-batches on the same day and pincode. Accordingly, Phase 3 sums operational counts at `(date, state, district, pincode)` before aggregating upward to `(date, state, district)`, `(date, state)`, and `(date)`.

| Category | Cleaned Input Rows | Collision Groups | Extra Collision Rows Summed | Pincode Daily Rows | District Daily Rows | State Daily Rows | National Daily Rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| biometric | 1,766,178 | 141,553 | 149,879 | 1,616,299 | 66,213 | 3,155 | 89 |
| demographic | 1,598,069 | 114,886 | 120,037 | 1,478,032 | 71,283 | 3,359 | 95 |
| enrolment | 983,047 | 45,894 | 46,846 | 936,201 | 57,449 | 2,918 | 92 |

## 2. Unified Feature Store Dimensions & Output Sizes

| Table | Rows | Columns | Parquet Size (bytes) |
|---|---:|---:|---:|
| `district_daily_features.parquet` | 81,446 | 69 | 7,542,009 |
| `state_daily_features.parquet` | 3,831 | 64 | 754,243 |
| `national_daily_features.parquet` | 115 | 64 | 68,761 |
| `district_summary_features.parquet` | 807 | 36 | 131,693 |
| `district_calendar_features.parquet` | 246,942 | 70 | 7,951,895 |

## 3. Source-to-Aggregate & Unified Reconciliation

| Scope | Metric | Source Total | Pincode Total | District Total | State Total | National Total | Reconciled |
|---|---|---:|---:|---:|---:|---:|---|
| category_biometric | `bio_age_5_17` | 33,456,638 | 33,456,638 | 33,456,638 | 33,456,638 | 33,456,638 | `True` |
| category_biometric | `bio_age_17_` | 34,804,384 | 34,804,384 | 34,804,384 | 34,804,384 | 34,804,384 | `True` |
| category_biometric | `total_bio` | 68,261,022 | 68,261,022 | 68,261,022 | 68,261,022 | 68,261,022 | `True` |
| category_demographic | `demo_age_5_17` | 3,597,736 | 3,597,736 | 3,597,736 | 3,597,736 | 3,597,736 | `True` |
| category_demographic | `demo_age_17_` | 32,999,794 | 32,999,794 | 32,999,794 | 32,999,794 | 32,999,794 | `True` |
| category_demographic | `total_demo` | 36,597,530 | 36,597,530 | 36,597,530 | 36,597,530 | 36,597,530 | `True` |
| category_enrolment | `age_0_5` | 3,474,373 | 3,474,373 | 3,474,373 | 3,474,373 | 3,474,373 | `True` |
| category_enrolment | `age_5_17` | 1,690,837 | 1,690,837 | 1,690,837 | 1,690,837 | 1,690,837 | `True` |
| category_enrolment | `age_18_greater` | 166,190 | 166,190 | 166,190 | 166,190 | 166,190 | `True` |
| category_enrolment | `total_enroll` | 5,331,400 | 5,331,400 | 5,331,400 | 5,331,400 | 5,331,400 | `True` |
| unified_feature_store | `bio_age_5_17` | 33,456,638 | 33,456,638 | 33,456,638 | 33,456,638 | 33,456,638 | `True` |
| unified_feature_store | `bio_age_17_` | 34,804,384 | 34,804,384 | 34,804,384 | 34,804,384 | 34,804,384 | `True` |
| unified_feature_store | `total_bio` | 68,261,022 | 68,261,022 | 68,261,022 | 68,261,022 | 68,261,022 | `True` |
| unified_feature_store | `demo_age_5_17` | 3,597,736 | 3,597,736 | 3,597,736 | 3,597,736 | 3,597,736 | `True` |
| unified_feature_store | `demo_age_17_` | 32,999,794 | 32,999,794 | 32,999,794 | 32,999,794 | 32,999,794 | `True` |
| unified_feature_store | `total_demo` | 36,597,530 | 36,597,530 | 36,597,530 | 36,597,530 | 36,597,530 | `True` |
| unified_feature_store | `age_0_5` | 3,474,373 | 3,474,373 | 3,474,373 | 3,474,373 | 3,474,373 | `True` |
| unified_feature_store | `age_5_17` | 1,690,837 | 1,690,837 | 1,690,837 | 1,690,837 | 1,690,837 | `True` |
| unified_feature_store | `age_18_greater` | 166,190 | 166,190 | 166,190 | 166,190 | 166,190 | `True` |
| unified_feature_store | `total_enroll` | 5,331,400 | 5,331,400 | 5,331,400 | 5,331,400 | 5,331,400 | `True` |
| unified_feature_store | `total_operations` | 110,189,952 | 110,189,952 | 110,189,952 | 110,189,952 | 110,189,952 | `True` |

## 4. Input SHA-256 Fingerprints

- `biometric_clean.parquet`: `123ac85a9b47683a7541009d5f9150501dc8cd3f576e8b5116426a670f78e706`
- `demographic_clean.parquet`: `35835a412b7e0b2c4c2ceaa3430a282adc90fb6c7099546000ec10a74f2213fc`
- `enrolment_clean.parquet`: `fad7d6431f160eab9e66ddabeedc2eac58285f0ec431e675b4bbb0781c15b7ff`