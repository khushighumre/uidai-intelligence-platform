# Phase 2 Cleaning & Standardisation Report — UIDAI Intelligence Platform

- **Generated (UTC):** `2026-12-29T12:37:03.888071+00:00`

## 1. Before / After Row Reconciliation

| Category | Original Rows | Exact Duplicates Removed | Quarantined Rows | Cleaned Rows Retained | Accounted Total | Equation Balanced |
|---|---:|---:|---:|---:|---:|---|
| biometric | 1,861,108 | 94,896 | 34 | 1,766,178 | 1,861,108 | `True` |
| demographic | 2,071,700 | 473,601 | 30 | 1,598,069 | 2,071,700 | `True` |
| enrolment | 1,006,029 | 22,957 | 25 | 983,047 | 1,006,029 | `True` |
| **Total** | **4,938,837** | **591,454** | **89** | **4,347,294** | **4,938,837** | **`True`** |

## 2. Exact Duplicate Removal & Post-Standardisation Key Collisions

| Category | Within-File Dups | Cross-File Dups | Total Exact Dups Removed | Post-Standardisation Key Collisions `(date, state, district, pincode)` |
|---|---:|---:|---:|---:|
| biometric | 93,431 | 1,465 | 94,896 | 149,879 |
| demographic | 109,036 | 364,565 | 473,601 | 120,037 |
| enrolment | 21,840 | 1,117 | 22,957 | 46,846 |

> **Note on Key Collisions:** Post-standardisation key collisions arise when two previously distinct raw geographic variants (e.g., `Orissa` vs. `Odisha` or `Bangalore` vs. `Bengaluru`) on the same date and pincode map to the same canonical `(date, state, district, pincode)` key with differing counts. Per Phase 2 policy, these records are **not** silently dropped; they are preserved for explicit aggregation decisions in Phase 3.

## 3. Quarantine Breakdown by Reason

| Category | Quarantine Reason | Triggering Rule | Rows |
|---|---|---|---:|
| biometric | `cross_state_district_mismatch` | `cross_state_district_mismatch` | 31 |
| biometric | `invalid_district_placeholder_question_mark` | `district_question_mark` | 1 |
| biometric | `unresolved_pincode_state_conflict` | `non_adjacent_pincode_state_conflict` | 2 |
| demographic | `cross_state_district_mismatch` | `cross_state_district_mismatch` | 21 |
| demographic | `placeholder_geography_100000` | `placeholder_geography_100000|placeholder_pincode_100000` | 2 |
| demographic | `unmapped_or_non_state_label` | `unmapped_or_non_state_label` | 7 |
| enrolment | `cross_state_district_mismatch` | `cross_state_district_mismatch` | 4 |
| enrolment | `placeholder_geography_100000` | `placeholder_geography_100000|placeholder_pincode_100000` | 21 |

## 4. Geographic & Pincode Standardisation Summary

| Category | Unique Raw States -> Clean States | Unique Raw Districts -> Clean Districts | Multi-State Pincodes Retained (Border/Split) | Non-Adjacent Pincode Conflicts Quarantined | Extreme Count Rows Flagged (`>=10,000`) |
|---|---:|---:|---:|---:|---:|
| biometric | 57 -> 36 | 973 -> 784 | 698 | 2 | 0 |
| demographic | 65 -> 36 | 982 -> 789 | 694 | 0 | 14 |
| enrolment | 55 -> 36 | 984 -> 778 | 638 | 0 | 0 |

### Non-Adjacent Pincode-State Conflicts Detected (1 pincode-category occurrences)

- `biometric` pincode `431010`: `Maharashtra:31; Bihar:2` -> quarantined state(s): `Bihar`

## 5. Verification Checks

| Category | Zero Duplicates Remaining | Valid Parsed Dates | Non-Negative Operational Counts | Parquet Reopenable |
|---|---|---|---|---|
| biometric | `True` | `True` | `True` | `True` |
| demographic | `True` | `True` | `True` | `True` |
| enrolment | `True` | `True` | `True` | `True` |
