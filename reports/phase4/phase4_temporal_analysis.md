# Phase 4 Temporal & Reporting-Cadence Analysis

- **Generated (UTC):** `2026-12-29T13:31:45.241136+00:00`
- **August 2025 Status:** Explicitly verified `0` observed reporting dates across biometric, demographic, and enrolment datasets.

## 1. Monthly Reporting Coverage

| Month | Calendar Days | Union Reporting Dates | Bio Dates | Demo Dates | Enroll Dates | Coverage % | Regime | Total Operations (NA if 0 Dates) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| 2025-03 | 31 | 10 | 1 | 1 | 9 | 32.3% | `sparse_monthly_snapshot` | 16,528,956 |
| 2025-04 | 30 | 1 | 1 | 1 | 1 | 3.3% | `sparse_monthly_snapshot` | 9,806,399 |
| 2025-05 | 31 | 1 | 1 | 1 | 1 | 3.2% | `sparse_monthly_snapshot` | 9,003,340 |
| 2025-06 | 30 | 1 | 1 | 1 | 1 | 3.3% | `sparse_monthly_snapshot` | 9,155,967 |
| 2025-07 | 31 | 1 | 1 | 1 | 1 | 3.2% | `sparse_monthly_snapshot` | 11,920,169 |
| 2025-08 | 31 | 0 | 0 | 0 | 0 | 0.0% | `no_reporting` | NA (unreported) |
| 2025-09 | 30 | 30 | 20 | 20 | 30 | 100.0% | `dense_near_daily` | 13,962,617 |
| 2025-10 | 31 | 18 | 18 | 18 | 18 | 58.1% | `dense_near_daily` | 8,846,616 |
| 2025-11 | 30 | 24 | 20 | 24 | 20 | 80.0% | `dense_near_daily` | 14,907,662 |
| 2025-12 | 31 | 29 | 26 | 28 | 11 | 93.5% | `dense_near_daily` | 16,058,226 |

## 2. Sparse (Mar–Jul) vs. Dense (Sep–Dec) Reporting Regimes

| Regime | Union Observed Dates | Total Bio | Total Demo | Total Enroll | Total Ops | Median Daily Ops | Mean Daily Ops |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_sep_dec` | 101 | 25,725,324 | 24,008,492 | 4,041,305 | 53,775,121 | 632,291.0 | 532,426.9 |
| `sparse_mar_jul` | 14 | 42,535,698 | 12,589,038 | 1,290,095 | 56,414,831 | 3,253.0 | 4,029,630.8 |

## 3. Weekday Patterns Within Dense Sep–Dec 2025 Period Only

> **Disclosure:** March–July sparse monthly snapshots are excluded from weekday comparisons to prevent snapshot-date artifact bias.

| Day | Weekend | Observed Dates | Median Daily Ops | Mean Daily Ops | Median Bio | Median Demo | Median Enroll |
|---|---|---:|---:|---:|---:|---:|---:|
| Monday | `False` | 16 | 631,011.0 | 537,568.0 | 322,568.5 | 277,176.5 | 56,878.0 |
| Tuesday | `False` | 15 | 677,757.0 | 579,363.5 | 400,860.0 | 332,289.0 | 48,135.0 |
| Wednesday | `False` | 15 | 632,291.0 | 509,069.1 | 319,586.0 | 287,884.0 | 56,991.0 |
| Thursday | `False` | 14 | 704,697.0 | 580,877.6 | 378,625.0 | 326,336.0 | 50,848.0 |
| Friday | `False` | 14 | 694,244.0 | 630,759.6 | 375,767.5 | 321,446.0 | 48,176.0 |
| Saturday | `True` | 14 | 610,216.0 | 554,780.4 | 346,029.0 | 261,882.0 | 49,915.0 |
| Sunday | `True` | 13 | 356,159.0 | 316,746.2 | 210,859.5 | 136,336.0 | 28,683.0 |

## 4. Category Reporting Gaps

- **Biometric:** {'observed_dates': 89, 'missing_calendar_dates': 217, 'gap_count': 13, 'max_consecutive_missing_days': 61, 'august_2025_observed_dates': 0}
- **Demographic:** {'observed_dates': 95, 'missing_calendar_dates': 211, 'gap_count': 11, 'max_consecutive_missing_days': 61, 'august_2025_observed_dates': 0}
- **Enrolment:** {'observed_dates': 92, 'missing_calendar_dates': 214, 'gap_count': 17, 'max_consecutive_missing_days': 61, 'august_2025_observed_dates': 0}