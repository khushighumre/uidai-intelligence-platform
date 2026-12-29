# Phase 4 Exploratory Data Analysis (EDA) Report

- **Generated (UTC):** `2026-12-29T13:31:45.241136+00:00`
- **National Observation Scope:** `115` union reporting dates (`2025-03-01` to `2025-12-31`); `36` states/UTs; `807` canonical state-district pairs.

## 1. National Operational Totals & Category Contribution

> **Terminology Note:** Counts measure **operational transaction events**, not deduplicated unique individuals.

| Category | Reporting Dates | Cumulative Operational Events | Share of Total Operations |
|---|---:|---:|---:|
| Biometric updates (`total_bio`) | 89 | 68,261,022 | 61.95% |
| Demographic updates (`total_demo`) | 95 | 36,597,530 | 33.21% |
| New enrolments (`total_enroll`) | 92 | 5,331,400 | 4.84% |
| **Total operational events (`total_operations`)** | **115** | **110,189,952** | **100.00%** |

## 2. Category-Specific Age Composition

- **Biometric updates:** ages 5–17 = `49.01%`, ages >17 = `50.99%`
- **Demographic updates:** ages 5–17 = `9.83%`, ages >17 = `90.17%`
- **New enrolments:** ages 0–5 = `65.17%`, ages 5–17 = `31.71%`, ages >=18 = `3.12%`

## 3. Top 10 States by Metric (Separate Rankings, Unadjusted for Population)

| Rank (Total Ops) | State | Total Ops | Total Bio (Rank) | Total Demo (Rank) | Total Enroll (Rank) | Observed Days |
|---:|---|---:|---|---|---|---:|
| 1 | Uttar Pradesh | 16,830,225 | 9,367,083 (#1) | 6,460,511 (#1) | 1,002,631 (#1) | 111 |
| 2 | Maharashtra | 13,209,047 | 9,020,710 (#2) | 3,824,891 (#2) | 363,446 (#5) | 110 |
| 3 | Bihar | 9,011,563 | 4,778,966 (#4) | 3,638,844 (#3) | 593,753 (#2) | 111 |
| 4 | Madhya Pradesh | 8,412,263 | 5,819,736 (#3) | 2,104,635 (#5) | 487,892 (#3) | 110 |
| 5 | Tamil Nadu | 6,474,456 | 4,572,152 (#5) | 1,686,594 (#7) | 215,710 (#10) | 107 |
| 6 | Rajasthan | 6,327,484 | 3,927,997 (#6) | 2,058,896 (#6) | 340,591 (#6) | 107 |
| 7 | West Bengal | 5,695,789 | 2,482,192 (#11) | 2,844,348 (#4) | 369,249 (#4) | 107 |
| 8 | Andhra Pradesh | 5,377,191 | 3,610,776 (#7) | 1,642,142 (#8) | 124,273 (#13) | 107 |
| 9 | Gujarat | 4,781,045 | 3,147,888 (#8) | 1,358,115 (#10) | 275,042 (#7) | 108 |
| 10 | Chhattisgarh | 4,080,253 | 2,559,111 (#10) | 1,421,369 (#9) | 99,773 (#16) | 107 |

## 4. Distribution Diagnostics Summary

| Grain | Metric | N | Mean | Median | IQR | Skewness | Kurtosis | Zero % | Shape |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| national_daily | `total_bio` | 89 | 766,977.8 | 336,524.0 | 159,221.0 | 3.94 | 14.13 | 0.00% | `highly_right_skewed` |
| national_daily | `total_demo` | 95 | 385,237.2 | 287,884.0 | 145,334.5 | 8.92 | 83.75 | 0.00% | `highly_right_skewed` |
| national_daily | `total_enroll` | 92 | 57,950.0 | 48,309.0 | 41,585.0 | 5.22 | 36.70 | 0.00% | `highly_right_skewed` |
| national_daily | `total_operations` | 115 | 958,173.5 | 628,793.0 | 523,311.5 | 4.96 | 25.59 | 0.00% | `highly_right_skewed` |
| state_daily | `total_bio` | 3,155 | 21,635.8 | 3,690.0 | 12,345.0 | 8.82 | 93.07 | 0.00% | `highly_right_skewed` |
| state_daily | `total_demo` | 3,359 | 10,895.4 | 2,787.0 | 9,633.0 | 21.13 | 640.41 | 0.00% | `highly_right_skewed` |
| state_daily | `total_enroll` | 2,918 | 1,827.1 | 472.0 | 1,901.0 | 14.31 | 345.52 | 0.00% | `highly_right_skewed` |
| state_daily | `total_operations` | 3,831 | 28,762.7 | 4,479.0 | 20,839.0 | 10.92 | 165.56 | 0.00% | `highly_right_skewed` |
| district_daily_observed | `total_bio` | 66,213 | 1,030.9 | 282.0 | 586.0 | 8.03 | 87.32 | 0.00% | `highly_right_skewed` |
| district_daily_observed | `total_demo` | 71,283 | 513.4 | 198.0 | 401.0 | 14.08 | 264.18 | 0.01% | `highly_right_skewed` |
| district_daily_observed | `total_enroll` | 57,449 | 92.8 | 43.0 | 88.0 | 17.80 | 461.22 | 0.00% | `highly_right_skewed` |
| district_daily_observed | `total_operations` | 81,446 | 1,352.9 | 425.0 | 980.0 | 9.39 | 121.58 | 0.00% | `highly_right_skewed` |
| district_summary | `total_bio_sum` | 800 | 85,326.3 | 69,588.5 | 104,684.5 | 1.80 | 5.70 | 0.00% | `moderately_right_skewed` |
| district_summary | `total_demo_sum` | 805 | 45,462.8 | 32,003.0 | 49,536.0 | 2.02 | 5.97 | 0.00% | `highly_right_skewed` |
| district_summary | `total_enroll_sum` | 794 | 6,714.6 | 4,670.0 | 7,473.2 | 2.07 | 5.60 | 0.00% | `highly_right_skewed` |
| district_summary | `total_operations_sum` | 807 | 136,542.7 | 106,536.0 | 166,594.5 | 1.73 | 5.07 | 0.00% | `moderately_right_skewed` |