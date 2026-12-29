# Phase 4 Descriptive Outlier & Unusual-Pattern Analysis

- **Generated (UTC):** `2026-12-29T15:48:15.790953+00:00`
- **Comparable Cohort (`>= 20` observed reporting days in Sep–Dec 2025):** `796` districts
- **Total Method-Metric Outlier Records (`IQR_1.5x` + `MAD_modified_z_gt_3.5`):** `540`
- **Daily Demographic Spikes (`total_demo >= 10,000` on a district-day):** `401` district-days

> **Interpretation Rule:** Flagged rows represent statistically unusual observations relative to their reference distribution—not confirmed errors, fraud, or operational failures. `Outlier Detection Flags` identifies which statistical rules triggered (`IQR_1.5x`, `MAD_modified_z_gt_3.5`); `Data-Quality Flags` indicates Phase 2/3 metadata notes (e.g., multi-state pincodes or missing sources).

## 1. Outlier Counts by Category, Metric & Detection Method

| Category | Metric | Reference Distribution | Method | Flagged Districts |
|---|---|---|---|---:|
| `all_operations` | `sep_dec_ops_mean` | `sep_dec_ge20_days_districts` | `IQR_1.5x` | 28 |
| `all_operations` | `sep_dec_ops_mean` | `sep_dec_ge20_days_districts` | `MAD_modified_z_gt_3.5` | 17 |
| `biometric` | `sep_dec_bio_mean` | `sep_dec_ge20_days_districts` | `IQR_1.5x` | 22 |
| `biometric` | `sep_dec_bio_mean` | `sep_dec_ge20_days_districts` | `MAD_modified_z_gt_3.5` | 16 |
| `biometric` | `total_bio_sum` | `all_observed_districts_cumulative` | `IQR_1.5x` | 20 |
| `biometric` | `total_bio_sum` | `all_observed_districts_cumulative` | `MAD_modified_z_gt_3.5` | 12 |
| `biometric_vs_enrolment` | `sep_dec_bio_to_enroll_median` | `sep_dec_ge20_days_districts` | `IQR_1.5x` | 45 |
| `biometric_vs_enrolment` | `sep_dec_bio_to_enroll_median` | `sep_dec_ge20_days_districts` | `MAD_modified_z_gt_3.5` | 36 |
| `demographic` | `sep_dec_demo_mean` | `sep_dec_ge20_days_districts` | `IQR_1.5x` | 49 |
| `demographic` | `sep_dec_demo_mean` | `sep_dec_ge20_days_districts` | `MAD_modified_z_gt_3.5` | 48 |
| `demographic` | `total_demo_sum` | `all_observed_districts_cumulative` | `IQR_1.5x` | 44 |
| `demographic` | `total_demo_sum` | `all_observed_districts_cumulative` | `MAD_modified_z_gt_3.5` | 27 |
| `demographic_vs_enrolment` | `sep_dec_demo_to_enroll_median` | `sep_dec_ge20_days_districts` | `IQR_1.5x` | 34 |
| `demographic_vs_enrolment` | `sep_dec_demo_to_enroll_median` | `sep_dec_ge20_days_districts` | `MAD_modified_z_gt_3.5` | 24 |
| `enrolment` | `sep_dec_enroll_mean` | `sep_dec_ge20_days_districts` | `IQR_1.5x` | 25 |
| `enrolment` | `sep_dec_enroll_mean` | `sep_dec_ge20_days_districts` | `MAD_modified_z_gt_3.5` | 11 |
| `enrolment` | `total_enroll_sum` | `all_observed_districts_cumulative` | `IQR_1.5x` | 45 |
| `enrolment` | `total_enroll_sum` | `all_observed_districts_cumulative` | `MAD_modified_z_gt_3.5` | 37 |

## 2. Top Sample Extreme Values (Sep–Dec Comparable Cohort, `MAD_modified_z_gt_3.5`)

| State | District | Category | Metric | Observed Value | Reference Median | MAD Threshold | Direction | Coverage (Days) | Outlier Detection Flags | Data-Quality Flags |
|---|---|---|---|---:|---:|---:|---|---:|---|---|
| Maharashtra | Pune | `all_operations` | `sep_dec_ops_mean` | 4,940.58 | 508.00 | 2,391.44 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Thane | `all_operations` | `sep_dec_ops_mean` | 4,824.99 | 508.00 | 2,391.44 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Nashik | `all_operations` | `sep_dec_ops_mean` | 4,233.79 | 508.00 | 2,391.44 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Ahilyanagar | `all_operations` | `sep_dec_ops_mean` | 3,562.04 | 508.00 | 2,391.44 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| West Bengal | South 24 Parganas | `all_operations` | `sep_dec_ops_mean` | 3,511.26 | 508.00 | 2,391.44 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Karnataka | Bengaluru | `all_operations` | `sep_dec_ops_mean` | 3,234.44 | 508.00 | 2,391.44 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Solapur | `all_operations` | `sep_dec_ops_mean` | 3,215.87 | 508.00 | 2,391.44 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Nashik | `biometric` | `sep_dec_bio_mean` | 3,156.51 | 312.63 | 1,444.67 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Nanded | `all_operations` | `sep_dec_ops_mean` | 3,150.75 | 508.00 | 2,391.44 | `upper` | 100 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Thane | `biometric` | `sep_dec_bio_mean` | 3,100.47 | 312.63 | 1,444.67 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Pune | `biometric` | `sep_dec_bio_mean` | 3,010.30 | 312.63 | 1,444.67 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Yavatmal | `all_operations` | `sep_dec_ops_mean` | 2,950.91 | 508.00 | 2,391.44 | `upper` | 100 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| West Bengal | North 24 Parganas | `all_operations` | `sep_dec_ops_mean` | 2,923.87 | 508.00 | 2,391.44 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| West Bengal | Murshidabad | `all_operations` | `sep_dec_ops_mean` | 2,879.48 | 508.00 | 2,391.44 | `upper` | 100 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |
| Maharashtra | Jalgaon | `all_operations` | `sep_dec_ops_mean` | 2,797.41 | 508.00 | 2,391.44 | `upper` | 101 | `IQR_1.5x|MAD_modified_z_gt_3.5` | `none` |