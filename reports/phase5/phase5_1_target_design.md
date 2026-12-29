# Phase 5.1 Forecast Target Design Report

- **Generated (UTC):** `2026-12-29T16:04:42.748547+00:00`
- **Schema Verification Note:** In `data/processed/feature_store/`, the three enrolment age-group columns are named `age_0_5`, `age_5_17`, and `age_18_greater` (mapped directly from `enrol_age_*` in Phase 5.1 design requirements).
- **Missingness Principle:** Unobserved reporting days (`NaN`) are strictly separated from observed zero counts (`value == 0`). Zero-percentages below are computed **only over observed reporting records**.

## 1. Candidate Target Evaluation (Sep–Dec 2025 Dense Window)

| Target | Category | Grain | Observed (`missing %`) | Zeros (`%`) | Mean | Median | CV | Skewness | Pairs `h=1` / `h=7` | Tier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `total_bio` | `biometric` | `national` | 84 (31.1%) | 0 (0.00%) | 306,253.9 | 336,028.0 | 0.44 | -0.94 | 76 / 63 | `tier1_primary` |
| `total_bio` | `biometric` | `state` | 2,975 (32.3%) | 0 (0.00%) | 8,647.2 | 3,046.0 | 1.58 | 2.83 | 2,696 / 2,193 | `tier1_primary` |
| `total_bio` | `biometric` | `district` | 62,400 (36.6%) | 0 (0.00%) | 412.3 | 256.0 | 1.25 | 3.12 | 55,994 / 44,681 | `tier1_primary` |
| `bio_age_5_17` | `biometric` | `national` | 84 (31.1%) | 0 (0.00%) | 158,198.9 | 166,713.0 | 0.47 | -0.55 | 76 / 63 | `tier2_secondary_age_split` |
| `bio_age_5_17` | `biometric` | `state` | 2,975 (32.3%) | 6 (0.20%) | 4,466.8 | 1,574.0 | 1.76 | 3.74 | 2,696 / 2,193 | `tier2_secondary_age_split` |
| `bio_age_5_17` | `biometric` | `district` | 62,400 (36.6%) | 1,638 (2.62%) | 213.0 | 120.0 | 1.40 | 4.14 | 55,994 / 44,681 | `tier2_secondary_age_split` |
| `bio_age_17_` | `biometric` | `national` | 84 (31.1%) | 0 (0.00%) | 148,054.9 | 165,896.0 | 0.43 | -1.12 | 76 / 63 | `tier2_secondary_age_split` |
| `bio_age_17_` | `biometric` | `state` | 2,975 (32.3%) | 25 (0.84%) | 4,180.4 | 1,290.0 | 1.58 | 3.23 | 2,696 / 2,193 | `tier2_secondary_age_split` |
| `bio_age_17_` | `biometric` | `district` | 62,400 (36.6%) | 1,163 (1.86%) | 199.3 | 121.0 | 1.34 | 3.96 | 55,994 / 44,681 | `tier2_secondary_age_split` |
| `total_demo` | `demographic` | `national` | 90 (26.2%) | 0 (0.00%) | 266,761.0 | 279,577.0 | 0.40 | -0.49 | 84 / 70 | `tier1_primary` |
| `total_demo` | `demographic` | `state` | 3,234 (26.4%) | 0 (0.00%) | 7,423.8 | 2,468.5 | 1.75 | 3.55 | 3,013 / 2,512 | `tier1_primary` |
| `total_demo` | `demographic` | `district` | 69,429 (29.5%) | 6 (0.01%) | 345.8 | 190.0 | 1.43 | 4.39 | 63,783 / 53,133 | `tier1_primary` |
| `demo_age_5_17` | `demographic` | `national` | 90 (26.2%) | 0 (0.00%) | 25,722.1 | 25,181.0 | 0.38 | -0.34 | 84 / 70 | `tier2_conditional_subgroup` |
| `demo_age_5_17` | `demographic` | `state` | 3,234 (26.4%) | 58 (1.79%) | 715.8 | 254.0 | 1.64 | 4.14 | 3,013 / 2,512 | `tier2_conditional_subgroup` |
| `demo_age_5_17` | `demographic` | `district` | 69,429 (29.5%) | 4,308 (6.20%) | 33.3 | 20.0 | 1.25 | 3.07 | 63,783 / 53,133 | `tier3_sparse_subgroup` |
| `demo_age_17_` | `demographic` | `national` | 90 (26.2%) | 0 (0.00%) | 241,038.9 | 254,629.5 | 0.40 | -0.47 | 84 / 70 | `tier2_secondary_age_split` |
| `demo_age_17_` | `demographic` | `state` | 3,234 (26.4%) | 2 (0.06%) | 6,707.9 | 2,201.0 | 1.80 | 3.74 | 3,013 / 2,512 | `tier2_secondary_age_split` |
| `demo_age_17_` | `demographic` | `district` | 69,429 (29.5%) | 168 (0.24%) | 312.5 | 167.0 | 1.49 | 4.77 | 63,783 / 53,133 | `tier2_secondary_age_split` |
| `total_enroll` | `enrolment` | `national` | 79 (35.2%) | 0 (0.00%) | 51,155.8 | 49,376.0 | 0.59 | 0.48 | 72 / 58 | `tier2_conditional_dec_gap` |
| `total_enroll` | `enrolment` | `state` | 2,770 (36.9%) | 0 (0.00%) | 1,459.0 | 446.0 | 1.67 | 3.29 | 2,468 / 1,988 | `tier2_conditional_dec_gap` |
| `total_enroll` | `enrolment` | `district` | 56,330 (42.8%) | 0 (0.00%) | 71.7 | 42.0 | 1.25 | 3.11 | 48,086 / 38,336 | `tier2_conditional_dec_gap` |
| `age_0_5` | `enrolment` | `national` | 79 (35.2%) | 0 (0.00%) | 35,635.8 | 35,468.0 | 0.61 | 0.68 | 72 / 58 | `tier2_conditional_subgroup` |
| `age_0_5` | `enrolment` | `state` | 2,770 (36.9%) | 25 (0.90%) | 1,016.3 | 330.5 | 1.55 | 2.72 | 2,468 / 1,988 | `tier2_conditional_subgroup` |
| `age_0_5` | `enrolment` | `district` | 56,330 (42.8%) | 1,790 (3.18%) | 50.0 | 30.0 | 1.28 | 3.71 | 48,086 / 38,336 | `tier3_sparse_subgroup` |
| `age_5_17` | `enrolment` | `national` | 79 (35.2%) | 0 (0.00%) | 14,648.1 | 13,592.0 | 0.67 | 1.18 | 72 / 58 | `tier2_conditional_subgroup` |
| `age_5_17` | `enrolment` | `state` | 2,770 (36.9%) | 243 (8.77%) | 417.8 | 75.0 | 2.48 | 5.57 | 2,468 / 1,988 | `tier2_conditional_subgroup` |
| `age_5_17` | `enrolment` | `district` | 56,330 (42.8%) | 8,272 (14.68%) | 20.5 | 7.0 | 1.76 | 4.28 | 48,086 / 38,336 | `tier3_sparse_subgroup` |
| `age_18_greater` | `enrolment` | `national` | 79 (35.2%) | 1 (1.27%) | 871.9 | 795.0 | 0.97 | 2.62 | 72 / 58 | `tier2_conditional_subgroup` |
| `age_18_greater` | `enrolment` | `state` | 2,770 (36.9%) | 918 (33.14%) | 24.9 | 3.0 | 3.41 | 21.08 | 2,468 / 1,988 | `tier2_conditional_subgroup` |
| `age_18_greater` | `enrolment` | `district` | 56,330 (42.8%) | 41,662 (73.96%) | 1.2 | 0.0 | 6.19 | 41.15 | 48,086 / 38,336 | `not_recommended_zero_inflated` |
| `total_operations` | `composite_derived` | `national` | 101 (17.2%) | 0 (0.00%) | 532,426.9 | 632,291.0 | 0.53 | -0.66 | 94 / 81 | `not_recommended_primary_coverage_confounded` |
| `total_operations` | `composite_derived` | `state` | 3,607 (17.9%) | 0 (0.00%) | 14,908.5 | 3,913.0 | 1.66 | 2.94 | 3,340 / 2,885 | `not_recommended_primary_coverage_confounded` |
| `total_operations` | `composite_derived` | `district` | 77,513 (21.3%) | 1 (0.00%) | 693.8 | 390.0 | 1.30 | 3.03 | 70,846 / 61,293 | `not_recommended_primary_coverage_confounded` |

## 2. Target Selection Rationale

- **Tier 1 Primary Targets (`total_bio`, `total_demo`):** Near-zero zero inflation (`0.00%`–`0.01%` at district grain), highest temporal continuity (`84` bio and `90` demo national days; `629` and `741` districts with `>= 80` days), and strong December test availability (`26–28/31` days).
- **Tier 2 Secondary / Conditional Targets:** `bio_age_5_17`, `bio_age_17_`, and `demo_age_17_` track well alongside parent totals (`0.2%–2.6%` district zeros). `total_enroll` has `0.00%` zeros but `0` districts reach `>= 80` Sep–Dec days (`725` fall in `60–79`) and `20/31` December days are missing (`11` observed Dec days), so it must only be evaluated under missing-aware rolling origins and clearly flagged.
- **Not Recommended as Primary Targets:**
  - **`total_operations`:** Derived as `coalesce(bio, 0) + coalesce(demo, 0) + coalesce(enroll, 0)` when any source is observed. During `Sep 21–30` (`bio`/`demo` absent) or `Dec 1–20` (`enroll` absent), `total_operations` drops mechanically due to missing exports rather than real demand.
  - **`age_18_greater` (district level):** `73.96%` observed district-days equal `0` (median `0.0`, skew `41.15`). Standard continuous regression (MAE/RMSE) is inappropriate at district scale.
