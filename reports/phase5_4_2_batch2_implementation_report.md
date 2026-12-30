# Phase 5.4.2 Batch 2 — ML Validation & Controlled Selection Report

- **Generated (UTC):** `2026-12-29T20:16:52.729632+00:00`
- **Scope:** Controlled validation training & model selection ONLY across `8` approved `(grain x target x horizon)` combinations (`total_bio`, `total_demo`; `h=1`, `h=7`; `district`, `state`). **December 2025 test set (`>= 2025-12-01`) was NEVER accessed or evaluated.**
- **Chronological Validation Protocol:** Expanding-window training via `get_expanding_training_mask` across cutoffs `2025-11-09, 2025-11-16, 2025-11-23` (`h=7` `Nov 24-29` validation origins purged via `get_validation_eval_mask`).
- **Runtime:** `616.86s` | **Max Process RSS:** `298.68 MB` | **XGBoost Included:** `True`
- **Frozen Validation Selection Manifest SHA-256:** `5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b`

## 1. Selected ML Models vs. Phase 5.3.2 Frozen Validation Baselines

| Grain | Target | H | Selected ML Config | ML Val WAPE (%) | ML Val MAE | ML Val RMSE | ML Bias | Phase 5.3.2 Baseline Winner | Baseline Val WAPE (%) | WAPE Delta (pp) | Beats Baseline (Val)? |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| `district` | `total_bio` | `h=1` | **`xgb_hist__l2_d4`** | 35.65% | 159.31 | 267.92 | -60.94 | `expanding_mean` | 37.48% | -1.82 pp | `True` |
| `state` | `total_bio` | `h=1` | **`random_forest__d10`** | 33.91% | 3,182.04 | 6,408.55 | -83.46 | `dow_median` | 33.30% | +0.61 pp | `False` |
| `district` | `total_bio` | `h=7` | **`xgb_hist__l2_d4`** | 39.72% | 193.58 | 333.40 | +21.50 | `dow_median` | 38.83% | +0.89 pp | `False` |
| `state` | `total_bio` | `h=7` | **`hist_gbr__l2_d6`** | 37.55% | 3,842.04 | 7,028.17 | -546.40 | `dow_median` | 34.01% | +3.54 pp | `False` |
| `district` | `total_demo` | `h=1` | **`random_forest__d10`** | 40.28% | 151.80 | 331.18 | +17.37 | `expanding_mean` | 47.16% | -6.88 pp | `True` |
| `state` | `total_demo` | `h=1` | **`xgb_hist__l2_d4`** | 36.25% | 2,859.13 | 7,306.38 | +38.70 | `expanding_mean` | 41.86% | -5.61 pp | `True` |
| `district` | `total_demo` | `h=7` | **`xgb_hist__l1_d4`** | 48.08% | 183.13 | 389.99 | -32.02 | `expanding_mean` | 46.82% | +1.27 pp | `False` |
| `state` | `total_demo` | `h=7` | **`random_forest__d14`** | 46.91% | 3,735.56 | 8,714.91 | +555.33 | `expanding_mean` | 41.28% | +5.63 pp | `False` |

## 2. All Candidate Models Ranked by Combination (Validation Only)

| Grain | Target | H | Rank | Config ID | Family | Val Rows | Val WAPE (%) | Val MAE | Val RMSE | Fit Sec (Total) |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| `district` | `total_bio` | `h=1` | 1 | `xgb_hist__l2_d4` | `xgb_hist` | 7,557 | 35.65% | 159.31 | 267.92 | 1.57s |
| `district` | `total_bio` | `h=1` | 2 | `xgb_hist__l1_d4` | `xgb_hist` | 7,557 | 35.83% | 160.11 | 276.10 | 3.50s |
| `district` | `total_bio` | `h=1` | 3 | `hist_gbr__l1_d6` | `hist_gbr` | 7,557 | 35.94% | 160.58 | 275.01 | 28.73s |
| `district` | `total_bio` | `h=1` | 4 | `hist_gbr__l2_d4` | `hist_gbr` | 7,557 | 36.41% | 162.68 | 281.71 | 11.19s |
| `district` | `total_bio` | `h=1` | 5 | `random_forest__d14` | `random_forest` | 7,557 | 36.61% | 163.60 | 280.32 | 25.23s |
| `district` | `total_bio` | `h=1` | 6 | `random_forest__d10` | `random_forest` | 7,557 | 36.66% | 163.82 | 281.90 | 26.12s |
| `district` | `total_bio` | `h=1` | 7 | `hist_gbr__l1_d4` | `hist_gbr` | 7,557 | 37.11% | 165.82 | 287.80 | 18.89s |
| `district` | `total_bio` | `h=1` | 8 | `hist_gbr__l2_d6` | `hist_gbr` | 7,557 | 37.48% | 167.46 | 297.44 | 13.48s |
| `district` | `total_bio` | `h=1` | 9 | `ridge_raw__a10` | `ridge_raw` | 7,557 | 50.33% | 224.89 | 323.51 | 1.06s |
| `district` | `total_bio` | `h=1` | 10 | `ridge_log1p__a10` | `ridge_log1p` | 7,557 | 176.95% | 790.66 | 9,066.27 | 0.90s |
| `district` | `total_bio` | `h=1` | 11 | `ridge_log1p__a100` | `ridge_log1p` | 7,557 | 177.57% | 793.41 | 9,088.36 | 0.82s |
| `district` | `total_bio` | `h=1` | 12 | `ridge_log1p__a1` | `ridge_log1p` | 7,557 | 177.98% | 795.27 | 9,138.45 | 0.96s |
| `state` | `total_bio` | `h=1` | 1 | `random_forest__d10` | `random_forest` | 360 | 33.91% | 3,182.04 | 6,408.55 | 4.72s |
| `state` | `total_bio` | `h=1` | 2 | `xgb_hist__l1_d4` | `xgb_hist` | 360 | 34.07% | 3,196.81 | 6,061.51 | 1.83s |
| `state` | `total_bio` | `h=1` | 3 | `random_forest__d14` | `random_forest` | 360 | 34.58% | 3,245.11 | 6,466.93 | 6.71s |
| `state` | `total_bio` | `h=1` | 4 | `xgb_hist__l2_d4` | `xgb_hist` | 360 | 35.03% | 3,287.09 | 6,307.11 | 2.67s |
| `state` | `total_bio` | `h=1` | 5 | `hist_gbr__l1_d6` | `hist_gbr` | 360 | 36.30% | 3,406.59 | 6,699.42 | 1.99s |
| `state` | `total_bio` | `h=1` | 6 | `hist_gbr__l2_d4` | `hist_gbr` | 360 | 36.90% | 3,462.88 | 6,788.38 | 1.23s |
| `state` | `total_bio` | `h=1` | 7 | `hist_gbr__l2_d6` | `hist_gbr` | 360 | 37.12% | 3,482.91 | 6,931.64 | 1.36s |
| `state` | `total_bio` | `h=1` | 8 | `hist_gbr__l1_d4` | `hist_gbr` | 360 | 38.76% | 3,637.28 | 7,097.01 | 3.51s |
| `state` | `total_bio` | `h=1` | 9 | `ridge_raw__a10` | `ridge_raw` | 360 | 39.66% | 3,721.50 | 6,281.72 | 0.36s |
| `state` | `total_bio` | `h=1` | 10 | `ridge_log1p__a1` | `ridge_log1p` | 360 | 57.59% | 5,403.91 | 14,546.29 | 0.30s |
| `state` | `total_bio` | `h=1` | 11 | `ridge_log1p__a10` | `ridge_log1p` | 360 | 159.18% | 14,935.83 | 75,155.21 | 0.39s |
| `state` | `total_bio` | `h=1` | 12 | `ridge_log1p__a100` | `ridge_log1p` | 360 | 367.69% | 34,501.67 | 189,447.32 | 0.39s |
| `district` | `total_bio` | `h=7` | 1 | `xgb_hist__l2_d4` | `xgb_hist` | 3,022 | 39.72% | 193.58 | 333.40 | 1.91s |
| `district` | `total_bio` | `h=7` | 2 | `random_forest__d10` | `random_forest` | 3,022 | 40.13% | 195.58 | 336.36 | 7.73s |
| `district` | `total_bio` | `h=7` | 3 | `hist_gbr__l1_d4` | `hist_gbr` | 3,022 | 40.85% | 199.11 | 335.73 | 6.01s |
| `district` | `total_bio` | `h=7` | 4 | `random_forest__d14` | `random_forest` | 3,022 | 41.06% | 200.11 | 342.14 | 8.62s |
| `district` | `total_bio` | `h=7` | 5 | `hist_gbr__l1_d6` | `hist_gbr` | 3,022 | 42.26% | 205.99 | 347.71 | 5.45s |
| `district` | `total_bio` | `h=7` | 6 | `hist_gbr__l2_d4` | `hist_gbr` | 3,022 | 42.32% | 206.28 | 368.87 | 2.48s |
| `district` | `total_bio` | `h=7` | 7 | `xgb_hist__l1_d4` | `xgb_hist` | 3,022 | 43.86% | 213.79 | 348.70 | 2.14s |
| `district` | `total_bio` | `h=7` | 8 | `hist_gbr__l2_d6` | `hist_gbr` | 3,022 | 43.91% | 214.02 | 374.44 | 2.99s |
| `district` | `total_bio` | `h=7` | 9 | `ridge_raw__a10` | `ridge_raw` | 3,022 | 44.22% | 215.55 | 362.96 | 0.27s |
| `district` | `total_bio` | `h=7` | 10 | `ridge_log1p__a100` | `ridge_log1p` | 3,022 | 467.29% | 2,277.59 | 16,700.37 | 0.15s |
| `district` | `total_bio` | `h=7` | 11 | `ridge_log1p__a10` | `ridge_log1p` | 3,022 | 749.28% | 3,652.00 | 36,791.64 | 0.17s |
| `district` | `total_bio` | `h=7` | 12 | `ridge_log1p__a1` | `ridge_log1p` | 3,022 | 945.88% | 4,610.21 | 53,760.03 | 0.18s |
| `state` | `total_bio` | `h=7` | 1 | `hist_gbr__l2_d6` | `hist_gbr` | 144 | 37.55% | 3,842.04 | 7,028.17 | 9.45s |
| `state` | `total_bio` | `h=7` | 2 | `random_forest__d10` | `random_forest` | 144 | 38.10% | 3,898.26 | 6,999.68 | 4.93s |
| `state` | `total_bio` | `h=7` | 3 | `xgb_hist__l1_d4` | `xgb_hist` | 144 | 38.48% | 3,937.40 | 7,405.66 | 1.57s |
| `state` | `total_bio` | `h=7` | 4 | `xgb_hist__l2_d4` | `xgb_hist` | 144 | 39.66% | 4,057.65 | 7,642.44 | 0.58s |
| `state` | `total_bio` | `h=7` | 5 | `random_forest__d14` | `random_forest` | 144 | 39.82% | 4,074.07 | 7,358.40 | 2.74s |
| `state` | `total_bio` | `h=7` | 6 | `hist_gbr__l1_d4` | `hist_gbr` | 144 | 40.76% | 4,169.95 | 7,788.10 | 2.57s |
| `state` | `total_bio` | `h=7` | 7 | `hist_gbr__l1_d6` | `hist_gbr` | 144 | 40.90% | 4,184.28 | 8,079.11 | 2.42s |
| `state` | `total_bio` | `h=7` | 8 | `hist_gbr__l2_d4` | `hist_gbr` | 144 | 41.50% | 4,245.97 | 7,270.15 | 1.52s |
| `state` | `total_bio` | `h=7` | 9 | `ridge_raw__a10` | `ridge_raw` | 144 | 45.36% | 4,641.11 | 8,013.88 | 0.19s |
| `state` | `total_bio` | `h=7` | 10 | `ridge_log1p__a100` | `ridge_log1p` | 144 | 1072.60% | 109,745.71 | 628,178.54 | 0.13s |
| `state` | `total_bio` | `h=7` | 11 | `ridge_log1p__a10` | `ridge_log1p` | 144 | 39104.38% | 4,001,043.16 | 21,566,486.25 | 0.15s |
| `state` | `total_bio` | `h=7` | 12 | `ridge_log1p__a1` | `ridge_log1p` | 144 | 872073.75% | 89,227,981.78 | 312,161,704.91 | 0.17s |
| `district` | `total_demo` | `h=1` | 1 | `random_forest__d10` | `random_forest` | 10,544 | 40.28% | 151.80 | 331.18 | 23.49s |
| `district` | `total_demo` | `h=1` | 2 | `random_forest__d14` | `random_forest` | 10,544 | 40.85% | 153.94 | 333.34 | 31.53s |
| `district` | `total_demo` | `h=1` | 3 | `hist_gbr__l1_d4` | `hist_gbr` | 10,544 | 41.17% | 155.14 | 357.44 | 12.02s |
| `district` | `total_demo` | `h=1` | 4 | `hist_gbr__l2_d4` | `hist_gbr` | 10,544 | 41.25% | 155.43 | 352.84 | 6.71s |
| `district` | `total_demo` | `h=1` | 5 | `xgb_hist__l1_d4` | `xgb_hist` | 10,544 | 41.29% | 155.58 | 353.96 | 7.35s |
| `district` | `total_demo` | `h=1` | 6 | `hist_gbr__l1_d6` | `hist_gbr` | 10,544 | 42.28% | 159.32 | 360.72 | 17.12s |
| `district` | `total_demo` | `h=1` | 7 | `xgb_hist__l2_d4` | `xgb_hist` | 10,544 | 42.53% | 160.26 | 356.26 | 5.89s |
| `district` | `total_demo` | `h=1` | 8 | `hist_gbr__l2_d6` | `hist_gbr` | 10,544 | 42.71% | 160.95 | 362.48 | 12.48s |
| `district` | `total_demo` | `h=1` | 9 | `ridge_raw__a10` | `ridge_raw` | 10,544 | 46.79% | 176.31 | 360.85 | 0.52s |
| `district` | `total_demo` | `h=1` | 10 | `ridge_log1p__a100` | `ridge_log1p` | 10,544 | 310.36% | 1,169.53 | 20,636.09 | 0.44s |
| `district` | `total_demo` | `h=1` | 11 | `ridge_log1p__a10` | `ridge_log1p` | 10,544 | 441.42% | 1,663.38 | 37,340.07 | 0.46s |
| `district` | `total_demo` | `h=1` | 12 | `ridge_log1p__a1` | `ridge_log1p` | 10,544 | 1123.65% | 4,234.21 | 156,271.53 | 0.49s |
| `state` | `total_demo` | `h=1` | 1 | `xgb_hist__l2_d4` | `xgb_hist` | 504 | 36.25% | 2,859.13 | 7,306.38 | 0.78s |
| `state` | `total_demo` | `h=1` | 2 | `random_forest__d10` | `random_forest` | 504 | 37.38% | 2,948.16 | 7,460.38 | 4.47s |
| `state` | `total_demo` | `h=1` | 3 | `ridge_raw__a10` | `ridge_raw` | 504 | 39.63% | 3,125.57 | 7,568.90 | 0.14s |
| `state` | `total_demo` | `h=1` | 4 | `random_forest__d14` | `random_forest` | 504 | 39.66% | 3,127.87 | 7,902.79 | 4.41s |
| `state` | `total_demo` | `h=1` | 5 | `hist_gbr__l1_d6` | `hist_gbr` | 504 | 41.96% | 3,309.34 | 8,202.51 | 3.04s |
| `state` | `total_demo` | `h=1` | 6 | `hist_gbr__l2_d6` | `hist_gbr` | 504 | 42.51% | 3,352.63 | 7,999.22 | 2.20s |
| `state` | `total_demo` | `h=1` | 7 | `hist_gbr__l1_d4` | `hist_gbr` | 504 | 44.45% | 3,505.83 | 8,733.53 | 3.23s |
| `state` | `total_demo` | `h=1` | 8 | `hist_gbr__l2_d4` | `hist_gbr` | 504 | 46.54% | 3,670.19 | 8,095.20 | 1.64s |
| `state` | `total_demo` | `h=1` | 9 | `xgb_hist__l1_d4` | `xgb_hist` | 504 | 52.43% | 4,135.33 | 8,361.00 | 0.90s |
| `state` | `total_demo` | `h=1` | 10 | `ridge_log1p__a1` | `ridge_log1p` | 504 | 60.78% | 4,793.92 | 15,757.17 | 0.13s |
| `state` | `total_demo` | `h=1` | 11 | `ridge_log1p__a10` | `ridge_log1p` | 504 | 114.06% | 8,995.46 | 38,414.18 | 0.21s |
| `state` | `total_demo` | `h=1` | 12 | `ridge_log1p__a100` | `ridge_log1p` | 504 | 399.70% | 31,523.37 | 194,411.56 | 0.21s |
| `district` | `total_demo` | `h=7` | 1 | `xgb_hist__l1_d4` | `xgb_hist` | 6,019 | 48.08% | 183.13 | 389.99 | 3.29s |
| `district` | `total_demo` | `h=7` | 2 | `random_forest__d10` | `random_forest` | 6,019 | 49.66% | 189.12 | 405.53 | 9.35s |
| `district` | `total_demo` | `h=7` | 3 | `random_forest__d14` | `random_forest` | 6,019 | 49.86% | 189.91 | 411.98 | 8.44s |
| `district` | `total_demo` | `h=7` | 4 | `hist_gbr__l1_d4` | `hist_gbr` | 6,019 | 50.40% | 191.95 | 402.26 | 12.24s |
| `district` | `total_demo` | `h=7` | 5 | `hist_gbr__l1_d6` | `hist_gbr` | 6,019 | 50.78% | 193.39 | 411.48 | 8.79s |
| `district` | `total_demo` | `h=7` | 6 | `xgb_hist__l2_d4` | `xgb_hist` | 6,019 | 51.25% | 195.21 | 421.19 | 2.29s |
| `district` | `total_demo` | `h=7` | 7 | `hist_gbr__l2_d6` | `hist_gbr` | 6,019 | 52.35% | 199.38 | 421.30 | 4.83s |
| `district` | `total_demo` | `h=7` | 8 | `hist_gbr__l2_d4` | `hist_gbr` | 6,019 | 52.42% | 199.65 | 427.90 | 2.90s |
| `district` | `total_demo` | `h=7` | 9 | `ridge_raw__a10` | `ridge_raw` | 6,019 | 96.83% | 368.80 | 596.03 | 0.65s |
| `district` | `total_demo` | `h=7` | 10 | `ridge_log1p__a100` | `ridge_log1p` | 6,019 | 21030.29% | 80,095.95 | 1,731,630.48 | 0.49s |
| `district` | `total_demo` | `h=7` | 11 | `ridge_log1p__a10` | `ridge_log1p` | 6,019 | 55110.39% | 209,893.41 | 4,353,304.89 | 0.44s |
| `district` | `total_demo` | `h=7` | 12 | `ridge_log1p__a1` | `ridge_log1p` | 6,019 | 137835.72% | 524,961.04 | 10,730,646.99 | 0.68s |
| `state` | `total_demo` | `h=7` | 1 | `random_forest__d14` | `random_forest` | 288 | 46.91% | 3,735.56 | 8,714.91 | 2.37s |
| `state` | `total_demo` | `h=7` | 2 | `random_forest__d10` | `random_forest` | 288 | 47.17% | 3,756.40 | 9,098.12 | 2.62s |
| `state` | `total_demo` | `h=7` | 3 | `xgb_hist__l1_d4` | `xgb_hist` | 288 | 48.01% | 3,823.50 | 9,057.82 | 1.22s |
| `state` | `total_demo` | `h=7` | 4 | `hist_gbr__l1_d4` | `hist_gbr` | 288 | 48.97% | 3,899.60 | 9,806.41 | 1.62s |
| `state` | `total_demo` | `h=7` | 5 | `xgb_hist__l2_d4` | `xgb_hist` | 288 | 49.02% | 3,903.99 | 9,598.15 | 0.63s |
| `state` | `total_demo` | `h=7` | 6 | `hist_gbr__l1_d6` | `hist_gbr` | 288 | 51.26% | 4,081.72 | 10,330.95 | 3.67s |
| `state` | `total_demo` | `h=7` | 7 | `hist_gbr__l2_d6` | `hist_gbr` | 288 | 53.23% | 4,238.80 | 9,646.31 | 0.76s |
| `state` | `total_demo` | `h=7` | 8 | `hist_gbr__l2_d4` | `hist_gbr` | 288 | 55.78% | 4,441.89 | 9,836.49 | 0.81s |
| `state` | `total_demo` | `h=7` | 9 | `ridge_raw__a10` | `ridge_raw` | 288 | 65.60% | 5,223.79 | 10,597.67 | 0.11s |
| `state` | `total_demo` | `h=7` | 10 | `ridge_log1p__a100` | `ridge_log1p` | 288 | 12432.31% | 990,049.09 | 7,704,485.94 | 0.09s |
| `state` | `total_demo` | `h=7` | 11 | `ridge_log1p__a10` | `ridge_log1p` | 288 | 30279.65% | 2,411,325.29 | 22,982,388.29 | 0.12s |
| `state` | `total_demo` | `h=7` | 12 | `ridge_log1p__a1` | `ridge_log1p` | 288 | 1205016.87% | 95,961,727.70 | 1,048,009,359.59 | 0.11s |

## 3. Leakage Safeguards & Persisted Artifacts

- **Training Cutoff Enforcement:** Every fold filtered strictly via `get_expanding_training_mask(..., eval_origin_date=cutoff)` (`0` rows with `target_date > cutoff` or `>= 2025-12-01`).
- **Fold-Isolated Preprocessing:** `SimpleImputer(median, add_indicator=True)`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder(unknown->NaN)`, and `TargetEncoder` fitted strictly on training slices.
- **Saved Selected Cutoff Model Artifacts:** `20` `.joblib` + `.metadata.json` files persisted under `experiments/phase5/ml/artifacts/` (`december_test_accessed: false`).
- **Cutoff Evaluations Executed:** `240` individual cutoff runs logged in `reports/phase5_4_2_batch2_validation_results.csv`.
