# Phase 5.3.2 Stage 1 — Validation Baseline Report

- **Generated (UTC):** `2026-12-29T18:09:35.959254+00:00`
- **Evaluation Window:** Validation only (`get_validation_eval_mask`: `h=1` Nov 10–29, `h=7` Nov 10–23; `28,474` total rows; `Nov 24–29` h=7 purged; December test never accessed).
- **Selection Criterion:** Minimum common-cohort validation `micro_wape` (tie-break: `micro_mae`, `micro_rmse`), subject to `individual prediction_coverage_pct >= 90%`.

## 1. Common-Cohort Validation Comparison Across All 12 Combinations

| Target | H | Grain | Baseline | Common N | Indiv Cov (%) | Micro WAPE (%) | Micro MAE | Macro Geo MAE | Micro RMSE |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `total_bio` | `h=1` | `district` | `last_observation` | 7,531 | 100.0% | 43.60% | 195.5 | 194.0 | 333.7 |
| `total_bio` | `h=1` | `district` | `expanding_mean` | 7,531 | 100.0% | 37.47% | 168.0 | 166.8 | 291.4 |
| `total_bio` | `h=1` | `district` | `expanding_median` | 7,531 | 100.0% | 38.28% | 171.6 | 170.4 | 299.3 |
| `total_bio` | `h=1` | `district` | `dow_median` | 7,531 | 100.0% | 37.59% | 168.5 | 167.3 | 294.5 |
| `total_bio` | `h=1` | `district` | `seasonal_naive_lag7` | 7,531 | 99.7% | 42.10% | 188.7 | 187.4 | 322.5 |
| `total_bio` | `h=1` | `national` | `last_observation` | 10 | 100.0% | 24.04% | 81,210.4 | 81,210.4 | 108,589.0 |
| `total_bio` | `h=1` | `national` | `expanding_mean` | 10 | 100.0% | 21.80% | 73,650.1 | 73,650.1 | 93,687.4 |
| `total_bio` | `h=1` | `national` | `expanding_median` | 10 | 100.0% | 21.98% | 74,244.6 | 74,244.6 | 87,516.5 |
| `total_bio` | `h=1` | `national` | `dow_median` | 10 | 100.0% | 23.19% | 78,342.3 | 78,342.3 | 90,986.0 |
| `total_bio` | `h=1` | `national` | `seasonal_naive_lag7` | 10 | 100.0% | 23.36% | 78,912.4 | 78,912.4 | 88,045.4 |
| `total_bio` | `h=1` | `state` | `last_observation` | 360 | 100.0% | 41.94% | 3,935.6 | 3,935.6 | 7,896.1 |
| `total_bio` | `h=1` | `state` | `expanding_mean` | 360 | 100.0% | 34.51% | 3,237.9 | 3,237.9 | 6,422.5 |
| `total_bio` | `h=1` | `state` | `expanding_median` | 360 | 100.0% | 34.69% | 3,254.9 | 3,254.9 | 6,422.0 |
| `total_bio` | `h=1` | `state` | `dow_median` | 360 | 100.0% | 33.30% | 3,124.8 | 3,124.8 | 6,258.8 |
| `total_bio` | `h=1` | `state` | `seasonal_naive_lag7` | 360 | 100.0% | 38.39% | 3,602.0 | 3,602.0 | 7,300.9 |
| `total_bio` | `h=7` | `district` | `last_observation` | 3,010 | 100.0% | 41.05% | 200.8 | 199.3 | 316.0 |
| `total_bio` | `h=7` | `district` | `expanding_mean` | 3,010 | 100.0% | 39.67% | 194.1 | 192.6 | 342.4 |
| `total_bio` | `h=7` | `district` | `expanding_median` | 3,010 | 100.0% | 40.69% | 199.1 | 197.5 | 352.1 |
| `total_bio` | `h=7` | `district` | `dow_median` | 3,010 | 100.0% | 38.82% | 189.9 | 188.4 | 335.2 |
| `total_bio` | `h=7` | `district` | `seasonal_naive_lag7` | 3,010 | 99.6% | 41.05% | 200.8 | 199.3 | 316.0 |
| `total_bio` | `h=7` | `national` | `last_observation` | 4 | 100.0% | 22.17% | 81,658.0 | 81,658.0 | 97,928.6 |
| `total_bio` | `h=7` | `national` | `expanding_mean` | 4 | 100.0% | 25.04% | 92,231.4 | 92,231.4 | 122,013.0 |
| `total_bio` | `h=7` | `national` | `expanding_median` | 4 | 100.0% | 24.38% | 89,802.9 | 89,802.9 | 107,127.4 |
| `total_bio` | `h=7` | `national` | `dow_median` | 4 | 100.0% | 25.52% | 93,992.9 | 93,992.9 | 107,532.9 |
| `total_bio` | `h=7` | `national` | `seasonal_naive_lag7` | 4 | 100.0% | 22.17% | 81,658.0 | 81,658.0 | 97,928.6 |
| `total_bio` | `h=7` | `state` | `last_observation` | 144 | 100.0% | 37.41% | 3,827.2 | 3,827.2 | 6,791.7 |
| `total_bio` | `h=7` | `state` | `expanding_mean` | 144 | 100.0% | 36.77% | 3,762.4 | 3,762.4 | 7,323.0 |
| `total_bio` | `h=7` | `state` | `expanding_median` | 144 | 100.0% | 37.14% | 3,800.1 | 3,800.1 | 7,305.2 |
| `total_bio` | `h=7` | `state` | `dow_median` | 144 | 100.0% | 34.01% | 3,479.6 | 3,479.6 | 6,901.8 |
| `total_bio` | `h=7` | `state` | `seasonal_naive_lag7` | 144 | 100.0% | 37.41% | 3,827.2 | 3,827.2 | 6,791.7 |
| `total_demo` | `h=1` | `district` | `last_observation` | 8,236 | 100.0% | 56.32% | 202.1 | 199.5 | 446.9 |
| `total_demo` | `h=1` | `district` | `expanding_mean` | 8,236 | 100.0% | 49.71% | 178.4 | 176.1 | 436.5 |
| `total_demo` | `h=1` | `district` | `expanding_median` | 8,236 | 100.0% | 52.09% | 186.9 | 184.5 | 501.6 |
| `total_demo` | `h=1` | `district` | `dow_median` | 8,236 | 100.0% | 52.72% | 189.2 | 186.8 | 499.3 |
| `total_demo` | `h=1` | `district` | `seasonal_naive_lag7` | 8,236 | 78.1% | 54.42% | 195.3 | 192.8 | 465.0 |
| `total_demo` | `h=1` | `national` | `last_observation` | 11 | 100.0% | 44.59% | 119,910.3 | 119,910.3 | 140,892.4 |
| `total_demo` | `h=1` | `national` | `expanding_mean` | 11 | 100.0% | 26.27% | 70,629.0 | 70,629.0 | 94,907.6 |
| `total_demo` | `h=1` | `national` | `expanding_median` | 11 | 100.0% | 26.15% | 70,307.2 | 70,307.2 | 99,431.4 |
| `total_demo` | `h=1` | `national` | `dow_median` | 11 | 100.0% | 23.84% | 64,101.7 | 64,101.7 | 88,187.6 |
| `total_demo` | `h=1` | `national` | `seasonal_naive_lag7` | 11 | 78.6% | 36.56% | 98,296.6 | 98,296.6 | 117,565.5 |
| `total_demo` | `h=1` | `state` | `last_observation` | 396 | 100.0% | 51.16% | 3,821.5 | 3,821.5 | 10,087.7 |
| `total_demo` | `h=1` | `state` | `expanding_mean` | 396 | 100.0% | 44.07% | 3,292.0 | 3,292.0 | 9,417.3 |
| `total_demo` | `h=1` | `state` | `expanding_median` | 396 | 100.0% | 47.79% | 3,569.8 | 3,569.8 | 10,948.3 |
| `total_demo` | `h=1` | `state` | `dow_median` | 396 | 100.0% | 48.59% | 3,629.6 | 3,629.6 | 10,891.5 |
| `total_demo` | `h=1` | `state` | `seasonal_naive_lag7` | 396 | 78.6% | 47.85% | 3,573.8 | 3,573.8 | 9,869.5 |
| `total_demo` | `h=7` | `district` | `last_observation` | 3,742 | 100.0% | 60.19% | 205.2 | 202.4 | 466.7 |
| `total_demo` | `h=7` | `district` | `expanding_mean` | 3,742 | 100.0% | 52.49% | 178.9 | 176.6 | 415.4 |
| `total_demo` | `h=7` | `district` | `expanding_median` | 3,742 | 100.0% | 53.38% | 182.0 | 179.5 | 461.1 |
| `total_demo` | `h=7` | `district` | `dow_median` | 3,742 | 100.0% | 55.72% | 189.9 | 187.4 | 459.2 |
| `total_demo` | `h=7` | `district` | `seasonal_naive_lag7` | 3,742 | 62.2% | 60.19% | 205.2 | 202.4 | 466.7 |
| `total_demo` | `h=7` | `national` | `last_observation` | 5 | 100.0% | 39.75% | 101,469.8 | 101,469.8 | 120,986.5 |
| `total_demo` | `h=7` | `national` | `expanding_mean` | 5 | 100.0% | 28.78% | 73,458.0 | 73,458.0 | 92,423.3 |
| `total_demo` | `h=7` | `national` | `expanding_median` | 5 | 100.0% | 27.35% | 69,821.3 | 69,821.3 | 100,357.8 |
| `total_demo` | `h=7` | `national` | `dow_median` | 5 | 100.0% | 31.57% | 80,588.2 | 80,588.2 | 112,758.8 |
| `total_demo` | `h=7` | `national` | `seasonal_naive_lag7` | 5 | 62.5% | 39.75% | 101,469.8 | 101,469.8 | 120,986.5 |
| `total_demo` | `h=7` | `state` | `last_observation` | 180 | 100.0% | 53.12% | 3,767.0 | 3,767.0 | 9,982.0 |
| `total_demo` | `h=7` | `state` | `expanding_mean` | 180 | 100.0% | 46.18% | 3,274.5 | 3,274.5 | 8,830.1 |
| `total_demo` | `h=7` | `state` | `expanding_median` | 180 | 100.0% | 48.54% | 3,442.3 | 3,442.3 | 10,008.5 |
| `total_demo` | `h=7` | `state` | `dow_median` | 180 | 100.0% | 50.26% | 3,564.1 | 3,564.1 | 10,039.5 |
| `total_demo` | `h=7` | `state` | `seasonal_naive_lag7` | 180 | 62.5% | 53.12% | 3,767.0 | 3,767.0 | 9,982.0 |

## 2. Frozen Validation Selections (Saved Before Test Evaluation)

- **Frozen Manifest SHA-256:** `863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809`

| Target | H | Grain | Selected Baseline | Val Common WAPE | Indiv Coverage | Status / Rationale |
|---|---:|---|---|---:|---:|---|
| `total_bio` | `h=1` | `district` | **`expanding_mean`** | 37.47% | 100.0% | competitive_with_dow_median_within_0.33pct |
| `total_bio` | `h=1` | `national` | **`expanding_mean`** | 21.80% | 100.0% | competitive_with_expanding_median_within_0.81pct |
| `total_bio` | `h=1` | `state` | **`dow_median`** | 33.30% | 100.0% | decisive_on_validation_wape |
| `total_bio` | `h=7` | `district` | **`dow_median`** | 38.82% | 100.0% | decisive_on_validation_wape |
| `total_bio` | `h=7` | `national` | **`last_observation`** | 22.17% | 100.0% | competitive_with_seasonal_naive_lag7_within_0.00pct |
| `total_bio` | `h=7` | `state` | **`dow_median`** | 34.01% | 100.0% | decisive_on_validation_wape |
| `total_demo` | `h=1` | `district` | **`expanding_mean`** | 49.71% | 100.0% | decisive_on_validation_wape |
| `total_demo` | `h=1` | `national` | **`dow_median`** | 23.84% | 100.0% | decisive_on_validation_wape |
| `total_demo` | `h=1` | `state` | **`expanding_mean`** | 44.07% | 100.0% | decisive_on_validation_wape |
| `total_demo` | `h=7` | `district` | **`expanding_mean`** | 52.49% | 100.0% | competitive_with_expanding_median_within_1.70pct |
| `total_demo` | `h=7` | `national` | **`expanding_median`** | 27.35% | 100.0% | decisive_on_validation_wape |
| `total_demo` | `h=7` | `state` | **`expanding_mean`** | 46.18% | 100.0% | decisive_on_validation_wape |
