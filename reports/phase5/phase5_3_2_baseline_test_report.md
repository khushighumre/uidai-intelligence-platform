# Phase 5.3.2 Stage 2 — Held-Out December Test Report

- **Generated (UTC):** `2026-12-29T18:09:35.959254+00:00`
- **Frozen Validation Manifest SHA-256 Verified:** `863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809`
- **Test Evaluation Window:** Held-out December (`get_test_eval_mask`: `2025-12-01..2025-12-31`, `69,893` rows across `h=1` and `h=7`). Zero test outcomes influenced baseline selection.

## 1. Frozen Selected Baselines — Held-Out Test Performance (Individual Coverage)

| Target | H | Grain | Frozen Selection | Scored / Eligible | Test Cov (%) | Test Micro WAPE (%) | Test Micro MAE | Test Macro Geo MAE | Test Micro RMSE |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `total_bio` | `h=1` | `district` | **`expanding_mean`** | 17,538 / 17,538 | 100.0% | 43.56% | 193.5 | 190.3 | 320.5 |
| `total_bio` | `h=1` | `national` | **`expanding_mean`** | 25 / 25 | 100.0% | 41.25% | 128,535.7 | 128,535.7 | 154,187.8 |
| `total_bio` | `h=1` | `state` | **`dow_median`** | 864 / 864 | 100.0% | 43.70% | 3,940.9 | 3,820.0 | 7,819.7 |
| `total_bio` | `h=7` | `district` | **`dow_median`** | 12,995 / 12,995 | 100.0% | 46.13% | 198.3 | 194.0 | 334.4 |
| `total_bio` | `h=7` | `national` | **`last_observation`** | 19 / 19 | 100.0% | 54.15% | 159,229.9 | 159,229.9 | 213,371.9 |
| `total_bio` | `h=7` | `state` | **`dow_median`** | 648 / 648 | 100.0% | 49.81% | 4,295.2 | 4,119.9 | 8,528.0 |
| `total_demo` | `h=1` | `district` | **`expanding_mean`** | 20,271 / 20,271 | 100.0% | 43.28% | 146.5 | 145.0 | 252.1 |
| `total_demo` | `h=1` | `national` | **`dow_median`** | 27 / 27 | 100.0% | 26.27% | 66,808.1 | 66,808.1 | 86,699.3 |
| `total_demo` | `h=1` | `state` | **`expanding_mean`** | 972 / 972 | 100.0% | 37.27% | 2,632.7 | 2,632.7 | 5,437.6 |
| `total_demo` | `h=7` | `district` | **`expanding_mean`** | 15,757 / 15,757 | 100.0% | 45.21% | 148.7 | 147.2 | 255.5 |
| `total_demo` | `h=7` | `national` | **`expanding_median`** | 21 / 21 | 100.0% | 31.86% | 78,715.3 | 78,715.3 | 95,960.6 |
| `total_demo` | `h=7` | `state` | **`expanding_mean`** | 756 / 756 | 100.0% | 39.07% | 2,681.5 | 2,681.5 | 5,602.9 |

## 2. Retrospective All-Five Baselines on Test (Descriptive Reference Only — Not Used for Selection)

| Target | H | Grain | Baseline | Common N | Indiv Cov (%) | Test Common WAPE (%) | Test Micro MAE | Test Macro Geo MAE |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `total_bio` | `h=1` | `district` | `last_observation` | 12,238 | 100.0% | 58.17% | 270.5 | 263.4 |
| `total_bio` | `h=1` | `district` | `expanding_mean` | 12,238 | 100.0% | 45.18% | 210.1 | 204.4 |
| `total_bio` | `h=1` | `district` | `expanding_median` | 12,238 | 100.0% | 45.70% | 212.6 | 206.7 |
| `total_bio` | `h=1` | `district` | `dow_median` | 12,238 | 100.0% | 45.70% | 212.5 | 206.7 |
| `total_bio` | `h=1` | `district` | `seasonal_naive_lag7` | 12,238 | 69.8% | 52.62% | 244.7 | 238.1 |
| `total_bio` | `h=1` | `national` | `last_observation` | 19 | 100.0% | 55.04% | 172,696.1 | 172,696.1 |
| `total_bio` | `h=1` | `national` | `expanding_mean` | 19 | 100.0% | 45.30% | 142,149.7 | 142,149.7 |
| `total_bio` | `h=1` | `national` | `expanding_median` | 19 | 100.0% | 43.69% | 137,075.3 | 137,075.3 |
| `total_bio` | `h=1` | `national` | `dow_median` | 19 | 100.0% | 40.20% | 126,132.3 | 126,132.3 |
| `total_bio` | `h=1` | `national` | `seasonal_naive_lag7` | 19 | 76.0% | 50.09% | 157,166.1 | 157,166.1 |
| `total_bio` | `h=1` | `state` | `last_observation` | 624 | 100.0% | 59.22% | 5,582.9 | 5,247.1 |
| `total_bio` | `h=1` | `state` | `expanding_mean` | 624 | 100.0% | 48.80% | 4,601.2 | 4,310.8 |
| `total_bio` | `h=1` | `state` | `expanding_median` | 624 | 100.0% | 48.91% | 4,611.6 | 4,320.1 |
| `total_bio` | `h=1` | `state` | `dow_median` | 624 | 100.0% | 48.53% | 4,575.0 | 4,279.5 |
| `total_bio` | `h=1` | `state` | `seasonal_naive_lag7` | 624 | 72.2% | 58.79% | 5,542.7 | 5,186.3 |
| `total_bio` | `h=7` | `district` | `last_observation` | 11,481 | 100.0% | 54.33% | 244.9 | 237.8 |
| `total_bio` | `h=7` | `district` | `expanding_mean` | 11,481 | 100.0% | 46.07% | 207.6 | 201.6 |
| `total_bio` | `h=7` | `district` | `expanding_median` | 11,481 | 100.0% | 46.50% | 209.6 | 203.5 |
| `total_bio` | `h=7` | `district` | `dow_median` | 11,481 | 100.0% | 46.49% | 209.5 | 203.4 |
| `total_bio` | `h=7` | `district` | `seasonal_naive_lag7` | 11,481 | 88.3% | 54.33% | 244.9 | 237.8 |
| `total_bio` | `h=7` | `national` | `last_observation` | 18 | 100.0% | 54.81% | 165,783.9 | 165,783.9 |
| `total_bio` | `h=7` | `national` | `expanding_mean` | 18 | 100.0% | 45.65% | 138,076.3 | 138,076.3 |
| `total_bio` | `h=7` | `national` | `expanding_median` | 18 | 100.0% | 44.49% | 134,575.5 | 134,575.5 |
| `total_bio` | `h=7` | `national` | `dow_median` | 18 | 100.0% | 41.44% | 125,352.1 | 125,352.1 |
| `total_bio` | `h=7` | `national` | `seasonal_naive_lag7` | 18 | 94.7% | 54.81% | 165,783.9 | 165,783.9 |
| `total_bio` | `h=7` | `state` | `last_observation` | 588 | 100.0% | 61.65% | 5,625.8 | 5,238.8 |
| `total_bio` | `h=7` | `state` | `expanding_mean` | 588 | 100.0% | 49.64% | 4,529.8 | 4,228.0 |
| `total_bio` | `h=7` | `state` | `expanding_median` | 588 | 100.0% | 49.98% | 4,561.3 | 4,258.0 |
| `total_bio` | `h=7` | `state` | `dow_median` | 588 | 100.0% | 49.76% | 4,541.2 | 4,231.1 |
| `total_bio` | `h=7` | `state` | `seasonal_naive_lag7` | 588 | 90.7% | 61.65% | 5,625.8 | 5,238.8 |
| `total_demo` | `h=1` | `district` | `last_observation` | 18,616 | 100.0% | 50.89% | 177.5 | 174.4 |
| `total_demo` | `h=1` | `district` | `expanding_mean` | 18,616 | 100.0% | 42.20% | 147.2 | 144.7 |
| `total_demo` | `h=1` | `district` | `expanding_median` | 18,616 | 100.0% | 39.22% | 136.8 | 134.5 |
| `total_demo` | `h=1` | `district` | `dow_median` | 18,616 | 100.0% | 39.05% | 136.2 | 133.9 |
| `total_demo` | `h=1` | `district` | `seasonal_naive_lag7` | 18,616 | 91.8% | 47.84% | 166.9 | 164.0 |
| `total_demo` | `h=1` | `national` | `last_observation` | 25 | 100.0% | 38.44% | 99,975.2 | 99,975.2 |
| `total_demo` | `h=1` | `national` | `expanding_mean` | 25 | 100.0% | 27.54% | 71,617.4 | 71,617.4 |
| `total_demo` | `h=1` | `national` | `expanding_median` | 25 | 100.0% | 28.52% | 74,164.7 | 74,164.7 |
| `total_demo` | `h=1` | `national` | `dow_median` | 25 | 100.0% | 25.00% | 65,016.7 | 65,016.7 |
| `total_demo` | `h=1` | `national` | `seasonal_naive_lag7` | 25 | 92.6% | 35.70% | 92,853.1 | 92,853.1 |
| `total_demo` | `h=1` | `state` | `last_observation` | 899 | 100.0% | 45.80% | 3,312.0 | 3,308.3 |
| `total_demo` | `h=1` | `state` | `expanding_mean` | 899 | 100.0% | 36.25% | 2,621.7 | 2,618.8 |
| `total_demo` | `h=1` | `state` | `expanding_median` | 899 | 100.0% | 34.45% | 2,491.5 | 2,488.7 |
| `total_demo` | `h=1` | `state` | `dow_median` | 899 | 100.0% | 33.74% | 2,440.1 | 2,437.4 |
| `total_demo` | `h=1` | `state` | `seasonal_naive_lag7` | 899 | 92.5% | 42.59% | 3,079.8 | 3,076.4 |
| `total_demo` | `h=7` | `district` | `last_observation` | 14,884 | 100.0% | 46.47% | 155.9 | 153.2 |
| `total_demo` | `h=7` | `district` | `expanding_mean` | 14,884 | 100.0% | 44.72% | 150.1 | 147.5 |
| `total_demo` | `h=7` | `district` | `expanding_median` | 14,884 | 100.0% | 40.98% | 137.5 | 135.1 |
| `total_demo` | `h=7` | `district` | `dow_median` | 14,884 | 100.0% | 39.82% | 133.6 | 131.3 |
| `total_demo` | `h=7` | `district` | `seasonal_naive_lag7` | 14,884 | 94.5% | 46.47% | 155.9 | 153.2 |
| `total_demo` | `h=7` | `national` | `last_observation` | 20 | 100.0% | 33.85% | 84,663.3 | 84,663.3 |
| `total_demo` | `h=7` | `national` | `expanding_mean` | 20 | 100.0% | 29.47% | 73,690.9 | 73,690.9 |
| `total_demo` | `h=7` | `national` | `expanding_median` | 20 | 100.0% | 31.00% | 77,520.7 | 77,520.7 |
| `total_demo` | `h=7` | `national` | `dow_median` | 20 | 100.0% | 27.37% | 68,447.2 | 68,447.2 |
| `total_demo` | `h=7` | `national` | `seasonal_naive_lag7` | 20 | 95.2% | 33.85% | 84,663.3 | 84,663.3 |
| `total_demo` | `h=7` | `state` | `last_observation` | 719 | 100.0% | 41.23% | 2,868.1 | 2,864.2 |
| `total_demo` | `h=7` | `state` | `expanding_mean` | 719 | 100.0% | 38.67% | 2,690.3 | 2,686.6 |
| `total_demo` | `h=7` | `state` | `expanding_median` | 719 | 100.0% | 36.44% | 2,534.9 | 2,531.4 |
| `total_demo` | `h=7` | `state` | `dow_median` | 719 | 100.0% | 34.90% | 2,427.8 | 2,424.4 |
| `total_demo` | `h=7` | `state` | `seasonal_naive_lag7` | 719 | 95.1% | 41.23% | 2,868.1 | 2,864.2 |
