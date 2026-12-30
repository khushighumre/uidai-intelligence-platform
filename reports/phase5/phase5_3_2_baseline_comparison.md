# Phase 5.3.2 Validation vs. Held-Out Test Comparison & Phase 5.4 Benchmark Synthesis

- **Generated (UTC):** `2026-12-29T18:09:35.959254+00:00`
- **Runtime:** `1852.39s` | **Peak Traced Memory:** `467.86 MB`
- **Visualizations Generated (`5`):** `01_validation_wape_comparison.png`, `02_validation_mae_comparison.png`, `03_test_wape_comparison.png`, `04_test_mae_comparison.png`, `05_coverage_comparison.png`

## 1. Frozen Selection: Validation vs. December Held-Out Test Drift

| Target | H | Grain | Selected Baseline | Val WAPE | Test WAPE | WAPE Delta (pp) | Val Micro MAE | Test Micro MAE | Val Cov (%) | Test Cov (%) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `total_bio` | `h=1` | `district` | `expanding_mean` | 37.47% | 43.56% | +6.09 pp | 168.0 | 193.5 | 100.0% | 100.0% |
| `total_bio` | `h=1` | `national` | `expanding_mean` | 21.80% | 41.25% | +19.44 pp | 73,650.1 | 128,535.7 | 100.0% | 100.0% |
| `total_bio` | `h=1` | `state` | `dow_median` | 33.30% | 43.70% | +10.40 pp | 3,124.8 | 3,940.9 | 100.0% | 100.0% |
| `total_bio` | `h=7` | `district` | `dow_median` | 38.82% | 46.13% | +7.31 pp | 189.9 | 198.3 | 100.0% | 100.0% |
| `total_bio` | `h=7` | `national` | `last_observation` | 22.17% | 54.15% | +31.98 pp | 81,658.0 | 159,229.9 | 100.0% | 100.0% |
| `total_bio` | `h=7` | `state` | `dow_median` | 34.01% | 49.81% | +15.81 pp | 3,479.6 | 4,295.2 | 100.0% | 100.0% |
| `total_demo` | `h=1` | `district` | `expanding_mean` | 49.71% | 43.28% | -6.44 pp | 178.4 | 146.5 | 100.0% | 100.0% |
| `total_demo` | `h=1` | `national` | `dow_median` | 23.84% | 26.27% | +2.44 pp | 64,101.7 | 66,808.1 | 100.0% | 100.0% |
| `total_demo` | `h=1` | `state` | `expanding_mean` | 44.07% | 37.27% | -6.80 pp | 3,292.0 | 2,632.7 | 100.0% | 100.0% |
| `total_demo` | `h=7` | `district` | `expanding_mean` | 52.49% | 45.21% | -7.28 pp | 178.9 | 148.7 | 100.0% | 100.0% |
| `total_demo` | `h=7` | `national` | `expanding_median` | 27.35% | 31.86% | +4.51 pp | 69,821.3 | 78,715.3 | 100.0% | 100.0% |
| `total_demo` | `h=7` | `state` | `expanding_mean` | 46.18% | 39.07% | -7.10 pp | 3,274.5 | 2,681.5 | 100.0% | 100.0% |

## 2. Key Analytical Takeaways & Recommendation for Phase 5.4

- **No universal single baseline dominates all regimes:** Horizon (`h=1` vs `h=7`), target (`total_bio` vs `total_demo`), and geographic grain (`national`, `state`, `district`) reward different inductive biases (recent persistence / day-of-week median / longer-horizon expanding median).
- **Coverage vs. accuracy trade-off (`SeasonalNaiveLag7Baseline`):** Because `SeasonalNaiveLag7Baseline` never substitutes missing lag-7 anchors, its prediction coverage drops whenever reporting outages occurred 7 days earlier — highlighting why coverage gating alongside shared-cohort comparisons prevented biased model selection.
- **Benchmark Hurdle for Phase 5.4 ML Models:** Any supervised model introduced in Phase 5.4 (e.g., pooled Ridge/LightGBM/XGBoost using strictly causal origin features) must outperform these exact frozen baseline WAPE & MAE benchmarks on the held-out December window without sacrificing prediction coverage.
