# Phase 5.4.2 Batch 3 — Held-Out December 2025 Evaluation & Final Comparison Report

- **Generated (UTC):** `2026-12-30T05:31:30.016781+00:00`
- **Scope:** Out-of-sample evaluation of frozen Batch 2 validation-selected ML models against frozen Phase 5.3.2 baselines on the held-out December 2025 test window (`forecast_origin_date` in `2025-12-01..2025-12-28`, `target_date` in `2025-12-02..2025-12-29`).
- **Frozen Batch 2 Selection Manifest SHA-256 Verified:** `5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b`
- **Runtime:** `33.65s` | **Max Process RSS:** `194.15 MB`
- **Strict Protocol Confirmation:** Zero refitting, zero hyperparameter tuning, and zero selection changes were performed using December outcomes.

## 1. Held-Out December Performance: Frozen ML vs. Frozen Phase 5.3.2 Baselines

| Grain | Target | H | Frozen ML Config | Frozen Cutoff | Scored Rows (Cov) | ML Test WAPE | Baseline Winner | Baseline Test WAPE | WAPE Delta (pp) | ML Test MAE | Baseline MAE | ML Bias | ML beats Baseline (Dec)? |
|---|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `district` | `total_bio` | `h=1` | `xgb_hist__l2_d4` | `2025-11-23` | 17,538 (100.0%) | 43.32% | `expanding_mean` | 43.56% | **-0.24 pp** | 192.42 | 193.46 | +56.21 | `True` |
| `state` | `total_bio` | `h=1` | `random_forest__d10` | `2025-11-23` | 864 (100.0%) | 46.08% | `dow_median` | 43.70% | **+2.38 pp** | 4,155.50 | 3,940.85 | +959.90 | `False` |
| `district` | `total_bio` | `h=7` | `xgb_hist__l2_d4` | `2025-11-16` | 12,995 (100.0%) | 47.84% | `dow_median` | 46.13% | **+1.71 pp** | 205.67 | 198.33 | +33.04 | `False` |
| `state` | `total_bio` | `h=7` | `hist_gbr__l2_d6` | `2025-11-16` | 648 (100.0%) | 54.41% | `dow_median` | 49.81% | **+4.59 pp** | 4,691.24 | 4,295.18 | +1139.71 | `False` |
| `district` | `total_demo` | `h=1` | `random_forest__d10` | `2025-11-23` | 20,271 (100.0%) | 37.72% | `expanding_mean` | 43.28% | **-5.56 pp** | 127.65 | 146.46 | +7.69 | `True` |
| `state` | `total_demo` | `h=1` | `xgb_hist__l2_d4` | `2025-11-23` | 972 (100.0%) | 34.41% | `expanding_mean` | 37.27% | **-2.86 pp** | 2,430.54 | 2,632.73 | +537.59 | `True` |
| `district` | `total_demo` | `h=7` | `xgb_hist__l1_d4` | `2025-11-16` | 15,757 (100.0%) | 48.56% | `expanding_mean` | 45.21% | **+3.35 pp** | 159.77 | 148.74 | +29.44 | `False` |
| `state` | `total_demo` | `h=7` | `random_forest__d14` | `2025-11-16` | 756 (100.0%) | 37.35% | `expanding_mean` | 39.07% | **-1.72 pp** | 2,563.26 | 2,681.50 | +544.26 | `True` |

## 2. Batch 2 Validation vs. Batch 3 Held-Out December Generalization

| Grain | Target | H | Frozen ML | ML Val WAPE | ML Dec WAPE | ML Val->Dec Drift | Baseline Val WAPE | Baseline Dec WAPE | Outcome Note |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `district` | `total_bio` | `h=1` | `xgb_hist__l2_d4` | 35.65% | 43.32% | +7.67 pp | 37.48% | 43.56% | ML outperformed baseline |
| `state` | `total_bio` | `h=1` | `random_forest__d10` | 33.91% | 46.08% | +12.17 pp | 33.30% | 43.70% | Baseline outperformed ML |
| `district` | `total_bio` | `h=7` | `xgb_hist__l2_d4` | 39.72% | 47.84% | +8.13 pp | 38.83% | 46.13% | Baseline outperformed ML |
| `state` | `total_bio` | `h=7` | `hist_gbr__l2_d6` | 37.55% | 54.41% | +16.86 pp | 34.01% | 49.81% | Baseline outperformed ML |
| `district` | `total_demo` | `h=1` | `random_forest__d10` | 40.28% | 37.72% | -2.57 pp | 47.16% | 43.28% | ML outperformed baseline |
| `state` | `total_demo` | `h=1` | `xgb_hist__l2_d4` | 36.25% | 34.41% | -1.84 pp | 41.86% | 37.27% | ML outperformed baseline |
| `district` | `total_demo` | `h=7` | `xgb_hist__l1_d4` | 48.08% | 48.56% | +0.48 pp | 46.82% | 45.21% | Baseline outperformed ML |
| `state` | `total_demo` | `h=7` | `random_forest__d14` | 46.91% | 37.35% | -9.56 pp | 41.28% | 39.07% | ML outperformed baseline |

## 3. Geographical Error Concentration & Extremes (December Held-Out Test)

### `district` | `total_bio` | `h=1` (`xgb_hist__l2_d4`)
- **Top-3 Volume/Error Concentration:** Top 3 units account for `2.8%` of actual volume and `2.5%` of total ML absolute error.
- **Highest WAPE unit:** `Sikkim | North Sikkim` (ML WAPE=`2583.26%`, MAE=`177.8`, Bias=`+177.8`, Baseline WAPE=`61.29%`).
- **Lowest WAPE unit:** `West Bengal | Purba Medinipur` (ML WAPE=`24.68%`, MAE=`153.7`, Bias=`+89.2`, Baseline WAPE=`30.49%`).
- **Top-3 States Contributing to District Error:** Maharashtra (14.6% err / 13.2% vol), Uttar Pradesh (14.4% err / 13.0% vol), Bihar (7.2% err / 7.4% vol).

### `district` | `total_bio` | `h=7` (`xgb_hist__l2_d4`)
- **Top-3 Volume/Error Concentration:** Top 3 units account for `2.8%` of actual volume and `2.3%` of total ML absolute error.
- **Highest WAPE unit:** `Madhya Pradesh | Pandhurna` (ML WAPE=`386.41%`, MAE=`12.2`, Bias=`+9.2`, Baseline WAPE=`73.17%`).
- **Lowest WAPE unit:** `Odisha | Mayurbhanj` (ML WAPE=`27.18%`, MAE=`149.9`, Bias=`+94.8`, Baseline WAPE=`34.47%`).
- **Top-3 States Contributing to District Error:** Uttar Pradesh (15.9% err / 12.9% vol), Maharashtra (11.4% err / 12.8% vol), Tamil Nadu (7.6% err / 7.8% vol).

### `district` | `total_demo` | `h=1` (`random_forest__d10`)
- **Top-3 Volume/Error Concentration:** Top 3 units account for `2.6%` of actual volume and `2.6%` of total ML absolute error.
- **Highest WAPE unit:** `Manipur | Tamenglong` (ML WAPE=`263.51%`, MAE=`74.2`, Bias=`+74.2`, Baseline WAPE=`214.71%`).
- **Lowest WAPE unit:** `Bihar | Bhagalpur` (ML WAPE=`21.63%`, MAE=`165.4`, Bias=`+17.3`, Baseline WAPE=`31.60%`).
- **Top-3 States Contributing to District Error:** Uttar Pradesh (20.2% err / 20.3% vol), Maharashtra (11.0% err / 9.7% vol), Bihar (8.2% err / 10.2% vol).

### `district` | `total_demo` | `h=7` (`xgb_hist__l1_d4`)
- **Top-3 Volume/Error Concentration:** Top 3 units account for `2.6%` of actual volume and `4.1%` of total ML absolute error.
- **Highest WAPE unit:** `Manipur | Bishnupur` (ML WAPE=`657.87%`, MAE=`474.3`, Bias=`+474.3`, Baseline WAPE=`458.37%`).
- **Lowest WAPE unit:** `Bihar | Purnia` (ML WAPE=`23.06%`, MAE=`211.3`, Bias=`-54.2`, Baseline WAPE=`30.29%`).
- **Top-3 States Contributing to District Error:** Maharashtra (24.1% err / 9.8% vol), Uttar Pradesh (15.1% err / 20.4% vol), West Bengal (8.2% err / 7.0% vol).

### `state` | `total_bio` | `h=1` (`random_forest__d10`)
- **Top-3 Volume/Error Concentration:** Top 3 units account for `33.9%` of actual volume and `36.8%` of total ML absolute error.
- **Highest WAPE unit:** `Tripura` (ML WAPE=`64.23%`, MAE=`654.4`, Bias=`+428.3`, Baseline WAPE=`46.38%`).
- **Lowest WAPE unit:** `West Bengal` (ML WAPE=`30.90%`, MAE=`3,127.4`, Bias=`+1,789.9`, Baseline WAPE=`31.68%`).

### `state` | `total_bio` | `h=7` (`hist_gbr__l2_d6`)
- **Top-3 Volume/Error Concentration:** Top 3 units account for `33.5%` of actual volume and `32.2%` of total ML absolute error.
- **Highest WAPE unit:** `Lakshadweep` (ML WAPE=`3866.80%`, MAE=`762.0`, Bias=`+762.0`, Baseline WAPE=`36.87%`).
- **Lowest WAPE unit:** `Odisha` (ML WAPE=`35.94%`, MAE=`3,233.2`, Bias=`+435.5`, Baseline WAPE=`39.66%`).

### `state` | `total_demo` | `h=1` (`xgb_hist__l2_d4`)
- **Top-3 Volume/Error Concentration:** Top 3 units account for `40.2%` of actual volume and `38.4%` of total ML absolute error.
- **Highest WAPE unit:** `Lakshadweep` (ML WAPE=`3259.46%`, MAE=`350.1`, Bias=`+347.9`, Baseline WAPE=`51.79%`).
- **Lowest WAPE unit:** `Andhra Pradesh` (ML WAPE=`25.45%`, MAE=`2,906.4`, Bias=`+132.1`, Baseline WAPE=`29.91%`).

### `state` | `total_demo` | `h=7` (`random_forest__d14`)
- **Top-3 Volume/Error Concentration:** Top 3 units account for `40.5%` of actual volume and `43.8%` of total ML absolute error.
- **Highest WAPE unit:** `Manipur` (ML WAPE=`193.88%`, MAE=`2,255.3`, Bias=`+2,255.3`, Baseline WAPE=`124.80%`).
- **Lowest WAPE unit:** `Andhra Pradesh` (ML WAPE=`23.09%`, MAE=`2,442.9`, Bias=`+674.0`, Baseline WAPE=`29.66%`).

## 4. Limitations of the December Held-Out Evaluation

- **Short Test Window & Regime Shift:** Observed December test targets cover only `2025-12-02` through `2025-12-29` (`28` calendar days; `19–27` active days nationally; `2025-12-30` and `2025-12-31` unobserved). As established in Phase 5.3.2, biometric and demographic volumes shifted substantially in opposite directions between November validation and December test.
- **Frozen Pre-December Cutoffs:** Because Batch 3 strictly evaluates frozen Batch 2 artifacts trained through `2025-11-23` (`h=1`) or `2025-11-16` (`h=7`) without December refitting, models cannot adapt to December-specific mean/trend shifts.
- **Geographic Generalization:** District- and state-level aggregate WAPE weights high-volume jurisdictions heavily; macro-average (`macro_geo_mae`) and per-unit WAPE distributions must be inspected alongside pooled WAPE.
