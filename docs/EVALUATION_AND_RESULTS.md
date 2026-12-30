# Evaluation & Empirical Results Ledger

This document consolidates verified validation, synthetic sensitivity, held-out December 2025, runtime/memory, and automated test results across Forecasting (`Phase 5`) and Anomaly Detection (`Phase 6`), strictly separating synthetic experiments, pre-December validation, and locked out-of-sample evaluation.

Back to [README](../README.md).

---

## 1. Phase 5 Forecasting Results (Held-Out December 2025, `100.0%` Coverage)

Matched 1-to-1 on identical observed December targets (`2025-12-02..2025-12-29`, `69,801` ML-aligned rows across `759` districts and `36` states; source: [phase5_4_2_batch3_ml_vs_baseline_comparison.csv](../reports/phase5_4_2_batch3_ml_vs_baseline_comparison.csv)):

| Grain | Target | H | Frozen ML Config (`Cutoff`) | Frozen Baseline (`5.3.2`) | ML Val WAPE | Base Val WAPE | ML Dec WAPE | Base Dec WAPE | Dec Delta (`ML - Base`) | ML Dec Bias | Active Route (`Phase 5.5`) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| `district` | `total_demo` | `1` | `random_forest__d10` (`11-23`) | `expanding_mean` | `40.28%` | `47.16%` | `37.72%` | `43.28%` | **`-5.56 pp`** | `+7.69` | `ML_CANDIDATE` |
| `state` | `total_demo` | `1` | `xgb_hist__l2_d4` (`11-23`) | `expanding_mean` | `36.25%` | `41.86%` | `34.41%` | `37.27%` | **`-2.86 pp`** | `+537.59` | `ML_CANDIDATE` |
| `district` | `total_bio` | `1` | `xgb_hist__l2_d4` (`11-23`) | `expanding_mean` | `35.65%` | `37.48%` | `43.32%` | `43.56%` | **`-0.24 pp`** | `+56.21` | `CONDITIONAL_CANDIDATE` (Base default) |
| `state` | `total_demo` | `7` | `random_forest__d14` (`11-16`) | `expanding_mean` | `46.91%` | `41.28%` | `37.35%` | `39.07%` | **`-1.72 pp`** | `+544.26` | `CONDITIONAL_CANDIDATE` (Base default) |
| `state` | `total_bio` | `1` | `random_forest__d10` (`11-23`) | `dow_median` | `33.91%` | `33.30%` | `46.08%` | `43.70%` | **`+2.38 pp`** | `+959.90` | `BASELINE_PREFERRED` |
| `district` | `total_bio` | `7` | `xgb_hist__l2_d4` (`11-16`) | `dow_median` | `39.72%` | `38.83%` | `47.84%` | `46.13%` | **`+1.71 pp`** | `+33.04` | `BASELINE_PREFERRED` |
| `state` | `total_bio` | `7` | `hist_gbr__l2_d6` (`11-16`) | `dow_median` | `37.55%` | `34.01%` | `54.41%` | `49.81%` | **`+4.59 pp`** | `+1,139.71` | `BASELINE_PREFERRED` |
| `district` | `total_demo` | `7` | `xgb_hist__l1_d4` (`11-16`) | `expanding_mean` | `48.08%` | `46.82%` | `48.56%` | `45.21%` | **`+3.35 pp`** | `+29.44` | `BASELINE_PREFERRED` |

- **National Statistical Reference Baselines (`BASELINE_ONLY`, Dec WAPE):** `total_bio h=1` `41.25%` (`expanding_mean`, `n=25`); `total_bio h=7` `54.15%` (`last_observation`, `n=19`); `total_demo h=1` `26.27%` (`dow_median`, `n=27`); `total_demo h=7` `31.86%` (`expanding_median`, `n=21`).

---

## 2. Phase 6 Anomaly Detection Results

### 2.1 Controlled Synthetic Sensitivity Benchmarks (`Sep–Nov`, Not Real-World Precision/Recall)
*(Explicitly synthetic perturbations injected into pre-December `Nov 10–29` validation trajectories because zero real-world incident labels exist.)*

- **Isolation Forest Candidate Selection (`experiments/phase6/anomaly_models/isolation_forest_candidate_comparison.csv`):**
  - **District `dual_update_core` (`9` features, `c=0.02`, selected):** `Spearman cutoff rho = 0.9581`, `Top-2% Jaccard = 0.6019`, **`synthetic ROC-AUC = 0.9761`**, **`synthetic PR-AUC = 0.6051`**. Outperformed `dual_update_calendar` (`12` features, `PR-AUC = 0.2907`) and `tri_source_full` (`15` features, `PR-AUC = 0.2413`).
  - **State `state_dual_update` (`10` features, `c=0.02`, selected):** `Spearman cutoff rho = 0.9653`, `synthetic ROC-AUC = 0.9268`, `PR-AUC = 0.7255`.
- **Multi-Pillar Score Fusion (`Nov 10–29` Mixed Synthetic Suite: `79` spikes + 7-day sustained steps + cross-decouplings, `n=7,482`):** `combined_score (0.40/0.30/0.30)` achieved highest overall **`ROC-AUC = 0.8353`** (`weekday=0.8210`, `rolling=0.8145`, `iforest=0.7551`, `cusum=0.6721`, `two_window=0.4986`), while `rolling_mad` led sharp single-day spike `PR-AUC` (`0.5149`).
- **Negative Controls (`Nov 10–29` District):** Genuine Sunday `total_demo` produced **`0.00%` (`0/750`)** `HIGH+CRITICAL`; 200-row simulated `biometric_observed=False` outage masking produced **`200/200 NOT_SCORABLE`** and **`0`** alerts.

### 2.2 Pre-December Validation (`Nov 10–29`) vs. Locked December Holdout (`Dec 1–31`, No Refit)

| Period | Grain | Target | Observed / Scorable Pct | `NOT_SCORABLE` | `WATCH` (`% of scorable`) | `HIGH` | `CRITICAL` | `HIGH + CRIT` (`%`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Nov 10–29` Val | `district` | `total_bio` | `8,313 / 11,365` (`73.15%`) | `3,052` | `515` (`6.20%`) | `11` | `8` | `19 (0.23%)` |
| **`Dec 1–31` Holdout** | `district` | `total_bio` | `18,297 / 21,967` (`83.29%`) | `3,670` | `2,493` (`13.63%`) | `26` | `35` | **`61 (0.33%)`** |
| `Nov 10–29` Val | `district` | `total_demo` | `11,301 / 11,365` (`99.44%`) | `64` | `757` (`6.70%`) | `14` | `9` | `23 (0.20%)` |
| **`Dec 1–31` Holdout** | `district` | `total_demo` | `21,013 / 21,967` (`95.66%`) | `954` | `3,757` (`17.88%`) | `21` | `16` | **`37 (0.18%)`** |
| `Nov 10–29` Val | `district` | `total_enroll` | `8,171 / 11,365` (`71.90%`) | `3,194` | `722` (`8.84%`) | `0` | `0` | `0 (0.00%)` |
| **`Dec 1–31` Holdout** | `district` | `total_enroll` | `7,913 / 21,967` (`36.02%`) | **`14,054`** | `827` (`10.45%`) | `0` | `0` | **`0 (0.00%)`** |
| `Nov 10–29` Val | `state` | `total_bio` | `396 / 540` (`73.33%`) | `144` | `19` (`4.80%`) | `0` | `0` | `0 (0.00%)` |
| **`Dec 1–31` Holdout** | `state` | `total_bio` | `900 / 1,044` (`86.21%`) | `144` | `182` (`20.22%`) | `4` | `14` | **`18 (2.00%)`** |
| `Nov 10–29` Val | `state` | `total_demo` | `540 / 540` (`100.00%`) | `0` | `33` (`6.11%`) | `0` | `0` | `0 (0.00%)` |
| **`Dec 1–31` Holdout** | `state` | `total_demo` | `1,007 / 1,044` (`96.46%`) | `37` | `191` (`18.97%`) | `3` | `0` | **`3 (0.30%)`** |
| `Nov 10–29` Val | `state` | `total_enroll` | `395 / 540` (`73.15%`) | `145` | `47` (`11.90%`) | `0` | `0` | `0 (0.00%)` |
| **`Dec 1–31` Holdout** | `state` | `total_enroll` | `391 / 1,044` (`37.45%`) | **`653`** | `34` (`8.70%`) | `0` | `0` | **`0 (0.00%)`** |

- **Isolation Forest Validation vs. Holdout (Frozen Cutoffs):** District `54 / 8,250 (0.65%)` in Nov -> `428 / 18,129 (2.36%)` in Dec; State `0 / 396 (0.00%)` in Nov -> `82 / 899 (9.12%)` in Dec.
- **`POST-HOC` December Forensic Highlight (`2025-12-23`):** `56 / 98` district `bio+demo HIGH+CRITICAL` alerts occurred on Dec 23 during a biometric-only partial outage (`188 / 759` districts, `median = 1.0`, `sum = 289`) while demographic reporting (`756 / 759`, `sum = 349,187`) stayed normal (`16/56` demographic alerts reflected shared dual-update IF spillover + background `CUSUM` drift). See [phase6_7_post_evaluation_robustness_review.md](../reports/phase6_7_post_evaluation_robustness_review.md).

---

## 3. Runtime, Peak Memory & Automated Test Results

| Benchmark / Test Run | Runtime | Peak Memory | Exact Outcome |
|---|---:|---:|---|
| Phase 3 Unified Aggregation & Feature Store | `156.86s` | `926.85 MB` (`tracemalloc`) | `21 / 21` volume reconciliation checks passed |
| Phase 5.3.2 Baseline Evaluation (`12` combos) | `1,852.39s` | `467.86 MB` (`tracemalloc`) | All `12` benchmarks frozen |
| Phase 5.4.2 Batch 2 ML Validation (`240` fits) | `616.86s` | `298.68 MB` (Max RSS) | `20` cutoff models saved & SHA-256 locked |
| Phase 5.4.2 Batch 3 Held-Out Dec Evaluation | `33.65s` | `194.15 MB` (Max RSS) | `69,801` predictions aligned 1-to-1 |
| Phase 6.5 Core Calibration Pipeline | `56.76s` | `318.58 MB` (`tracemalloc`) | `105`-knot CDFs locked pre-December |
| Phase 6.6 Locked December Evaluation | `132.10s` | `507.76 MB` (`tracemalloc`) | All 6 detectors scored without refit |
| Phase 6.7 Post-Evaluation Robustness Audit | `75.56s` | `536.19 MB` (`tracemalloc`) | `7/7` robustness + `16/16` hash checks passed |
| **Phase 6 Regression Suite (`test_phase6_*.py`)** | `106.96s` | — | **`47 passed, 0 failed, 0 skipped`** |
| **Full Repository Suite (`python -m pytest tests/ -v`)** | `497.99s` | — | **`152 passed, 1 failed, 0 skipped`** *(frozen Phase 5.5.2D `3e-14` ULP variance; [details](KNOWN_LIMITATIONS.md))* |
