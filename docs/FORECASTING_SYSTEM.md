# Forecasting System & Decision Layer (Phases 5.1 – 5.5.2)

This document details target design, chronological leakage prevention, ML feature engineering, statistical baselines vs. supervised ML training, held-out December evaluation, and the Phase 5.5 fail-closed decision layer.

Back to [README](../README.md) | Source consolidation: [PHASE_5_CONSOLIDATED_FORECASTING_RESEARCH_REPORT.md](../reports/PHASE_5_CONSOLIDATED_FORECASTING_RESEARCH_REPORT.md).

---

## 1. Feasibility Scope & Geographic Eligibility (`Phase 5.1`)

Empirical inspection (`src/analysis/forecasting_feasibility.py`) revealed four distinct reporting regimes across `2025-03-01` to `2025-12-31` (`115 / 306` active union days):
- **Mar–Jul 2025 (`14/153` days) & Aug 2025 (`0/31` days):** Excluded (sparse monthly snapshots and 31-day outage).
- **Sep–Dec 2025 (`101/122` days):** Selected dense study window.
- **Approved Targets & Horizons:** `total_bio` and `total_demo` at horizons `h=1` (primary) and `h=7` (conditional). `total_enroll` (`20/31` missing December calendar days) and `total_operations` (multi-source outage confounding) were excluded from Phase 5 ML.
- **Cohort Eligibility (`data/processed/forecasting/forecast_eligibility_summary.csv`):**
  - `district`: **`759`** `sufficiently_observed` (`>= 80` union days, `>= 60` bio & demo days); `48` excluded.
  - `state`: **`36`** `eligible_state_pooled`.
  - `national`: **`1`** `eligible_national_reference` (baseline-only; barred from standalone ML).

---

## 2. Dataset Construction & Leakage Controls (`Phase 5.2 – 5.2.2`)

`src/forecasting/dataset_builder.py`, `feature_engineering.py`, and `split_generator.py` assemble the **`(388,448 × 36)`** chronological forecasting panel:

- **Origin History Gate (`>= 14 / 30d`):** Only origins `t` with at least `14` observed target values in `[t-29, t]` receive `eligible_origin == True`.
- **Missing-vs-Zero Semantics:** Unobserved targets (`130,601` rows) stay `pd.NA` (`target_observed == False`); `10` genuine zero counts remain valid observations (`target_observed == True`).
- **`h=7` Boundary Purge:** Validation origins `2025-11-24..2025-11-29` target `2025-12-01..2025-12-06` at `h=7`. Phase 5.2.1 tagged **`9,552`** overlapping rows (`9,496` observed December targets) as `effective_split == 'validation_purged_dec_overlap'`, guaranteeing `0` validation/test target overlap (`get_validation_eval_mask` = `28,474` rows; `get_test_eval_mask` = `69,893` rows).
- **26-Predictor Causal Schema (`src/forecasting/ml_features.py`):**
  - `20` causal origin numerics (`hist_at_t`, `hist_at_t_minus_1`, `hist_at_t_minus_7`, `hist_at_t_minus_14`, `trailing_{7d,14d}` mean/median/std/counts, `trailing_30d_obs_count`, `last_obs_value`, `days_since_last_obs`, `origin_day_of_week`, `target_day_of_week`, `hist_at_t_is_observed`, `hist_at_t_minus_7_is_observed`, `trailing_7d_vs_14d_ratio`, `target_day_of_month`).
  - `4` boolean calendar flags (`origin_is_weekend`, `target_is_weekend`, `target_is_month_start`, `target_is_month_end`).
  - `2` categorical identifiers (`parent_state`, `geography_id`).
  - Explicitly blocks full-period district summaries (`district_reporting_days`), future `t+h` predictors, Phase 3 `*_lag_1` columns (unsafe at `h=7`), and `origin_month` / `target_month` (out-of-domain step change on `month == 12`).
  - Runtime guards reject duplicate 5-column identities, fractional/`uint64`/`UInt64` out-of-range horizons, and `+/-inf` values while keeping legitimate `NaN` lags intact (`Batch 1.1`–`1.1.3`).

---

## 3. Models Evaluated & Frozen Selections (`Phase 5.3.2 – 5.4.2`)

- **Five Statistical Baselines (`src/forecasting/baselines.py`):** `last_observation`, `expanding_mean`, `expanding_median`, `dow_median`, `seasonal_naive_lag7` (emits `NaN` cleanly without substitution when `target_date - 7d` is missing). Selected via minimum common-cohort validation WAPE subject to `coverage >= 90%` (which excluded `seasonal_naive_lag7` on `total_demo` due to `62.2%–78.6%` validation coverage).
- **Twelve Supervised ML Configs (`src/forecasting/ml_models.py`, `ml_training.py`):** `ridge_raw`, `ridge_log1p` (`TransformedTargetRegressor`), `hist_gbr`, `random_forest` (`d10`, `d14`), and `xgb_hist` (`l1`/`l2`, `d4`). Fitted across `240` chronological cutoff slices (`2025-11-09`, `2025-11-16`, `2025-11-23`; zero December access), freezing **`8` pooled configurations** (`20` `.joblib` artifacts under `experiments/phase5/ml/artifacts/`).
- **`ridge_log1p` Exclusion:** Linear extrapolation between unlogged level predictors and `log1p(y)` produced exponential `expm1` blow-ups (`WAPE > 100%–1,200,000%`), correctly rejected during Stage 1 validation (`phase5_4_2_batch2_final_audit.md`).

---

## 4. Phase 5.5 Decision Layer (`src/decision_layer/`)

Because held-out December evaluation (`69,801` aligned rows, `100%` coverage) showed frozen ML beating frozen baselines in **`4/8`** combinations while losing on **`4/8`** combinations with universal positive bias (`+7.69` to `+1,139.71`), Phase 5.5 (`configs/phase5_5_decision_policy.yaml`, `proposed_design_only`, `is_production_active = false`) implements deterministic hybrid routing:

| Combination | Routing Status | Active Policy Route |
|---|---|---|
| `district \| total_demo \| h=1` | `ML_CANDIDATE` | `random_forest__d10` (`ml`) |
| `state \| total_demo \| h=1` | `ML_CANDIDATE` | `xgb_hist__l2_d4` (`ml`) |
| `district \| total_bio \| h=1` | `CONDITIONAL_CANDIDATE` | `expanding_mean` (`conservative_baseline` default; ML shadow opt-in) |
| `state \| total_demo \| h=7` | `CONDITIONAL_CANDIDATE` | `expanding_mean` (`conservative_baseline` default; ML shadow opt-in) |
| `state \| total_bio \| h=1` | `BASELINE_PREFERRED` | `dow_median` (`baseline`) |
| `district \| total_bio \| h=7` | `BASELINE_PREFERRED` | `dow_median` (`baseline`) |
| `state \| total_bio \| h=7` | `BASELINE_PREFERRED` | `dow_median` (`baseline`) |
| `district \| total_demo \| h=7` | `BASELINE_PREFERRED` | `expanding_mean` (`baseline`) |
| `national \| total_bio/demo \| h=1/7` | `BASELINE_ONLY` | Phase 5.3.2 national baseline (`ml` triggers `UNSUPPORTED_NATIONAL_ML`) |

- **Output Contract (`output_contract.py`):** Enforces `24` canonical fields, `6` hard cross-field validation rules, `16` verified abstention codes, live `.joblib` + manifest SHA-256 verification (`artifact_verifier.py`), and `uncertainty_status = UNAVAILABLE_NOT_CALIBRATED` (null bounds). See [phase5_5_2_decision_layer_integrated_validation.md](../reports/phase5_5_2_decision_layer_integrated_validation.md).
