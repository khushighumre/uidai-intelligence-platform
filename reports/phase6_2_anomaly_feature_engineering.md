# Phase 6.2 — Causal Anomaly Feature Engineering Report

- **Phase:** `6.2` (Data Preparation & Causal Feature Engineering Only — Zero Detectors Implemented, Zero Models Trained)
- **Date:** `2026-12-30`
- **Development Window Verified:** `2025-09-01` to `2025-11-30` (`max observed = 2025-11-29`, `december_data_accessed = False`)

---

## 1. Created Code & Test Modules

1. [src/anomaly_detection/__init__.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/__init__.py) — Package exports for Phase 6.2 data preparation and causal feature engineering.
2. [src/anomaly_detection/data_prep.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/data_prep.py) — Selective Parquet column projection (`21/69` district columns, `18/64` state columns), PyArrow `date` predicate pushdown strictly inside `[2025-09-01, 2025-11-30]`, Phase 5.1 governance join (`forecast_eligibility_summary.csv`), explicit exclusion of leaky full-period summary columns, and `float32` / `NaN != 0.0` normalization.
3. [src/anomaly_detection/feature_builder.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/feature_builder.py) — Vectorized NumPy `sliding_window_view` and stride-7 weekday feature generator computing strictly backward-looking `[t - W, t - 1]` medians, MADs, counts, deviations, trends, source-gated cross-category ratios, per-active-pincode intensity, and district-relative-to-parent-state peer features.
4. [tests/test_phase6_2_anomaly_features.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase6_2_anomaly_features.py) — `7` deterministic synthetic and real-development-slice verification tests.

---

## 2. Data Provenance & Development Cohort Coverage (`Sep 1 – Nov 30`)

| Source Asset | Projection & Filter | Development Counts (`2025-09-01 .. 2025-11-29`) | Notes |
|---|---|---|---|
| [district_daily_features.parquet](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/feature_store/district_daily_features.parquet) | `21` columns (`filters: 2025-09-01 <= date <= 2025-11-30`) | `54,753` total dev rows (`803` districts); **`53,203` rows (`759` Tier-1 `sufficiently_observed` districts)** | `44` excluded districts appeared in Sep–Nov (`1,550` rows); remaining `4/48` canonical excluded districts had `0` rows in Sep–Nov. |
| [state_daily_features.parquet](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/feature_store/state_daily_features.parquet) | `18` columns (`filters: 2025-09-01 <= date <= 2025-11-30`) | **`2,563` rows (`36` states/UTs)** | All `36` states `cohort_eligible = True` (`eligible_state_pooled`). |
| [forecast_eligibility_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/forecasting/forecast_eligibility_summary.csv) | `5` governance columns | `844` units (`759` eligible districts, `48` excluded districts, `36` states, `1` national) | Authoritative cohort filter (`tier1_only=True` default). |
| [district_summary_features.parquet](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/feature_store/district_summary_features.parquet) | **Excluded** | `0` columns loaded | `FORBIDDEN_FULL_PERIOD_COLUMNS` guard rejects `bio_daily_mean`, `district_reporting_days`, `total_operations`, etc. |

---

## 3. Engineered Causal Feature Inventory & Mathematical Definitions

Every derived feature operates on a true contiguous daily calendar grid per `(geography_level, geography_id)` so `W`-day windows represent exact calendar intervals regardless of missing dates (`NaN`). **Current observation `y_t` never enters any historical rolling or weekday statistic (`upper bound = t - 1`).**

### 3.1 Rolling Temporal & Source-Quality Features (Per Target `T in {total_bio, total_demo, total_enroll}`, Prefix `p in {bio, demo, enroll}`)

- `{p}_trailing_7d_median`, `{p}_trailing_14d_median`, `{p}_trailing_28d_median`:
  $\text{median}(\{y_s : s \in [t-W, t-1],\; y_s \text{ observed}\})$, masked as `NaN` when count $< \text{min\_obs}$ (`3`, `5`, `10` respectively).
- `{p}_trailing_14d_mad`, `{p}_trailing_28d_mad`:
  $\text{median}(|y_s - \tilde{m}_{W,t}| : s \in [t-W, t-1],\; y_s \text{ observed})$ (`min_obs = 5`, `10`).
- `{p}_trailing_7d_obs_count`, `{p}_trailing_14d_obs_count`, `{p}_trailing_28d_obs_count`: Count of valid observed days in `[t-W, t-1]`.
- `{p}_hist_sufficiency_flag`: Boolean indicator (`trailing_28d_obs_count >= 10`).
- `biometric_observed`, `demographic_observed`, `enrolment_observed`, `observed_source_count`, `all_sources_observed`, `any_source_missing`, `pincode_multi_state_count`: Preserved source coverage & border-pincode flags.

### 3.2 Calendar & Weekday-Stratified Causal Features

- `day_of_week` (`0..6`), `is_weekend` (`bool`).
- `{p}_dow_hist_median`, `{p}_dow_hist_mad`, `{p}_dow_hist_obs_count`: Computed over prior matching-weekday dates $\{t - 7k : 1 \le k \le 8,\; y_{t-7k} \text{ observed}\}$ (`min_obs_dow = 2`).

### 3.3 Causal Change & Historical Trend Features

- `{p}_abs_dev_28d` $= y_t - \tilde{m}_{28, t}$; `{p}_abs_dev_dow` $= y_t - \tilde{m}_{\text{dow}, t}$.
- `{p}_rel_dev_28d` $= (y_t - \tilde{m}_{28, t}) / (\tilde{m}_{28, t} + 1.0)$ (safe smoothed denominator preserving finite output when baseline median $= 0.0$ and `NaN` when missing).
- `{p}_log1p_dev_28d` $= \ln(1 + y_t) - \ln(1 + \tilde{m}_{28, t})$; `{p}_log1p_dev_dow` $= \ln(1 + y_t) - \ln(1 + \tilde{m}_{\text{dow}, t})$.
- `{p}_short_vs_long_median_diff` $= \tilde{m}_{7, t} - \tilde{m}_{28, t}$ (strictly historical `[t-7, t-1]` vs `[t-28, t-1]`, excluding `y_t`).
- `{p}_short_vs_long_log1p_trend` $= \ln(1 + \tilde{m}_{7, t}) - \ln(1 + \tilde{m}_{28, t})$.

### 3.4 Guarded Cross-Category & Geographic Features

- **Cross-category ratios (strictly source-gated):**
  - `cross_bio_to_demo_log_ratio` $= \ln(1 + \text{total\_bio}_t) - \ln(1 + \text{total\_demo}_t)$ (`biometric_observed & demographic_observed`, else `NaN`), plus `*_28d_median`, `*_28d_mad`, `*_dev_28d` (`min_obs_cross_28d = 10`).
  - `cross_bio_to_enroll_log_ratio` & `cross_demo_to_enroll_log_ratio` (+ `28d` median/MAD/dev) computed **strictly** when `all_sources_observed == True`, remaining `NaN` on partial-source days.
- **Per-active-pincode intensity:**
  - `{p}_per_active_pincode` $= y_t / \text{active\_pincodes\_source}_t$ (`district` uses source-specific `active_pincodes_{bio,demo,enroll}`, `state` uses `active_pincodes`, guarded `*_observed & pincodes > 0`), paired with causal `[t-28, t-1]` `*_28d_median` and `*_log1p_dev_28d`.
- **District-vs-parent-state peer shares (`district` frame only, `18` columns):**
  - `{p}_parent_state_val`, `{p}_district_share_of_state` $= y_{d,t} / \text{state\_y}_{s,t}$, `{p}_district_hist_share_28d_median`, `{p}_district_hist_share_28d_mad`, `{p}_district_share_rel_dev_28d`, `{p}_district_share_log1p_dev_28d`.

---

## 4. Measured Outputs, Coverage, Runtime & Memory (`Sep 1 – Nov 30`)

| Metric | District Tier-1 Output | State Output |
|---|---:|---:|
| **Shape (`rows x cols`)** | `(53,203, 121)` | `(2,563, 100)` |
| **Derived Causal Features** | `99` | `81` |
| **Data Prep Runtime / Peak RAM** | `1.8501 s` / `39.63 MB` (combined) | `1.8501 s` / `39.63 MB` (combined) |
| **Feature Build Runtime / Peak RAM** | `18.8521 s` / `118.06 MB` (combined) | `18.8521 s` / `118.06 MB` (combined) |
| **DataFrame Footprint** | `23.14 MB` (`float32` numerics) | `0.90 MB` (`float32` numerics) |
| **`bio_trailing_28d_median` Coverage** | `37,209 / 53,203` (`69.94%`) | `1,834 / 2,563` (`71.56%`) |
| **`demo_trailing_28d_median` Coverage** | `37,874 / 53,203` (`71.19%`) | `1,841 / 2,563` (`71.83%`) |
| **`enroll_trailing_28d_median` Coverage** | `44,563 / 53,203` (`83.76%`) | `2,185 / 2,563` (`85.25%`) |
| **`bio_dow_hist_median` / `demo_dow_hist_median`** | `79.57%` / `79.88%` | `—` (`>= 2` prior weekdays) |
| **`cross_bio_to_demo_log_ratio_28d_median`** | `37,048 / 53,203` (`69.64%`) | `1,832 / 2,563` (`71.48%`) |
| **`bio_district_hist_share_28d_median`** | `37,209 / 53,203` (`69.94%`) | N/A (state grain only) |

---

## 5. Phase 5 Forecast Residual Feature Feasibility (No Retraining Performed)

Inspection of [baseline_validation_predictions.parquet](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/baselines/baseline_validation_predictions.parquet) (`142,370` rows) and [ml_validation_predictions.parquet](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/ml/ml_validation_predictions.parquet) (`341,256` rows), along with [src/decision_layer/](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/engine.py), confirms clean causal forecast-residual join feasibility in Phase 6.3:

1. **Exact Join Key:** `(geography_level, geography_id, target_name, forecast_horizon, target_date == date)` paired strictly with `forecast_origin_date == date - h` and verified `training_cutoff_date <= forecast_origin_date`.
2. **Eligibility & Artifact Integrity Filter:** Only predictions where `eligible_origin == True`, `prediction_available == True` / `forecast_status in {"GENERATED_ML", "GENERATED_BASELINE"}`, and artifact SHA-256 passes `verify_and_load_combination_artifact` may enter residual computation (`total_bio` & `total_demo` at `h=1`, `h=7`).
3. **Zero Future-Forecast Contamination:** Residuals at date `t` use `y_t - y_hat_{t | origin=t-h}`, normalized exclusively against causal `[t-28, t-1]` residual median and MAD (`excluding r_t`), preventing positive ML bias (`+7.69` to `+537.59`) from distorting error magnitudes and preventing Phase 5 selection cutoffs or held-out predictions from leaking backward.

---

## 6. Automated Test Results & Leakage Verification

Executed `python -m pytest tests/test_phase6_2_anomaly_features.py -v`:

- **Result:** `7 passed, 0 failed, 0 skipped` in `49.92s` (`0` warnings):
  - `test_rolling_window_and_current_observation_isolation` — `PASSED`
  - `test_no_future_data_leakage_and_exact_mad` — `PASSED`
  - `test_causal_weekday_grouping` — `PASSED`
  - `test_missing_source_handling_genuine_zero_preservation_and_gaps` — `PASSED`
  - `test_district_state_isolation_and_parent_state_shares` — `PASSED`
  - `test_december_july_and_forbidden_columns_blocked` — `PASSED`
  - `test_real_sep_nov_pipeline_memory_determinism_and_zero_december` — `PASSED`

---

## 7. Known Limitations

1. **Initial Sep Warmup Unavailability:** Requiring `>= 10` prior observations in `[t-28, t-1]` and `>= 2` prior matching weekdays leaves initial September dates (`~Sep 1–14`) as `NaN` reference features (~`20%–33%` of Sep–Nov rows).
2. **`state_daily_features.parquet` Union Pincodes:** State rows expose union `active_pincodes` rather than separate per-source pincode counts (`active_pincodes_bio/demo/enroll` exist at district grain only).
3. **`48` Excluded Districts (`44` Observed in `Sep–Nov`):** Excluded districts have fragmented history unsuitable for primary peer baselines (`tier1_only=True` filters cleanly to `759` districts).
4. **No Population Denominators or Detectors Yet:** Per Phase 6.2 scope, no anomaly detector thresholds, `IsolationForest`, `CUSUM`, or severity scores have been implemented.
