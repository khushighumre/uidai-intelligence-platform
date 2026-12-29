# Phase 5.2 Leakage-Safe Forecasting Framework Report

- **Generated (UTC):** `2026-12-29T16:13:36.911371+00:00`
- **Scope:** Data pipeline, origin-aware feature engineering, split generation, stateless baseline interfaces, and metrics ONLY (**no baseline or ML models trained**).
- **Build Runtime:** `19.34s` | **Peak Traced Memory:** `391.19 MB`

## 1. Framework Modules (`src/forecasting/`)

- `dataset_builder.py`: Selective Parquet loading (`data/processed/feature_store/`), Sep–Dec cohort filtering, horizon pair construction (`h=1`, `h=7`), per-origin `>= 14 / 30d` history gating, and manifest exports.
- `feature_engineering.py`: Strictly causal origin-`t` feature calculation (`hist_at_t`, `hist_at_t_minus_1/_7/_14`, `trailing_7d_*`, `trailing_14d_*`, `trailing_30d_obs_count`, `last_obs_value`, `days_since_last_obs`, plus deterministic target-date calendar attributes).
- `split_generator.py`: Explicit origin/target split labeling (`train_initial`, `validation`, `boundary_gap`, `test`, `out_of_study_range`) and expanding-window mask (`target_date <= eval_origin_date`).
- `baselines.py`: Stateless interfaces (`LastObservationBaseline`, `ExpandingMeanBaseline`, `ExpandingMedianBaseline`, `DayOfWeekMedianBaseline`, `SeasonalNaiveLag7Baseline`) enforcing `history <= forecast_origin_date`.
- `metrics.py`: `MAE`, `RMSE`, `WAPE` (explicit zero-denominator protection), `forecast_coverage_rate_pct`, grouped metrics, and per-geography error aggregation.

## 2. Dataset Row Schema (`34` Columns)

`geography_level, geography_id, forecast_origin_date, target_date, forecast_horizon, target_name, target_value, target_observed, eligible_origin, exclusion_reason, origin_split, target_window, target_in_study_range, is_cross_boundary_target, hist_at_t, hist_at_t_minus_1, hist_at_t_minus_7, hist_at_t_minus_14, trailing_7d_mean, trailing_7d_median, trailing_7d_std, trailing_7d_obs_count, trailing_14d_mean, trailing_14d_median, trailing_14d_obs_count, trailing_30d_obs_count, last_obs_value, days_since_last_obs, origin_day_of_week, origin_month, origin_is_weekend, target_day_of_week, target_month, target_is_weekend`

## 3. Cohort Eligibility Summary (`Sep–Dec 2025`)

- **National:** `1 / 1` eligible (`ALL_INDIA`: `101` union days, `84` bio, `90` demo).
- **State:** `36 / 36` states/UTs eligible (`77–84` bio days, `85–90` demo days).
- **District:** **`759 / 807` eligible** (`sufficiently_observed`: union >= 80, bio >= 60, demo >= 60).
  - Excluded districts (`48`): `19` `limited_observations`, `18` `highly_intermittent`, `11` `insufficient_observations`.

## 4. Eligible Forecasting Rows by Target, Horizon, and Grain

| Target | Horizon | Grain | Entities | Candidate Rows | Eligible Origins (`>=14/30d`) | Out-of-Range (`>Dec 31`) | Scorable Observed Targets | Observed Zeros |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `total_bio` | `h=1` | `district` | 759 | 92,598 | 66,270 | 759 | 39,968 | 0 |
| `total_bio` | `h=1` | `national` | 1 | 122 | 89 | 1 | 56 | 0 |
| `total_bio` | `h=1` | `state` | 36 | 4,392 | 3,188 | 36 | 1,967 | 0 |
| `total_bio` | `h=7` | `district` | 759 | 92,598 | 66,270 | 5,313 | 31,578 | 0 |
| `total_bio` | `h=7` | `national` | 1 | 122 | 89 | 7 | 45 | 0 |
| `total_bio` | `h=7` | `state` | 36 | 4,392 | 3,188 | 252 | 1,570 | 0 |
| `total_demo` | `h=1` | `district` | 759 | 92,598 | 67,104 | 759 | 46,329 | 0 |
| `total_demo` | `h=1` | `national` | 1 | 122 | 89 | 1 | 62 | 0 |
| `total_demo` | `h=1` | `state` | 36 | 4,392 | 3,197 | 36 | 2,226 | 0 |
| `total_demo` | `h=7` | `district` | 759 | 92,598 | 67,104 | 5,313 | 38,061 | 0 |
| `total_demo` | `h=7` | `national` | 1 | 122 | 89 | 7 | 51 | 0 |
| `total_demo` | `h=7` | `state` | 36 | 4,392 | 3,197 | 252 | 1,831 | 0 |
