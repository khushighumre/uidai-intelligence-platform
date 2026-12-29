# Phase 5.2 Leakage Prevention & Origin-Feature Engineering Report

- **Generated (UTC):** `2026-12-29T16:13:36.911371+00:00`

## 1. Core Design Principle

Every feature vector attached to `(geography_id, forecast_origin_date=t, target_date=t+h)` is computed **once at forecast origin `t`** over the contiguous `122`-day daily calendar panel `[2025-09-01, 2025-12-31]` prior to horizon expansion (`h=1`, `h=7`). Consequently:
1. **No target-row lag leakage (`h > 1`):** Phase 3's row-aligned `total_bio_lag_1` on `t+7` equals `y(t+6)` and was **never used**. Instead, `hist_at_t` is `y(t)`, `hist_at_t_minus_1` is `y(t-1)`, and `trailing_7d_*` summarizes `[t-6, t]` regardless of whether `h=1` or `h=7`.
2. **Contiguous calendar validation:** `build_origin_features` asserts daily spacing `step == 1` within every geography before shifting/rolling so calendar gaps are never compressed into row-index shifts.
3. **Strict causal persistence (`last_obs_value`):** Uses groupwise backward/self `ffill()` up to `t` alongside explicit `days_since_last_obs`; missing `t` in `hist_at_t` and rolling windows remains `NaN` (never zero-filled).
4. **Full-period static summary exclusion:** `district_summary_features.parquet` statistics, `district_reporting_days`, and contemporaneous target-date ratios/shares/pincodes are completely excluded from feature construction.
5. **Expanding-window target cutoff (`get_expanding_training_mask`):** A historical supervision pair `(u, u + h)` may enter training when forecasting at `eval_origin = t` **only if `u + h <= t`** (`target_observed == True`), blocking all future and cross-boundary targets.
6. **Seasonal Naive lag-7 exactness (`SeasonalNaiveLag7Baseline`):** Inspects exact anchor `target_date - 7 days` within history `<= t` (`origin - 6 days` for `h=1`, `origin` for `h=7`) and returns status `missing_lag_7_anchor` (`NaN`) rather than substituting another lag when absent.
