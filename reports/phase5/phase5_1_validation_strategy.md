# Phase 5.1 Chronological Validation Strategy & Baseline Plan

- **Generated (UTC):** `2026-12-29T16:04:42.748547+00:00`

## 1. Why Random Splits and March–August Data Are Excluded

1. **No random splitting:** Time-series autocorrelation (`acf1 = 0.21–0.60`) causes random splits to leak adjacent calendar days into training.
2. **March–July 2025 excluded from continuous daily training:** Contains only `14` snapshot reporting dates across `153` days (`1` date/month in biometric/demographic) followed by **`0` dates in August (`31`-day blackout)**. Mixing snapshot batches with Sep–Dec daily logs breaks lag scale and stationarity.

## 2. Recommended Evaluation Architecture (`Sep–Dec 2025` Dense Regime)

- **Primary Evaluation Protocol (Expanding-Window Rolling-Origin Evaluation):**
  - **Warmup / Initial Train Window:** `2025-09-01` through `2025-11-09` (`70` calendar days: covers Sep `1–20`, absorbs the `Sep 21–Oct 12` bio/demo outage, and includes `Oct 13–Nov 09` dense post-outage history).
  - **Validation Fold (Hyperparameter & Feature Selection):** Rolling origins across `2025-11-10` through `2025-11-29` (`20` calendar days; `15` observed bio / `19` observed demo days).
  - **Final Held-Out Chronological Test Fold (`Unseen Final Benchmark`):** Rolling origins across `2025-12-01` through `2025-12-31` (`31` calendar days; `26` observed bio / `28` observed demo days; `total_enroll` restricted to sensitivity reporting due to only `11` late-Dec days).
  - **Minimum Pre-Origin History Gate:** At any origin `t`, score/emit a forecast only when the unit has `>= 14` observed source days in the preceding `30` calendar days (`[t-29, t]`) AND the target `y(t+h)` is observed (`notna()`).
  - **Missing-Target Evaluation Rule:** Never treat missing `t+h` dates as `y=0` in loss calculation; evaluate metrics strictly over observed targets and report evaluated-coverage rate (`n_scored / n_calendar_targets`) alongside MAE, RMSE, sMAPE/WAPE, and Bias.

## 3. Baseline Benchmark Suite for Phase 5.2

| Baseline | Formula at Origin `t` -> Target `t+h` | Minimum Requirement | When Appropriate |
|---|---|---|---|
| **Last Observation (Persistence)** | Last observed value on `<= t` (exact `y(t)` when `t` observed) | `>= 1` prior observation | Primary benchmark for `h = 1` autocorrelation |
| **Expanding Historical Median** | `median(y[s <= t])` within training history | `>= 7` observed days `<= t` | Robust benchmark against skewed spikes |
| **Expanding Historical Mean** | `mean(y[s <= t])` within training history | `>= 7` observed days `<= t` | Reference for RMSE-optimizing models |
| **Day-of-Week Historical Median** | `median(y[s <= t, dow(s) == dow(t+h)])` | `>= 3` prior matching weekdays `<= t` | Supported for `total_demo` (and tested on `total_bio`) |
| **Weekly Seasonal Naive (`lag_7`)** | `y(t+h-7)` if `h <= 7` (falls back cleanly when `NaN`) | Direct observation at `t+h-7` | Primary benchmark for `h = 7` weekly cycle |

## 4. Strict Leakage Guardrails for Phase 5.2 Feature Builders

1. **Never pass row-aligned `*_lag_1` or `*_rolling_*_7`/`_14` to `h > 1` models:** Phase 3 lags are relative to row date `t+h`, so `lag_1(t+7) = y(t+6)` leaks future data; always re-anchor features at `<= origin t`.
2. **Never pass `district_summary_features.parquet`, `district_reporting_days`, or `district_active_days`:** All encode full-period `Mar–Dec` totals/coverage.
3. **Exclude contemporaneous covariates on target date `t+h`:** `active_pincodes`, ratios, age shares, and cross-source observed flags on `t+h` must be dropped or lagged `>= h` from origin `t`.
4. **Fit all scalers, target encoders, and summary priors strictly inside `<= t` / training window.**
