# Phase 3 Temporal Feature & Calendar Report

- **Generated (UTC):** `2026-12-29T13:15:24.252200+00:00`
- **Calendar Date Span:** `2025-03-01` to `2025-12-31` (`306` calendar days)
- **Calendar Scaffold Rows:** `246,942` (`807` districts x `306` days)
- **Observed District-Days:** `81,446` (32.98%)
- **Unobserved Calendar Gap Rows (kept as NA, not zero):** `165,496`

## Reporting Cadence Observation

The raw operational exports contain sparse monthly snapshots from March–July 2025, **zero reporting dates in August 2025**, and dense near-daily reporting from September–December 2025. Consequently, `lag_1`, `lag_7`, `lag_14`, and strictly shifted `rolling_mean_7`/`rolling_mean_14`/`rolling_std_7`/`rolling_std_14` are computed on the **true contiguous daily calendar** (`shift(1)` excluding date `t`) rather than row-index offsets. Missing historical calendar windows remain `NaN`.

## Non-Null Temporal Feature Coverage (Observed District-Days)

| Target | `lag_1` Non-Null | `lag_7` Non-Null | `lag_14` Non-Null | `rolling_mean_7` Non-Null | `rolling_mean_14` Non-Null |
|---|---:|---:|---:|---:|---:|
| `total_enroll` | 51,707 | 41,896 | 34,662 | 26,007 | 12,696 |
| `total_bio` | 58,993 | 53,061 | 45,458 | 35,048 | 19,226 |
| `total_demo` | 64,813 | 59,230 | 49,328 | 40,698 | 21,273 |

