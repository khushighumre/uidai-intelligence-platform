# Phase 5.1 Forecasting Feasibility Report

- **Generated (UTC):** `2026-12-29T16:04:42.748547+00:00`
- **Scope:** Feasibility assessment, target design, leakage audit, and chronological validation plan ONLY (no models trained).
- **Runtime:** `19.52s` | **Peak Traced Memory:** `72.98 MB`

## 1. Executive Temporal Coverage Findings

| Regime | National Union Days (`obs / cal`, %) | Longest Missing Run | Biometric Days | Demographic Days | Enrolment Days | Assessment |
|---|---:|---:|---:|---:|---:|---|
| Full Mar–Dec 2025 | 115/306 (37.6%) | 61 days | 89 | 95 | 92 | Inhomogeneous combination; must not be modeled as one continuous daily series |
| Sparse Mar–Jul 2025 | 14/153 (9.2%) | 30 days | 5 | 5 | 13 | Monthly snapshot batches only (14 union dates / 153 days); exclude from daily lags |
| August 2025 Gap | 0/31 (0.0%) | 31 days | 0 | 0 | 0 | 0 reporting dates across all sources; complete 31-day outage |
| Dense Sep–Dec 2025 | 101/122 (82.8%) | 12 days | 84 | 90 | 79 | Primary usable window for short-horizon forecasting despite clustered multi-day gaps |

- **Missingness vs. Zero Activity:** Across `Sep–Dec 2025`, unobserved dates (`21/122` union, `38/122` biometric, `32/122` demographic, `43/122` enrolment nationally) represent absent API/export reporting, whereas observed zeros on `total_bio` and `total_enroll` are `0.00%` (`6/69,429` for `total_demo`). Unobserved calendar days are preserved strictly as `NaN` and must never be zero-filled.

## 2. Forecasting Granularity Assessment (Sep–Dec 2025 Window)

- **National (`1` aggregate series):** `101/122` union days (`84` biometric, `90` demographic, `79` enrolment). Viable **only for simple baselines and low-parameter statistical models**; `< 90` observations cannot support deep or high-dimensional nonlinear trees without severe overfitting risk.
- **State (`36` canonical states/UTs):** `93–101` union days per state (`median = 101`), `77–84` biometric days (`median = 83`), `85–90` demographic days (`median = 90`), `61–79` enrolment days (`median = 79`). All `36` states have `>= 60` bio and demo days (`tier = feasible_pooled_or_hierarchical`), making **pooled global/panel forecasting across the 36 states** substantially better powered than 36 isolated single-state regressions.
- **District (`807` canonical state-district pairs):** Classified via explicit Sep–Dec criteria:
  - **`sufficiently_observed`** (`union >= 80`, `bio >= 60`, `demo >= 60`): **`759` districts** (`94.1%`). Eligible for Phase 5.2 pooled district forecasting of `total_bio` and `total_demo`.
  - **`limited_observations`** (`union 60–79` or one primary update source `< 60`): **`19` districts**. Include only in secondary sensitivity/global pooling checks.
  - **`highly_intermittent`** (`union 20–59`): **`18` districts**. High gap fraction breaks rolling features; exclude from primary evaluation.
  - **`insufficient_observations`** (`union < 20`): **`11` districts**. Excluded from time-series forecasting.

## 3. Forecast Horizon Feasibility (Sep–Dec 2025)

| Horizon | National `(t, t+h)` Pairs (`bio / demo / enroll`) | History & Missingness Impact | Weekly Pattern Evaluable? | Verdict |
|---|---:|---|---|---|
| 1 day ahead (`h = 1`) | `76` / `84` / `72` | Direct 1-step transition; Phase 3 row lags align safely (`lag_1(t+1)=y(t)`), though clustered outages still drop `(t, t+1)` pairs. | Yes (`day_of_week` + `lag_7` covariates) | **Primary Horizon** |
| 7 days ahead (`h = 7`) | `63` / `70` / `58` | 15–21 fewer pairs than `h=1`; `lag_1..lag_6` and 7-day rolling stats on row `t+7` MUST be masked or re-shifted to origin `<= t`. | Yes (direct same-weekday lag `y(t) -> y(t+7)`) | **Secondary Conditional Horizon** |
| 14 days ahead (`h = 14`) | `46` / `56` / `42` | Drops to `42–56` national pairs (~35–40% loss vs `observed_days`); after 14-day warmup too few independent origins remain. | Weak (only ~2–4 non-overlapping 14-day blocks) | Exploratory Only (Not Recommended) |
| 30 days ahead (`h = 30`) | `34` / `42` / `27` | Only `27–42` overlapping pairs inside 122 days (`<= 1–2` non-overlapping months); zero annual seasonality reference. | No | **Not Defensible — Reject** |

## 4. Leakage Audit Summary & Feature Policy

- Audited `102` distinct columns across all five Phase 3 feature-store tables (see [feature_availability_audit.csv](file:///C:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/forecasting/feature_availability_audit.csv)).
- Identified **`70` critical leakage columns** (contemporaneous target-day volumes/shares/ratios/flags and full-study `Mar–Dec` static summaries like `district_reporting_days` and `district_summary_features` statistics) and **`88` columns requiring origin re-shifting** when predicting `h > 1`.
- Key rule: `total_*_lag_1` and `total_*_rolling_mean_7`/`_14` on target row `t + h` are safe **only at `h = 1`**; multi-step `h = 7` models must compute all lags/rollings strictly relative to forecast origin `<= t`.

## 5. Recommended Phase 5.2 Baseline Plan (No Complex Models Before Benchmarks)

1. **Last-observation baseline (`Persistence / Naive`):** Last non-missing observation `y(t)` at origin `t` (with gap-mask awareness for `h=1`).
2. **Historical median baseline (expanding within training window `<= t`):** Robust against outlier spikes (`skew ~ 3.1–4.4` across districts).
3. **Historical mean baseline (expanding within `<= t`):** Included strictly as RMSE reference alongside MAE/median baseline.
4. **Day-of-week historical median (`DOW-Median`):** Supported specifically for `total_demo` (`66` weekday / `24` weekend national days in Sep–Dec and significant `+111k` weekday effect in Phase 4.4); also test across `total_bio`.
5. **Weekly seasonal naive (`Seasonal Naive, lag_7`):** Use `y(t)` when `h = 7` (or `y(t+1-7)` when `h = 1`) whenever `t-6` or `t` is observed, falling back cleanly without zero-imputation when missing.

## 6. Final Decision Gate (Explicit Phase 5.1 Conclusions)

| Decision Gate Question | Explicit Decision | Quantitative Justification |
|---|---|---|
| **1. Is national forecasting feasible?** | **Conditionally Yes (Baselines / Simple Linear Models Only)** | `84` bio and `90` demo days in Sep–Dec support baseline & light parametric comparison via rolling-origin evaluation; too short (`~50–70` post-warmup origins) for deep/complex tree architectures. |
| **2. Is state-level forecasting feasible?** | **Yes (via Pooled State Panel)** | All `36` states have `77–84` bio and `85–90` demo days in Sep–Dec (`36 x ~80+` panel observations support pooled models benchmarked against state-level baselines). |
| **3. Is district-level forecasting feasible?** | **Restricted Yes (759 / 807 Districts Tier 1)** | `759` Tier 1 districts meet `union >= 80` and `bio/demo >= 60`; `29` intermittent/sparse districts lack usable continuity. Pooled global panel required. |
| **4. Which target variables should proceed?** | **Primary: `total_bio`, `total_demo`. Conditional: `total_enroll` (non-Dec/rolling). Reject primary: `total_operations`, `age_18_greater`.** | `total_bio` & `total_demo` have `~0%` zeros and `26–28/31` Dec days; `total_enroll` misses `20/31` Dec days; `total_operations` is confounded by missing sources; `age_18_greater` has `73.96%` zeros at district grain. |
| **5. Which geographic units should proceed?** | **Primary: `36` States (pooled) & `759` Tier-1 Districts + National baseline reference** | Excludes intermittent/sparse district tail from primary benchmark metrics while reporting excluded-tier share transparently. |
| **6. Which forecast horizon should be primary?** | **Primary: `h = 1` day ahead; Secondary: `h = 7` days ahead** | `h=1` retains `76` bio / `84` demo national pairs (`>52k–64k` district `lag_1`); `h=7` preserves weekday cadence (`63–70` national pairs); `h=14`/`h=30` lack non-overlapping evaluation blocks. |
| **7. What minimum history should be required?** | **Cohort eligibility: `>= 60` source days in Sep–Dec (`>= 80` union); Per-origin prediction history: `>= 14` observed days in `[t-29, t]` prior to origin `t`** | Prevents training/evaluating on March–July sparse snapshots and ensures rolling/DOW baselines have meaningful pre-origin history despite 1–2 week outages. |
| **8. Is the available data sufficient for chronological evaluation?** | **Yes for short-horizon expanding/rolling-origin evaluation (`Oct 15–Dec 31` across `Sep–Dec`), NO for fixed long-horizon `h=30` splits or annual seasonality** | Post-`Oct 12` outage leaves dense daily coverage (`Oct 13–Dec 31`, ~`79` cal days) for `total_bio`/`total_demo` rolling origins; `total_enroll` remains severely constrained in Dec (`11` days). |
