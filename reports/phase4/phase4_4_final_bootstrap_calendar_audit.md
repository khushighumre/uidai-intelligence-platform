# Phase 4.4 Final Bootstrap and Calendar Audit Report

**Audit Date:** 2026-12-29  
**Scope:** Resolve two methodological/calendar issues identified in Phase 4.3 (`p_eq` vs. `p_sym` CI duality and the `90`-day vs. `91`-day December-exclusion calendar boundary) without redesigning Phase 4 or modifying Phase 1–3 artifacts.

---

## Issue 1: Equal-Tailed vs. Symmetric-Tail Bootstrap P-Values and Confidence Intervals

### 1.1 Exact Distinction and Duality Mismatch Identified in Phase 4.3
Under `e_mean* = b* - mean(b*)` (`L = 7`, `B = 2,000`, `seed = 42`):
- **Equal-tailed inference (`p_eq`, `CI_eq`):**
  - Equal-tailed 95% confidence interval:
    `CI_eq = [obs_diff - Q_97.5(e_mean*), obs_diff - Q_2.5(e_mean*)]`
  - Matching equal-tailed two-sided p-value:
    `p_eq = min(1.0, 2 * min((sum(e_mean* >= obs_diff) + 1)/(B + 1), (sum(e_mean* <= obs_diff) + 1)/(B + 1)))`
  - **Exact inversion:** `0` lies outside `CI_eq` **if and only if** `obs_diff` falls outside `[Q_2.5(e_mean*), Q_97.5(e_mean*)]`, which matches `p_eq < 0.05` (up to `1/(B+1)` finite-resample granularity).
- **Symmetric-tail inference (`p_sym`, `CI_sym`):**
  - Symmetric-tail two-sided p-value:
    `p_sym = (sum(|e_mean*| >= |obs_diff|) + 1) / (B + 1)`
  - Matching symmetric 95% confidence interval:
    `CI_sym = [obs_diff - Q_95(|e_mean*|), obs_diff + Q_95(|e_mean*|)]`
  - **Exact inversion:** `0` lies outside `CI_sym` **if and only if** `|obs_diff| > Q_95(|e_mean*|)`.

In Phase 4.3, `moving_block_bootstrap_weekday_diff` paired `CI_eq` with `p_sym`. Those belong to **different inferential constructions**: when `e_mean*` is skewed (common for block-resampled medians with clustered gaps), `p_sym` does not invert `CI_eq`.

### 1.2 Selected Primary Method & Explicit Assumptions of Mean-Centering
- **Selected Primary Method (`temporal_weekday_block_bootstrap`):** **Equal-tailed inference (`p_eq` paired with `CI_eq`)**, while retaining `p_sym` paired with `CI_sym` transparently in both `moving_block_bootstrap_weekday_diff` and the `interpretation` string of `hypothesis_test_results.csv`.
  - **Reason for selection:** `CI_eq` preserves asymmetric lower and upper tail behavior of block-resampled sample medians (`2.5%` in each tail) without imposing symmetric margin width around `obs_diff`, and pairing it with `p_eq` guarantees exact mathematical correspondence between interval exclusion of zero and hypothesis rejection.
- **Required Assumptions of Mean-Centering (`e_mean* = b* - mean(b*)`):**
  Centering replicates by `mean(b*)` guarantees `E[e_mean*] = 0` empirically, **not** that `e_mean*` automatically equals the exact unknown null distribution of `median(weekday) - median(weekend)` under `H0`. Valid inference still requires:
  1. **Translation-invariant error shape:** The sampling distribution of `hat_theta - theta` shares shape with `b* - mean(b*)` after removing finite-sample bootstrap median bias.
  2. **Dependence preservation:** Contiguous `L = 7`-day calendar blocks adequately capture autocorrelation and weekly periodicity.
  3. **Non-informative block missingness:** Unobserved calendar dates (`NaN`, `21/122` union days) act neutrally inside resampled 7-day blocks rather than creating differential weekday/weekend bias.

### 1.3 Verified Four-Metric Results (Primary `122`-Day Sep–Dec Calendar: `2025-09-01` to `2025-12-31`)

| Metric | Obs (`wd/we`) | `obs_diff` | `CI_eq` (Primary Equal-Tailed) | Raw `p_eq` | Family FDR `p_eq` (`m=4`) | Global FDR `p_eq` (`m=10`) | `CI_sym` (Symmetric Reference) | Raw `p_sym` |
|---|---:|---:|---|---:|---:|---:|---|---:|
| `total_bio` | `62 / 22` | `+21,243.0` | `[-84,806.6, +108,513.6]` | `0.7106` | `0.7106` | `0.7106` | `[-78,038.7, +120,524.7]` | `0.7366` |
| `total_demo` | `66 / 24` | `+111,182.0` | **`[+71,058.7, +175,637.2]`** | **`0.0010`** (`p_up=0.0005`) | **`0.0040`** | **`0.0017`** | `[+56,537.8, +165,826.2]` | `0.0035` |
| `total_enroll` | `58 / 21` | `+5,986.0` | `[-20,398.1, +22,450.1]` | `0.4518` | `0.6024` | `0.5020` | `[-16,584.7, +28,556.7]` | `0.5342` |
| `total_operations` | `74 / 27` | `+147,362.5` | `[-29,765.4, +309,791.5]` | `0.1039` | `0.2079` | `0.1299` | `[-18,938.9, +313,663.9]` | `0.0880` |

*Note:* Across the `10` active tests in `hypothesis_test_results.csv` (`m=4` bootstrap + `m=6` state/district group tests), `7` remain significant under BH FDR < 0.05 (`total_demo` weekday difference plus all `6` state/district tests). `6` descriptive-only rows (`4` regime + `2` source-coverage) remain excluded (`family_size = 0`, `raw_p_value = NA`).

---

## Issue 2: Corrected `91`-Day December-Exclusion Sensitivity Calendar (`2025-09-01` to `2025-11-30`)

### 2.1 Root Cause of the `90`-Day Truncation
In Phase 4.3, the December-exclusion script filtered `national_daily_features.parquet` to `date < 2025-12-01` and then built `pd.date_range(sub["date"].min(), sub["date"].max(), freq="D")`. Because `2025-11-30` (Sunday) had **no observation** in the dataset, `sub["date"].max()` was **`2025-11-29`**, silently dropping November 30 and shortening the scaffold to `90` days instead of the full `91` calendar days (`13` complete weeks) from September 1 through November 30.

### 2.2 Production Fix
Added `build_calendar_scaffold(national_df, start_date, end_date)` and `run_december_exclusion_sensitivity(national_df, start_date="2025-09-01", end_date="2025-11-30", block_length=7, n_boot=2000, seed=42)` in `src/analysis/statistical_analysis.py`. This explicitly anchors `[2025-09-01, 2025-11-30]` (`len = 91`), retains `2025-11-30` as `NaN` with `is_weekend = True` (Sunday), never zero-fills missing dates (`19` union missing days out of `91`), and leaves observed weekday/weekend counts exact.

### 2.3 Corrected `91`-Day Sensitivity Results (Sensitivity Analysis Only — Outside Primary `16`-Row Ledger)

| Metric (`Sep 1–Nov 30`, 91 days) | Obs (`wd/we`) | `obs_diff` | `boot_mean` (`std`) | `CI_eq` | Raw `p_eq` | Sensitivity BH `p_eq` (`m=4`) | `CI_sym` | Raw `p_sym` | Sensitivity BH `p_sym` (`m=4`) |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| `total_bio` | `43 / 15` | `+12,923.0` | `+18,969.8` (`55,184.8`) | `[-90,924.2, +106,850.8]` | `0.8016` | `0.8016` | `[-87,342.5, +113,188.5]` | `0.8466` | `0.8466` |
| `total_demo` | `46 / 16` | `+91,749.0` | `+92,193.9` (`46,422.3`) | `[+2,623.0, +167,462.6]` | `0.0430` | **`0.1719`** | `[+3,673.4, +179,824.6]` | `0.0350` | **`0.1399`** |
| `total_enroll` | `50 / 18` | `+4,471.0` | `+4,041.6` (`12,974.2`) | `[-30,154.9, +22,221.6]` | `0.5137` | `0.6850` | `[-24,604.5, +33,546.5]` | `0.6552` | `0.8466` |
| `total_operations` | `53 / 19` | `+93,090.0` | `+105,870.3` (`123,083.3`) | `[-174,431.0, +351,389.7]` | `0.3168` | `0.6337` | `[-170,025.6, +356,205.6]` | `0.2909` | `0.5817` |

*(Percentile CIs on the 91-day sensitivity scaffold: `total_bio [-78,617.0, +119,077.0]`, `total_demo [+16,480.3, +181,319.9]`, `total_enroll [-13,709.0, +38,667.5]`, `total_operations [-152,449.2, +373,391.5]`.)*

### 2.4 Sensitivity Interpretation
1. Restoring the unobserved `2025-11-30` (`Sunday`) into the 91-day (`13`-week) sensitivity scaffold brings `total_demo`'s raw `p_eq` from `0.0730` (`90`-day) to `0.0430` (`CI_eq = [+2,623.0, +167,462.6]`), because `91` equals an exact multiple of `L = 7` and updates overlapping terminal block boundaries.
2. Nevertheless, after excluding December (`28` of `90` demographic reporting days):
   - Point difference shrinks (`+111,182.0` -> `+91,749.0`) and bootstrap uncertainty expands (`std 26,561.5 -> 46,422.3`).
   - Under `m = 4` BH adjustment on the sensitivity family, **`total_demo` does NOT remain statistically significant (`BH p_eq = 0.1719`, `BH p_sym = 0.1399`)**.
3. Therefore, **`total_demo`'s weekday excess (`+111,182.0`, `family FDR p_eq = 0.0040`) holds for the full `122`-day `Sep–Dec` observed window**, while the `91`-day sensitivity check confirms that this result depends meaningfully on December's daily coverage and is not unconditionally invariant across shorter sub-windows. Because sensitivity results overlap the primary window and alter the target period, they are retained strictly as sensitivity diagnostics rather than replacing the primary `16`-row inferential ledger.
