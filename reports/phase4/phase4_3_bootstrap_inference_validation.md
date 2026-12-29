# Phase 4.3 Bootstrap Inference Consistency and Missingness Sensitivity Report

**Audit Date:** 2026-12-29  
**Scope:** Audit and harmonize centering in `moving_block_bootstrap_weekday_diff` (`src/analysis/statistical_analysis.py`) and evaluate clustered missing-date sensitivity (including December exclusion) without redesigning Phase 4 or modifying Phase 1–3 artifacts.

---

## 1. Centering Discrepancy Audit (Sep–Dec 2025 Full Calendar Scaffold)

In Phase 4.2, `moving_block_bootstrap_weekday_diff` (`L = 7` days, `B = 2,000` replicates, `seed = 42` on the `122`-day calendar `2025-09-01` to `2025-12-31`, preserving `21` unobserved dates as `NaN`) evaluated:
- **Two-sided p-value** using replicates **mean-centered** around `mean(b*)`: `(|b* - mean(b*)| >= |obs_diff|)`.
- **Basic confidence interval** using replicates **observed-statistic-centered** around `obs_diff`: `[2*obs_diff - Q_97.5(b*), 2*obs_diff - Q_2.5(b*)] = [obs_diff - Q_97.5(b* - obs_diff), obs_diff - Q_2.5(b* - obs_diff)]`.

Because sample medians computed on block resamples of gap-ridden, right-skewed daily counts exhibit non-negligible **finite-sample bootstrap bias (`bias = mean(b*) - obs_diff`)**, mixing `obs_diff` centering for the CI and `mean(b*)` centering for the p-value broke strict duality.

### 1.1 Empirical Bootstrap Distributions & Quantiles (`B = 2,000`, `seed = 42`)

| Metric | Observed (`n_wd / n_we`) | `obs_diff` | `mean(b*)` | `median(b*)` | `bias = mean(b*) - obs_diff` | `std(b*)` | `Q_2.5 / Q_50 / Q_97.5` of `b*` | `Q_2.5 / Q_50 / Q_97.5` of `e_obs* = b* - obs_diff` | `Q_2.5 / Q_50 / Q_97.5` of `e_mean* = b* - mean(b*)` |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `total_bio` | `62 / 22` | `+21,243.0` | `+45,417.4` | `+43,686.8` | `+24,174.4` | `52,438.1` | `[-41,853.2, 43,686.8, 151,467.0]` | `[-63,096.2, 22,443.8, 130,224.0]` | `[-87,270.6, -1,730.6, 106,049.6]` |
| `total_demo` | `66 / 24` | `+111,182.0` | `+104,545.2` | `+109,994.0` | `-6,636.8` | `26,561.5` | `[40,090.0, 109,994.0, 144,668.5]` | `[-71,092.0, -1,188.0, 33,486.5]` | `[-64,455.2, 5,448.8, 40,123.3]` |
| `total_enroll` | `58 / 21` | `+5,986.0` | `+6,197.6` | `+4,898.0` | `+211.6` | `10,887.2` | `[-10,266.5, 4,898.0, 32,581.7]` | `[-16,252.5, -1,088.0, 26,595.7]` | `[-16,464.1, -1,299.6, 26,384.1]` |
| `total_operations` | `74 / 27` | `+147,362.5` | `+177,453.1` | `+156,262.0` | `+30,090.6` | `94,495.3` | `[15,024.2, 156,262.0, 354,581.0]` | `[-132,338.4, 8,899.5, 207,218.5]` | `[-162,429.0, -21,191.1, 177,127.9]` |

Key observation: `bias` is substantial for `total_operations` (`+30,090.6`, or `0.32 SD`) and `total_bio` (`+24,174.4`, or `0.46 SD`). Treating that `+30k` finite-sample bias inconsistently shifts interval bounds by `24k–30k`.

---

## 2. Comparison of Internally Consistent Methods & Selected Procedure

### Approach A: Observed-Statistic-Centred Error Distribution (`e_obs* = b* - obs_diff`)
- **Construction:** Define `e_obs* = b* - obs_diff`.
  - Basic (pivotal) 95% CI: `CI_A = [obs_diff - Q_97.5(e_obs*), obs_diff - Q_2.5(e_obs*)] = [2*obs_diff - Q_97.5(b*), 2*obs_diff - Q_2.5(b*)]`.
  - Symmetric two-sided test on `e_obs*`: `p_A_sym = (sum(|e_obs*| >= |obs_diff|) + 1) / (B + 1)`.
  - Equal-tailed quantile-inverted check (`0 in CI_A` iff `obs_diff in [Q_2.5(e_obs*), Q_97.5(e_obs*)]`): `p_A_eq = 2 * min(P(e_obs* >= obs_diff), P(e_obs* <= obs_diff))`.
- **Mathematical Limitation:** Under Approach A, `E[e_obs*] = mean(b*) - obs_diff = bias != 0`. Thus the null distribution is **not centered at zero** (it retains `+30,090.6` upward shift for `total_operations` and `+24,174.4` for `total_bio`).

### Approach B (Selected): Mean-Centred Error Distribution (`e_mean* = b* - mean(b*)`)
- **Construction:** Define `e_mean* = b* - mean(b*)`, yielding `E[e_mean*] = 0` strictly by construction.
  - Mean-centered pivotal 95% CI derived from the **same** error distribution `e_mean*`:
    `CI_B = [obs_diff - Q_97.5(e_mean*), obs_diff - Q_2.5(e_mean*)]`
    Notice the exact algebraic duality: `0 in CI_B` holds **if and only if** `obs_diff in [Q_2.5(e_mean*), Q_97.5(e_mean*)]`.
  - Symmetric two-sided null test using the **same** centered distribution `e_mean*`:
    `p_B_sym = (sum(|e_mean*| >= |obs_diff|) + 1) / (B + 1)`.
- **Justification & Assumptions:** Centering `e*` at `mean(b*)` enforces a zero-mean sampling-error null distribution (`H0: E[theta_hat - theta] = 0`) when block resampling of medians introduces finite-sample bias (`+24k–30k`), and guarantees that the confidence interval and p-value reference one identical distribution (`e_mean*`). Approach B assumes that the shape of the centred resampling distribution `b* - mean(b*)` approximates the sampling error distribution of `obs_diff` around `theta` after removing bootstrap median bias.

### 2.1 Side-by-Side Numerical Comparison (Sep–Dec Primary Window)

| Metric | Approach A CI (`e_obs*`) | `p_A (sym / eq)` | Approach B CI (`e_mean*`, Selected) | `p_B (sym / eq)` | Percentile CI (`Q_2.5, Q_97.5 of b*`) | BH Family FDR p (m=4, Approach B) | Global FDR p (m=10, Approach B) |
|---|---|---:|---|---:|---|---:|---:|
| `total_bio` | `[-108,981.0, +84,339.2]` | `0.7276 / 0.9785` | `[-84,806.6, +108,513.6]` | `0.7366 / 0.7106` | `[-41,853.2, +151,467.0]` | `0.7366` | `0.7366` |
| `total_demo` | `[+77,695.5, +182,274.0]` | `0.0045 / 0.0010` | `[+71,058.7, +175,637.2]` | `0.0035 / 0.0010` | `[+40,090.0, +144,668.5]` | **`0.0140`** | **`0.0050`** |
| `total_enroll` | `[-20,609.7, +22,238.5]` | `0.5212 / 0.4568` | `[-20,398.1, +22,450.1]` | `0.5342 / 0.4518` | `[-10,266.5, +32,581.7]` | `0.7123` | `0.5936` |
| `total_operations` | `[-59,856.0, +279,700.8]` | `0.1159 / 0.2079` | `[-29,765.4, +309,791.5]` | `0.0880 / 0.1039` | `[+15,024.2, +354,581.0]` | `0.1759` | `0.1099` |

Every inferential decision matches across **both** Approach A and Approach B: `0` falls inside `CI_A` and `CI_B` for `total_bio`, `total_enroll`, and `total_operations` (`p > 0.05` across all tests), and `0` lies strictly outside `CI_A` and `CI_B` for `total_demo` (`raw p = 0.0035`, `family FDR p = 0.0140`).

---

## 3. Missingness Structure & December-Exclusion Sensitivity Analysis

### 3.1 Clustered Missing-Date Structure in the 122-Day Calendar (`2025-09-01` to `2025-12-31`)

Missingness is **not** Missing Completely at Random (MCAR); unobserved dates occur in contiguous multi-day outages:
- **`total_operations` (union):** `21` missing days (`14` weekdays, `7` weekends) out of `122` calendar days (`74 wd / 27 we` observed).
  - `2025-09`: `30/30` observed (`0` missing).
  - `2025-10`: `18/31` observed (`13` missing: `Oct 01–12, 14`; `9 wd / 4 we`).
  - `2025-11`: `24/30` observed (`6` missing: `Nov 20–24, 30`; `3 wd / 3 we`).
  - `2025-12`: `29/31` observed (`2` missing: `Dec 17, 30`; `2 wd / 0 we`).
- **Category-specific gaps:**
  - `total_bio`: `38` missing days (`26 wd / 12 we`; includes contiguous `Sep 21–Oct 12` `22`-day outage and `Nov 20–30`). `Dec` contributes `26/31` observed dates (`62 wd / 22 we` total).
  - `total_demo`: `32` missing days (`22 wd / 10 we`; contiguous `Sep 21–Oct 12` outage). `Dec` contributes `28/31` observed dates (`66 wd / 24 we` total).
  - `total_enroll`: `43` missing days (`30 wd / 13 we`; `20` missing dates in `Dec 01–14, 16–20, 30`, leaving only `11` observed late-December dates).

### 3.2 Sensitivity Analysis: Excluding December (`Sep–Nov`, 90-Day Calendar Scaffold)

Excluding December (`2025-09-01` to `2025-11-29` observed span within `90`-day scaffold: `cal_len = 90`, `18` missing days, preserving `NaN` and calendar weekday labels without zero-filling or calendar compression) changes the target temporal window and sample size, and is reported strictly as a **coverage sensitivity diagnostic**, not a replacement for the primary Sep–Dec analysis:

| Metric (`Sep–Nov` Sensitivity) | Obs (`n_wd / n_we`) | `obs_diff` (`Sep–Dec` -> `Sep–Nov`) | `std(b*)` (`Sep–Dec` -> `Sep–Nov`) | Approach A CI (`e_obs*`) | Approach B CI (`e_mean*`) | Percentile CI | `p_A / p_B` (raw) |
|---|---:|---:|---:|---|---|---|---:|
| `total_bio` | `43 / 15` (down from `62 / 22`) | `+21,243.0` -> `+12,923.0` | `52,438.1` -> `55,113.5` | `[-99,276.0, +100,804.0]` | `[-93,797.5, +106,282.5]` | `[-74,958.0, +125,122.0]` | `0.8376 / 0.8441` |
| `total_demo` | `46 / 16` (down from `66 / 24`) | `+111,182.0` -> `+91,749.0` | `26,561.5` -> `47,865.2` | `[-11,665.2, +166,048.0]` | `[-10,965.7, +166,747.6]` | `[+17,450.0, +195,163.2]` | `0.0520 / 0.0515` |
| `total_enroll` | `50 / 18` (down from `58 / 21`) | `+5,986.0` -> `+4,471.0` | `10,887.2` -> `12,991.1` | `[-29,725.4, +22,716.7]` | `[-30,318.1, +22,124.0]` | `[-13,774.7, +38,667.4]` | `0.6542 / 0.6467` |
| `total_operations` | `53 / 19` (down from `74 / 27`) | `+147,362.5` -> `+93,090.0` | `94,495.3` -> `123,194.8` | `[-165,598.9, +336,721.3]` | `[-154,787.7, +347,532.6]` | `[-150,541.3, +351,778.9]` | `0.2739 / 0.2759` |

---

## 4. Statistical Significance vs. Reporting Coverage & Support for Demographic Weekday Result

1. **Statistical significance vs. coverage limits:** Statistical significance on the 122-day Sep–Dec scaffold (`total_demo`: `obs_diff = +111,182.0`, `p_B = 0.0035`, `family FDR p = 0.0140`) accurately measures evidence against the mean-centered block-bootstrap null **conditional on the observed Sep–Dec export sequence**. It does **not** overcome non-random multi-day reporting outages (`Sep 21–Oct 12`, `Nov 20–24`) or guarantee out-of-period invariance.
2. **Status of the `total_demo` weekday finding after audit:**
   - **Within Sep–Dec 2025:** The positive weekday–weekend difference (`+111,182.0` operations/day) holds consistently under both internally coherent bootstrap procedures (Approach B `CI_B = [+71,058.7, +175,637.2]`, `p = 0.0035`, `family FDR p = 0.0140`; Approach A `CI_A = [+77,695.5, +182,274.0]`, `p = 0.0045`).
   - **Sensitivity caveat:** Excluding December (`Sep–Nov`) removes `28` of `90` observed demographic days (`20 wd / 8 we`, including every observed `0`-gap weekday block in mid/late December), nearly doubling bootstrap dispersion (`26,561.5 -> 47,865.2`), shifting `obs_diff` to `+91,749.0`, and pushing both pivotal CIs across zero (`CI_B = [-10,965.7, +166,747.6]`, `p_B = 0.0515`). Therefore, the `total_demo` weekday elevation is **supported for the full Sep–Dec observed reporting window** (where December provides nearly a third of daily observations), while remaining **sensitive to period boundaries and reporting-coverage loss** if restricted to Sep–Nov.
