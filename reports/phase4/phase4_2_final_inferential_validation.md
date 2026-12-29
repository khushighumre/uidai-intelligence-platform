# Phase 4.2 Final Inferential Validation Report

**Audit Date:** 2026-12-29  
**Scope:** Final inferential validation of three Phase 4.1 statistical components without altering the overall Phase 4 architecture or any Phase 1–3 files.

---

## Summary of Decisions

| Audit Area | Affected Identifiers | Decision | Active Inferential Status After Phase 4.2 |
|---|---|---|---|
| **1. National-Date Fisher's Exact Tests** | `national_date_all_sources_observed_sparse_vs_dense`, `national_date_all_sources_observed_weekday_vs_weekend_dense` | Retired Fisher's exact p-values (`raw_p_value = NA`); retained `4/14`, `66/101`, `49/74`, `17/27` as descriptive completeness rates | `descriptive_only_serially_dependent_runs` (`family_size = 0`) |
| **2. Moving-Block Bootstrap CI vs. p-value** | `moving_block_bootstrap_weekday_diff` (`sep_dec_weekday_vs_weekend_*`) | Kept `p = 0.0880` (`total_operations`); switched primary `ci_low`/`ci_high` to basic (pivotal) 95% CI compatible with mean-centered null p-value, while retaining percentile CI transparently | `active_inferential_block_bootstrap` (`m = 4`, 1 significant: `total_demo`) |
| **3. State-Clustered Within-District Correlations** | `within_district_temporal_correlations` (12 rows in `correlation_results.csv`) | Documented state-level clustering, verified date-demeaned `log(1+x)` residuals, measured cross-state daily correlation (`0.9655`), added `inference_status` column | `exploratory_cross_state_dependence_remains` (median/IQR retained as descriptive evidence) |

---

## 1. National-Date Fisher's Exact Tests

- **Affected Tests:**
  - `national_date_all_sources_observed_sparse_vs_dense`
  - `national_date_all_sources_observed_weekday_vs_weekend_dense`

### Original Method
Phase 4.1 replaced district-day chi-square pseudoreplication with 2×2 Fisher's exact tests at the national reporting-date grain (`n = 115` union dates for Mar–Jul vs. Sep–Dec; `n = 101` Sep–Dec dates for weekday vs. weekend) on the binary indicator `all_sources_observed` (whether all three sources—biometric, demographic, and enrolment—reported on that date).

### Statistical Assumption
Fisher's exact test conditions on fixed marginal totals under a hypergeometric distribution, which requires individual dates within each group to represent independent, exchangeable Bernoulli trials with constant observation probability across consecutive days.

### Audit Performed
Evaluated temporal clustering and serial dependence in `all_sources_observed` on `national_daily_features.parquet`:
- Ordered national reporting dates (`n = 115` total; `n = 101` Sep–Dec):
  - Full sequence (`n = 115`): lag-1 autocorrelation `acf1 = 0.8149`; observed runs = `11` vs. `55.78` expected under i.i.d. draws.
  - Dense Sep–Dec sequence (`n = 101`): lag-1 autocorrelation `acf1 = 0.8011`; observed runs = `10` vs. `46.74` expected under i.i.d. draws.
- Monthly breakdown of `all_sources_observed`:
  - `2025-03`: `0/10` (`0.0%`), `2025-04`: `1/1`, `2025-05`: `1/1`, `2025-06`: `1/1`, `2025-07`: `1/1`, `2025-08`: `0` union dates.
  - `2025-09`: `20/30` (`66.7%`), `2025-10`: `18/18` (`100.0%`), `2025-11`: `20/24` (`83.3%`), `2025-12`: `8/29` (`27.6%`, due to enrolment exports ending mid-month).

### Finding
Feed completeness occurs in contiguous multi-week blocks rather than independent daily draws (`acf1 > 0.80`, only `10–11` runs across `101–115` dates). That small run count cannot support asymptotic time-series inference or valid i.i.d. hypergeometric p-values. Treating `115` dates as independent trials substantially understates uncertainty and treats export pipeline scheduling as random sampling.

### Correction or Decision
Retired both Fisher's exact tests from active hypothesis testing in `src/analysis/statistical_analysis.py` and `data/processed/analysis/hypothesis_test_results.csv`:
- Moved both rows into `family_name = "descriptive_source_coverage_only"` (`family_size = 0`).
- Set `audit_status = "descriptive_only_serially_dependent_runs"`, `statistic = NA`, `raw_p_value = NA`, `significant_fdr_0_05 = False`.
- Retained the observed proportions (`Mar–Jul: 4/14 = 28.6%`, `Sep–Dec: 66/101 = 65.3%`; `Sep–Dec Weekday: 49/74 = 66.2%`, `Weekend: 17/27 = 63.0%`) as purely descriptive completeness metrics.

### Final Interpretation
Observed multi-source export completeness was higher across Sep–Dec reporting dates (`65.3%`) than across Mar–Jul batch/snapshot dates (`28.6%`) and nearly identical on Sep–Dec weekdays (`66.2%`) versus weekends (`63.0%`). Because missing feeds occur in persistent contiguous spells, no inferential p-value is claimed for a reporting-regime effect on export completeness.

### Remaining Limitation
Without upstream UIDAI pipeline metadata explaining why specific daily feeds (notably December enrolment) halted on particular dates, source-availability differences can only be summarized descriptively.

---

## 2. Weekday/Weekend Moving-Block Bootstrap Validation

- **Affected Function:** `moving_block_bootstrap_weekday_diff` (`src/analysis/statistical_analysis.py`)
- **Affected Rows:** `sep_dec_weekday_vs_weekend_total_bio`, `total_demo`, `total_enroll`, `total_operations`

### Original Method
Constructed the full 122-day Sep–Dec calendar scaffold (`2025-09-01` Monday through `2025-12-31` Wednesday), attached each calendar date's actual `is_weekend` flag and national total (keeping the `21` unobserved calendar dates as `NaN` rather than omitting or zero-filling them), resampled `ceil(122 / 7) = 18` overlapping 7-day contiguous blocks (`L = 7`, `B = 2,000`, `seed = 42`), computed `median(weekday) - median(weekend)` per replicate, reported a percentile 95% CI `[Q_2.5%, Q_97.5%]`, and computed a two-sided p-value against the mean-centered bootstrap null `(sum(|b* - mean(b*)| >= |obs_diff|) + 1) / (B + 1)`.

### Statistical Assumption
1. Resampling `L = 7` contiguous calendar-day blocks preserves within-week periodicity (5 weekdays + 2 weekend days per block) and short-range serial correlation across days.
2. Unobserved calendar dates (`NaN`) inside resampled blocks are ignored rather than coerced to zero, assuming missingness inside a resampled week acts neutrally relative to adjacent observed days.
3. For a 95% CI and two-sided test p-value to agree strictly around `H0: diff = 0`, both must reference the same pivotal centering or bootstrap bias model.

### Audit Performed
1. Verified calendar construction directly on `national_daily_features.parquet`: exact calendar span is `122` days (`2025-09-01` to `2025-12-31`), `21` gap days remain `NaN`, and `is_weekend` aligns identically with `dayofweek >= 5`.
2. Verified `L = 7`: `lag-1` autocorrelation is positive across all four metrics (`total_operations acf1 = 0.596`, yielding Kish-type `n_eff = 25.6` vs. `n_obs = 101`), and a 7-day block keeps weekday/weekend balance close to `5:2` per resample.
3. Investigated the `total_operations` anomaly (`med_diff = +147,362.5`, percentile 95% CI `[+15,024.2, +354,581.0]`, `p = 0.0880`):
   - Inspected the `2,000` bootstrap replicates (`b*`): the resample distribution of sample medians had positive finite-sample bootstrap bias relative to `obs_diff = +147,362.5` (centering near `~176k–180k` while `obs_diff = 147,362.5`).
   - Because the **percentile CI** `[Q_2.5%, Q_97.5%] = [+15,024.2, +354,581.0]` sits on the positively shifted bootstrap distribution rather than inverting around `obs_diff`, its lower tail (`+15,024.2`) stayed above `0`.
   - Conversely, the **two-sided mean-centered null p-value** `P(|b* - mean(b*)| >= |147,362.5|)` checks whether `obs_diff` exceeds `2.5%` in either tail of the centered sampling error distribution `b* - mean(b*)` (`p = 0.0880`, i.e., NOT significant at alpha = 0.05).
   - Under standard **basic (pivotal / reverse-percentile) bootstrap CI** inversion `CI = [2 * obs_diff - Q_97.5%, 2 * obs_diff - Q_2.5%]`, which uses the same error distribution `b* - obs_diff` around `obs_diff` as the two-sided test:
     - `lower = 2 * 147,362.5 - 354,581.0 = -59,856.0`
     - `upper = 2 * 147,362.5 - 15,024.25 = +279,700.75` (`279,700.8`)
     - This compatible basic 95% CI `[-59,856.0, +279,700.8]` **includes zero**, fully consistent with `p = 0.0880`.

### Finding
The apparent contradiction in `total_operations` came from mixing a raw percentile bootstrap CI (sensitive to upward finite-sample median bias under block resampling on sparse Dec tails) with a mean-centered bootstrap null p-value. Neither `p = 0.0880` nor the calendar scaffold was numerically buggy; rather, the percentile CI and centered null test used incompatible pivot conventions.

### Correction or Decision
Updated `moving_block_bootstrap_weekday_diff` in `src/analysis/statistical_analysis.py` to compute and report the compatible **basic (pivotal) 95% CI** as primary `ci_low`/`ci_high`, while retaining `perc_ci_low`/`perc_ci_high` transparently in the output and Markdown interpretations:

| Metric | Observed Diff | Basic (Pivotal) 95% CI | Percentile 95% CI | Raw p | Family FDR p (m=4) | Global FDR p (m=10) | Significant |
|---|---:|---|---|---:|---:|---:|---|
| `total_bio` | `+21,243.0` | `[-108,981.0, 84,339.2]` | `[-41,853.2, 151,467.0]` | `0.7366` | `0.7366` | `0.7366` | `False` |
| `total_demo` | `+111,182.0` | `[+77,695.5, +182,274.0]` | `[+40,090.0, +144,668.5]` | `0.0035` | `0.0140` | `0.0050` | `True` |
| `total_enroll` | `+5,986.0` | `[-20,609.7, +22,238.5]` | `[-10,266.5, +32,581.7]` | `0.5342` | `0.7123` | `0.5936` | `False` |
| `total_operations` | `+147,362.5` | `[-59,856.0, +279,700.8]` | `[+15,024.2, +354,581.0]` | `0.0880` | `0.1759` | `0.1099` | `False` |

*(No p-values were altered or coerced; both CI constructions are explicitly documented.)*

### Final Interpretation
After accounting for 7-day block serial dependence (`acf1 = 0.21–0.60`, `n_eff = 25.6–58.4`) and multiplicity (`m = 4`), only **demographic updates** (`+111,182.0` weekday median excess, basic 95% CI `[+77,695.5, +182,274.0]`, family FDR `p = 0.0140`) exhibit statistically reliable weekday elevation during Sep–Dec 2025. Total operations (`+147,362.5`, `p = 0.0880`, basic 95% CI crossing zero), biometric updates, and enrolments do not reach significance.

### Remaining Limitation
Late-December reporting gaps (enrolment ends mid-month, creating `21` missing days in the 122-day scaffold) reduce effective weekend block diversity and can shift block-level sample medians asymmetrically.

---

## 3. State-Level Within-District Correlation Inference & Date-Demeaned Residuals

- **Affected Family:** `within_district_temporal_correlations` (12 rows in `data/processed/analysis/correlation_results.csv`)

### Original Method
For each metric pair (`total_bio` vs `total_demo`, `total_bio` vs `total_enroll`, `total_demo` vs `total_enroll`, `total_operations` vs `active_pincodes`) over Sep–Dec observed days:
1. Filtered to districts with `>= 20` paired observed days (`n = 765–796` districts across pairs).
2. Computed per-district correlation (`spearman`, `pearson`, and `date_demeaned_log_pearson`) after subtracting the cross-district daily mean of `log(1 + x)` on each date for the third variant.
3. Summarized the district-level distribution using median and IQR (`Q25` to `Q75`).
4. Computed a state-clustered inference p-value by taking the unweighted median correlation within each canonical state/UT (`n = 36` states) and running a one-sample Wilcoxon signed-rank test against `0` across the `36` state medians.

### Statistical Assumption
The Wilcoxon test on `n = 36` state medians treats different states/UTs as statistically independent observational units and weights every state/UT equally regardless of district count.

### Audit Performed
1. Verified state participation and sample weights across the `36` canonical states/UTs:
   - All `36` states/UTs contribute (`minimum = 1` district in Chandigarh and Lakshadweep; `8` states/UTs have `< 5` districts; `maximum = 75` districts in Uttar Pradesh).
2. Independently verified the `date_demeaned_log_pearson` procedure:
   - On each Sep–Dec date, `log1p(col) - mean_all_observed_districts(log1p(col))` removes the shared national daily shock on log scale cleanly without introducing district leakage or zero-imputation (`median r = 0.307` for `bio` vs `demo`, `0.396` for `bio` vs `enroll`, `0.301` for `demo` vs `enroll`, `0.583` for `ops` vs `active_pincodes`).
3. Measured cross-state daily dependence directly:
   - Computed pairwise Pearson correlations between states' daily national-aligned `log1p(total_bio)` time series during Sep–Dec across all `36` states/UTs: the **median pairwise cross-state correlation is `0.9655`**.

### Finding
States do **not** evolve independently over time—daily `log1p` operational waves correlate at a median `r = 0.9655` across state pairs due to nationwide calendar effects, batch synchronization, and holidays. Although `date_demeaned_log_pearson` strips the common national daily mean shock, regional clusters, shared multi-state policy drives, and unequal cluster sizes (`1–75` districts per state) still create cross-state dependence. Treating `n = 36` state medians as independent draws produces anticonservative p-values (`2.91e-11` to `9.60e-10`).

### Correction or Decision
1. Added an explicit `inference_status` column to `data/processed/analysis/correlation_results.csv` and `reports/phase4/phase4_statistical_analysis.md`:
   - `exploratory_cross_state_dependence_remains` for all `12` `within_district_temporal_correlations` rows.
   - `exploratory_serial_autocorrelation` for all `8` `national_daily_sep_dec` rows.
   - `cross_sectional_descriptive_association` for all `28` `between_district_correlations` and `between_state_totals` rows.
2. Updated `reports/phase4/phase4_research_findings.md` to explicitly designate state-clustered Wilcoxon p-values as **exploratory**, citing `r = 0.966` median cross-state daily co-movement and `1–75` districts per state, while retaining the district-level median correlations and IQRs as the primary descriptive evidence.

### Final Interpretation
Across `765–796` well-observed districts during Sep–Dec 2025, day-to-day within-district co-movement is positive (median Spearman `0.427` for `bio` vs `demo`; `0.307` on date-demeaned `log(1+x)` residuals after stripping shared national daily waves). However, because cross-state daily correlation (`0.9655`) and regional coordination remain strong, state-clustered p-values are **exploratory only** and do not prove independent statistical replication across `36` independent states.

### Remaining Limitation
Without state-level exogenous operational logs or spatial covariates, spatial and regional temporal dependence cannot be fully modeled within observational daily counts alone.

---

## 4. Multiple-Testing Correction Audit (Post Phase 4.2)

- **Hypothesis Testing Ledger (`data/processed/analysis/hypothesis_test_results.csv`, 16 rows):**
  - **Retired descriptive comparisons (`6` rows, `family_size = 0`, `raw_p_value = NA`, excluded from FDR):**
    - `4` rows in `descriptive_reporting_regime_only` (`dense_vs_sparse` comparisons)
    - `2` rows in `descriptive_source_coverage_only` (retired national-date Fisher's exact tests)
  - **Active inferential tests (`10` rows total):**
    - `temporal_weekday_block_bootstrap` (`m = 4`): `1` significant at FDR < 0.05 (`sep_dec_weekday_vs_weekend_total_demo`, family FDR `p = 0.0140`).
    - `state_and_district_groups` (`m = 6`): `6` significant at FDR < 0.05 (`5` Kruskal–Wallis across states + `1` district-level multi-state vs. single-state Mann–Whitney U).
    - **Global BH across all `m = 10` active tests:** `7` significant (`1` block-bootstrap + `6` state/district tests).
- **Correlation Ledger (`data/processed/analysis/correlation_results.csv`, 48 rows across 3 families):**
  - `between_district_correlations`: `m = 22` (`cross_sectional_descriptive_association`).
  - `within_district_temporal_correlations`: `m = 12` (`exploratory_cross_state_dependence_remains`).
  - `state_and_national_correlations`: `m = 14` (`8` `exploratory_serial_autocorrelation` + `6` `cross_sectional_descriptive_association`).
