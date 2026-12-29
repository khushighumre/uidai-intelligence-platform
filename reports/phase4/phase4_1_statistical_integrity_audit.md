# Phase 4.1 Statistical Integrity Audit & Corrections

- **Audit Date (UTC):** `2026-12-29T13:47:00+00:00`
- **Refresh Runtime:** `41.63s` | **Peak Traced Memory:** `45.66 MB`
- **Phase 1–3 Preservation Check:** `50/50` files SHA-256 verified (`0` mismatches).

---

## Audit Topic 1: Outlier-Report Inconsistency (`Flags = none` on Pune)

1. **Issue Investigated:** `reports/phase4/phase4_outlier_analysis.md` displayed `Maharashtra | Pune | sep_dec_ops_mean = 4,940.58 | Reference Median = 508.00 | Threshold = 2,391.44 | Flags = none`.
2. **Relevant Module & Functions:** `src/analysis/outlier_analysis.py` (`_detect_iqr_and_mad_outliers`, `run_outlier_analysis`) and `src/analysis/research_findings.py` (`write_outlier_report_md`).
3. **Original Implementation:** `_detect_iqr_and_mad_outliers` correctly flagged Pune in `outlier_results.csv` under both `IQR_1.5x` (`threshold=2,106.39`) and `MAD_modified_z_gt_3.5` (`threshold=2,391.44`), and attached `data_quality_flags="none"` (meaning no multi-state pincodes or missing sources). However, `phase4_outlier_analysis.md` labeled the column `Flags` instead of `Data-Quality Flags` and omitted `Outlier Detection Flags`, while `MAD_modified_z_gt_3.5` always recorded the upper threshold formula `median + 3.5*mad/0.6745` regardless of direction.
4. **Audit Methodology:** Recomputed all 9 metrics and both detection methods across `outlier_results.csv` (`540` rows) and checked `observed_value` vs `threshold` direction for every record.
5. **Finding:** All `540` CSV records were mathematically valid upper-tail outliers (`0` threshold violations), and Section 1 counts summed identically to `540`; the contradiction in the Markdown table was a mislabeled column (`data_quality_flags` presented as generic `Flags`), plus missing lower-tail threshold polarity in `_detect_iqr_and_mad_outliers`.
6. **Correction Necessary?** Yes (reporting clarity + lower-tail threshold polarity).
7. **Corrected Method:** Added `outlier_direction` (`upper`/`lower`), direction-aware MAD lower threshold `median - 3.5*mad/0.6745`, and `outlier_detection_flags` (e.g., `IQR_1.5x|MAD_modified_z_gt_3.5`) to `outlier_results.csv`; separated `Outlier Detection Flags` and `Data-Quality Flags` columns in `phase4_outlier_analysis.md`.
8. **Before-and-After Results:**
   - **Before:** Pune showed `Flags = none` alongside `observed_value = 4,940.58 > 2,391.44`.
   - **After:** Pune shows `Direction = upper`, `Outlier Detection Flags = IQR_1.5x|MAD_modified_z_gt_3.5`, `Data-Quality Flags = none` across all `540` verified rows (`0` threshold mismatches).
9. **Remaining Limitations:** Descriptive IQR/MAD thresholds remain unadjusted for district population or number of active centres.

---

## Audit Topic 2: Weekday vs. Weekend Inference (Sep–Dec 2025)

1. **Issue Investigated:** Whether the independent-sample Mann–Whitney $U$ weekday/weekend tests (`sep_dec_weekday_vs_weekend_*`) on national daily totals are valid given serial autocorrelation and reporting gaps.
2. **Relevant Module & Functions:** `src/analysis/statistical_analysis.py` (`run_hypothesis_tests` -> superseded by `moving_block_bootstrap_weekday_diff`).
3. **Original Implementation:** Treated `n=101` national union dates (`74` weekdays, `27` weekends; `84` biometric, `90` demographic, `79` enrolment) as independent draws in two-sided Mann–Whitney $U$ tests.
4. **Audit Methodology:** Checked date continuity on the Sep–Dec calendar (found `5–7` multi-day reporting gaps), computed lag-1 and lag-7 serial autocorrelation on consecutive calendar pairs, estimated AR(1) effective sample size $n_{\text{eff}} = n (1-\rho_1)/(1+\rho_1)$, tested period sensitivity on contiguous September-only data, and implemented a 7-day moving-block bootstrap (`L=7`, `B=2,000`, `seed=42`).
5. **Finding:** National daily totals exhibit substantial positive serial autocorrelation (`total_operations` $\text{ACF}(1)=0.596$, $n_{\text{eff}}=25.6$; `total_bio` $\text{ACF}(1)=0.412$, $n_{\text{eff}}=35.0$; `total_enroll` $\text{ACF}(1)=0.250$, $n_{\text{eff}}=47.5$; `total_demo` $\text{ACF}(1)=0.213$, $n_{\text{eff}}=58.4$) and sensitivity to Oct–Dec missing dates (`total_enroll` Sep-only Mann–Whitney $p=0.0085$ vs full Sep–Dec $p=0.1064$). Naive Mann–Whitney $U$ falsely marked `total_operations` significant (`raw_p=0.0092`, `FDR_p=0.0184`).
6. **Correction Necessary?** Yes.
7. **Corrected Method:** Superseded naive Mann–Whitney inference with a 7-day moving-block bootstrap (`B=2,000`, `seed=42`) on `median(weekday) - median(weekend)`, reporting $\text{ACF}(1)$, $n_{\text{eff}}$, 95% block-bootstrap CI, and block-bootstrap $p$-value with BH FDR (`m=4`).
8. **Before-and-After Results (`family = temporal_weekday_block_bootstrap`):**
   - `total_bio`: Naive MW $p=0.0710$ (FDR `0.0946`) -> Block-bootstrap (`med_diff=+21,243.0`, 95% CI `[-41,853.2, 151,467.0]`, `p=0.7366`, FDR `0.7366`).
   - `total_demo`: Naive MW $p=2.32\times 10^{-4}$ (FDR `6.18e-4`) -> Block-bootstrap (`med_diff=+111,182.0`, 95% CI `[+40,090.0, +144,668.5]`, `p=0.0035`, FDR `0.0140`) — **only metric remaining significant**.
   - `total_enroll`: Naive MW $p=0.1064$ (FDR `0.1064`) -> Block-bootstrap (`med_diff=+5,986.0`, 95% CI `[-10,266.5, +32,581.7]`, `p=0.5342`, FDR `0.7123`).
   - `total_operations`: Naive MW $p=0.0092$ (FDR `0.0184`, **false positive**) -> Block-bootstrap (`med_diff=+147,362.5`, 95% CI `[+15,024.2, +354,581.0]`, `p=0.0880`, FDR `0.1759`, **not significant**).
9. **Remaining Limitations:** Non-contiguous Oct–Dec reporting gaps still limit weekday/weekend generalizability beyond the observed dates.

---

## Audit Topic 3: Chi-Square Source-Coverage Tests (`N = 81,446` Pseudoreplication)

1. **Issue Investigated:** `chi2_all_sources_observed_sparse_vs_dense` and `chi2_all_sources_observed_weekday_vs_weekend_dense` tested contingency tables built from `81,446` and `77,513` district-day rows.
2. **Relevant Module & Functions:** `src/analysis/statistical_analysis.py` (`run_hypothesis_tests`).
3. **Original Implementation:** Ran `scipy.stats.chi2_contingency` directly on `district_daily_features` rows, yielding $\chi^2 = 3,571.79$ ($p=0.0$, $V=0.2094$) and $\chi^2 = 20.04$ ($p=7.59\times 10^{-6}$, $V=0.0161$).
4. **Audit Methodology:** Inspected observational unit (`807` districts × `115` shared dates) and re-aggregated to the true unit at which source export availability varies: national reporting dates (`n=115` total, `n=101` in Sep–Dec).
5. **Finding:** Treating `81,446` clustered district-day rows as independent observations caused severe **pseudoreplication**. At the national-date level, `all_sources_observed` is `4/14` in Mar–Jul vs `66/101` in Sep–Dec, and `49/74` (`66.2%`) on Sep–Dec weekdays vs `17/27` (`63.0%`) on weekends (practically indistinguishable).
6. **Correction Necessary?** Yes — retired the invalid pooled district-day $p$-values completely.
7. **Corrected Method:** Replaced both tests with **Fisher's exact tests at the national-date level** (`national_date_all_sources_observed_sparse_vs_dense`, `national_date_all_sources_observed_weekday_vs_weekend_dense`) while retaining district-day counts strictly as descriptive coverage statistics.
8. **Before-and-After Results:**
   - Sparse vs Dense completeness: Before pooled $\chi^2=3,571.79$, $p=0.0$ -> After national-date Fisher's exact (`4/14` vs `66/101`, `n=115`), odds ratio `4.71`, $p=0.0165$, family FDR $p=0.0331$, Cramér's $V=0.2464$.
   - Dense Weekday vs Weekend completeness: Before pooled $\chi^2=20.04$, $p=7.59\times 10^{-6}$ (**pseudoreplication artifact**) -> After national-date Fisher's exact (`49/74` vs `17/27`, `n=101`), odds ratio `0.87`, $p=0.8152$, family FDR $p=0.8152$, Cramér's $V=0.0303$ (**not significant**).
9. **Remaining Limitations:** National dates still exhibit temporal clustering; results describe reporting-export alignment rather than local district centre behaviour.

---

## Audit Topic 4: Within-District Correlation Inference

1. **Issue Investigated:** How `p`-values were computed for `spearman_median_across_districts` and `pearson_median_across_districts` (`within_district_temporal_correlations`).
2. **Relevant Module & Functions:** `src/analysis/statistical_analysis.py` (`run_correlation_analysis`).
3. **Original Implementation:** Computed per-district Sep–Dec correlations (`n=765–782` districts) and ran a one-sample Wilcoxon signed-rank test on all `~775` district coefficients against `0`, yielding `p ~ 1e-128`.
4. **Audit Methodology:** Evaluated cross-district coupling by (a) computing **date-demeaned $\log(1+x)$ residual correlations** to strip shared national daily calendar shocks, and (b) clustering correlations by **state** (`n=36` state medians) before running Wilcoxon signed-rank tests.
5. **Finding:** The reported median and IQR across districts were valid descriptive summaries, but treating `~775` districts as independent ignored shared national calendar shocks (`p ~ 1e-128` was anti-conservative). Removing common national daily shocks via date-demeaned $\log(1+x)$ reduced `total_bio vs total_demo` median correlation from `0.427` to `0.307` and `total_operations vs active_pincodes` from `0.729` to `0.583`.
6. **Correction Necessary?** Yes (inferential procedure + date-demeaned specification).
7. **Corrected Method:** Replaced unadjusted `~775`-district Wilcoxon $p$-values with **state-clustered Wilcoxon signed-rank tests** ($n=36$ state medians), and added `date_demeaned_log_pearson_median` rows for all 4 variable pairs (`m=12` total tests in `within_district_temporal_correlations`).
8. **Before-and-After Results (`total_bio vs total_demo`):**
   - **Before:** `spearman_median=0.4273`, IQR `[0.326, 0.521]`, naive Wilcoxon `p=7.38e-128` (FDR `1.97e-127`).
   - **After:** `spearman_median=0.4273`, state-clustered Wilcoxon `p=2.91e-11` (FDR `4.99e-11`), plus `date_demeaned_log_pearson_median=0.3072`, IQR `[0.181, 0.437]`, state-clustered FDR `p=4.99e-11`.
9. **Remaining Limitations:** Even across 36 states, cross-state national reporting spikes can induce residual dependence; correlations remain descriptive and non-causal.

---

## Audit Topic 5: Sparse (Mar–Jul) vs. Dense (Sep–Dec) Comparisons

1. **Issue Investigated:** `cadence_dense_vs_sparse_*` compared 14 Mar–Jul batch-snapshot dates against 101 Sep–Dec daily dates inside the formal hypothesis-test family.
2. **Relevant Module & Functions:** `src/analysis/statistical_analysis.py` (`run_hypothesis_tests`), `src/analysis/research_findings.py`.
3. **Original Implementation:** Evaluated 4 Mann–Whitney $U$ tests (`cadence_dense_vs_sparse_*`) inside `temporal_cadence_and_weekday` (`m=8`) with `raw_p = 3.45e-8` on `total_bio`/`total_demo`.
4. **Audit Methodology:** Audited temporal report (`phase4_temporal_analysis.md`) and hypothesis table wording to ensure export-cadence differences are never framed as demand shifts.
5. **Finding:** `phase4_temporal_analysis.md` already disclosed batch-snapshot regimes and August's `0`-date gap cleanly, but including `cadence_dense_vs_sparse_*` as formal hypothesis tests in `hypothesis_test_results.csv` mixed incomparable reporting formats into the FDR family and invited demand-change misinterpretation.
6. **Correction Necessary?** Yes.
7. **Corrected Method:** Reclassified all 4 tests as `regime_comparison_dense_vs_sparse_*` (`family_name = descriptive_reporting_regime_only`, `audit_status = descriptive_only_incomparable_regimes`, `raw_p_value = NaN`, `family_size = 0`), reporting median ratios purely descriptively.
8. **Before-and-After Results:** `4` rows removed from active inferential FDR denominators and marked `descriptive_only_incomparable_regimes`; `phase4_research_findings.md` explicitly states that Mar–Jul vs Sep–Dec differences reflect export cadence, not demand.
9. **Remaining Limitations:** True operational demand trajectories prior to September 2025 cannot be reconstructed at daily resolution from these exports.

---

## Audit Topic 6: Multiple-Testing Correction Audit

1. **Issue Investigated:** Verified exact testing families, denominators, missing $p$-value handling, and Benjamini–Hochberg adjusted $p$-values across `correlation_results.csv` and `hypothesis_test_results.csv`.
2. **Relevant Module & Functions:** `src/analysis/analysis_utils.py` (`benjamini_hochberg`), `src/analysis/statistical_analysis.py`.
3. **Original Implementation:** Applied BH FDR to `44` correlation tests (`22 + 8 + 14`) and `16` hypothesis tests (`8 + 6 + 2`).
4. **Audit Methodology:** Independently verified BH monotonic rank adjustments and ensured `benjamini_hochberg` ignores `NaN` rows (`descriptive_reporting_regime_only`) so `family_size` counts only active inferential tests.
5. **Finding:** Original BH arithmetic was mathematically exact on the prior test sets, but the `hypothesis_test_results.csv` family denominators had to be updated after removing the `4` descriptive regime rows and updating the `4` weekday/weekend and `2` coverage tests; `correlation_results.csv` expanded from `44` to `48` tests (`22` between-district + `12` within-district + `14` state/national) due to adding the `4` date-demeaned log-residual within-district correlation rows.
6. **Correction Necessary?** Yes (updated family sizes and recomputed BH FDR across active inferential tests only).
7. **Corrected Method:** Verified `benjamini_hochberg` drops `NaN` entries before computing `m`, applied within-family BH FDR across `48` active correlation tests and `12` active hypothesis tests (plus global BH FDR across the `12` active hypothesis tests), while keeping the `4` descriptive regime rows at `raw_p_value = NaN`, `family_size = 0`, and `significant_fdr_0_05 = False`.
8. **Before-and-After Results:**
   - **Correlations:** `44` tests (`22` + `8` + `14`) -> `48` tests (`22` + `12` + `14`), all BH FDR monotonic and in `[0, 1]`.
   - **Hypothesis table:** `16` total rows (`4` descriptive regime rows excluded with `raw_p=NaN`, `12` active inferential tests: `4` block-bootstrap + `6` state/district + `2` national-date Fisher's exact). Active significant findings at $\text{FDR} < 0.05$: `total_demo` weekday/weekend block-bootstrap (`FDR=0.0140`), all `5` Kruskal–Wallis state tests, `multistate_pincode_vs_singlestate_districts_total_ops`, and `national_date_all_sources_observed_sparse_vs_dense` (`FDR=0.0331`).
9. **Remaining Limitations:** Even with dependence-aware methods and BH FDR, observational p-values do not establish causality and unmeasured spatial/temporal clustering may persist.
