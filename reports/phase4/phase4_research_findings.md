# Phase 4 Research Findings & Evidence Synthesis

- **Generated (UTC):** `2026-12-29T15:48:15.820804+00:00`
- **Pipeline Runtime:** `182.16s` | **Peak Traced Memory:** `45.65 MB`
- **Figures Generated:** `11` PNG charts in `reports/phase4/figures/`

## 1. Directly Observed Facts

- **Operational event volume (`2025-03-01` to `2025-12-31`, n=115 union reporting dates):** `110,189,952` total events, composed of `68,261,022` biometric updates (`61.95%`), `36,597,530` demographic updates (`33.21%`), and `5,331,400` new enrolments (`4.84%`).
- **Age-group structure:** New enrolments are concentrated in ages 0–5 (`65.17%`) and 5–17 (`31.71%`), with adults >=18 comprising `3.12%`. Biometric updates split nearly evenly between ages 5–17 (`49.01%`) and >17 (`50.99%`), whereas demographic updates are heavily concentrated in ages >17 (`90.17%`).
- **Bimodal reporting cadence:** March–July 2025 comprises sparse monthly snapshots (`1` date/month in biometric and demographic, `1–9` in enrolment); **August 2025 has `0` reporting dates across all three datasets**; September–December 2025 provides dense near-daily reporting (`69–90` dates depending on category). Differences between March–July snapshot totals and September–December daily totals reflect export cadence rather than changes in underlying demand.
- **Geographic concentration:** Across `36` states/UTs and `807` canonical state-district pairs, the top 5 states account for `48.95%` of total operational events (state Gini=`0.6170`, district Gini=`0.4959`).

## 2. Statistical Findings (With Dependence Control, Multiplicity Control & Effect Sizes)

- **Between-district vs. within-district co-movement:** Among `n=769` districts with `>=20` observed days in all three sources, between-district mean daily biometric and demographic volumes exhibit strong Spearman correlation (`rho=0.897`, 95% CI `[0.883, 0.910]`, FDR-adjusted `p=9.51e-274`), and biometric vs enrolment shows `rho=0.819` (95% CI `[0.794, 0.841]`, FDR `p=1.06e-186`). Within districts over Sep–Dec (`n=775` districts), median Spearman correlation is `rho=0.427` (IQR `[0.326, 0.521]`; exploratory state-clustered Wilcoxon FDR `p=4.99e-11`), and after removing shared daily national calendar shocks via date-demeaned log-residuals, median correlation is `0.307` (IQR `[0.181, 0.437]`; exploratory state-clustered FDR `p=4.99e-11`). Because states exhibit strong shared daily co-movement (median pairwise cross-state `log1p(total_bio)` correlation `0.966`, with `1–75` districts per state), state-clustered p-values remain exploratory and median/IQR summaries serve as the primary descriptive evidence. Within-district biometric–enrolment correlation is smaller (median `rho=0.311`, IQR `[0.195, 0.421]`).
- **Cross-state district distribution differences:** Among districts with `>=20` observed reporting days during September–December 2025 in states with `>=10` such districts, Kruskal–Wallis indicates statistically significant differences in median daily operational volume across states (`H=378.17`, `epsilon^2=0.4772`, family FDR `p=7.09e-64`).
- **Time-series-aware weekday vs. weekend comparison (Sep–Dec 2025):** Using a 7-day moving-block bootstrap (`B=2,000`) on the 122-day calendar scaffold with equal-tailed inference matched to the mean-centered error distribution `e*=b*-mean(b*)` to preserve serial dependence and median asymmetry, only demographic updates show a statistically significant weekday–weekend median difference (`+111,182.0`, family FDR `p_eq=0.0040`; Weekday med=317,332.0 vs Weekend med=206,150.0; equal-tailed 95% CI=[71,058.7, 175,637.2] (p_eq=0.0010); symmetric 95% CI=[56,537.8, 165,826.2] (p_sym=0.0035); obs-centered=[77,695.5, 182,274.0]; perc=[40,090.0, 144,668.5]). On the corrected 91-day December-exclusion sensitivity scaffold (`2025-09-01` to `2025-11-30`, preserving `Nov 30` as `NaN`), the demographic estimate drops (`+91,749.0`, `std=46,422.3`, raw `p_eq=0.0430`, BH sensitivity `p=0.1719` across `m=4`, `CI_eq=[+2,623.0, +167,462.6]`), showing dependence on December coverage and multiplicity adjustment. Total operations (`+147,362.5`, family FDR `p_eq=0.2079` under `acf1=0.596`, `n_eff=25.6`; Weekday med=661,298.5 vs Weekend med=513,936.0; equal-tailed 95% CI=[-29,765.4, 309,791.5] (p_eq=0.1039); symmetric 95% CI=[-18,938.9, 313,663.9] (p_sym=0.0880); obs-centered=[-59,856.0, 279,700.8]; perc=[15,024.2, 354,581.0]), biometric updates, and enrolments do **not** reach significance after autocorrelation and FDR control.

## 3. Plausible Interpretations (Non-Causal)

- Strong between-district correlations across all three operational categories (`rho ~ 0.82–0.90`) are plausibly driven in large part by shared district scale (population size, active pincodes, and administrative footprint), because controlling for district identity and daily national calendar shocks lowers day-to-day biometric–demographic co-movement from `0.897` (between-district) to `0.307` (within-district date-demeaned log residual).
- The high `0–5` age share in new enrolments (`65.17%`) alongside `>17` dominance in demographic updates (`90.17%`) aligns with mature adult Aadhaar saturation where new enrolments increasingly capture young children while adults primarily perform demographic/biometric updates.
- Elevated biometric/demographic volumes on the 1st of March–July 2025 reflect monthly batch aggregation in the API export rather than single-day operational surges.

## 4. Unverified Hypotheses (Require External Data or Phase 5 Modelling)

- Whether state/district differences in daily operational volume persist after adjusting for district population, age-cohort size, or number of operational enrolment centres.
- Whether districts with statistical outlier ratios (e.g., high `demo_to_enroll_ratio` or `sep_dec_bio_mean`) reflect localized update drives, migration hubs, or boundary/reporting artifacts.
- Short-term forecasting predictability using the dense Sep–Dec time series (to be evaluated in Phase 5 with strict temporal cross-validation).

## 5. Data Limitations & Guardrails

- No population denominator, centre count, or spatial shapefile exists in the dataset; high or low volume must not be equated with population demand, service adequacy, or underserved status.
- Only `115` of `306` calendar days have reporting records, with `0` observations in August 2025; annual seasonality cannot be inferred and weekday patterns are sensitive to Oct–Dec reporting gaps.
- All correlations and group comparisons are observational and non-causal.