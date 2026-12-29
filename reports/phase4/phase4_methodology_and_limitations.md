# Phase 4 Methodology and Limitations

- **Generated (UTC):** `2026-12-29T13:31:45.241136+00:00`

## 1. Statistical Methodology

- **Observation & Missingness Discipline:** Unobserved reporting days are preserved as `pd.NA`/`NaN` across all EDA, distribution, temporal, correlation, and hypothesis-testing calculations. Only `biometric_observed`, `demographic_observed`, `enrolment_observed`, or pairwise-complete observations are included per metric.
- **Distribution Diagnostics:** Because operational counts are strongly right-skewed (`skewness > 2` across district/state grains), non-parametric medians, IQRs, MADs, and rank tests (Spearman, Mann–Whitney U, Kruskal–Wallis) are prioritized alongside mean/SD.
- **Dependence Control:** Rather than pooling `81,446` district-days as independent samples, correlation analysis separates cross-sectional **between-district** summaries (`n <= 807`) from **within-district** Sep–Dec time-series distributions (median and IQR of per-district correlations).
- **Multiplicity Control:** Benjamini–Hochberg FDR is applied within each testing family (`between_district_correlations`, `within_district_temporal_correlations`, `state_and_national_correlations`, `temporal_cadence_and_weekday`, `state_and_district_groups`, `categorical_source_coverage`) and globally across all hypothesis tests.
- **Outlier Detection:** Evaluated on comparable reporting windows (`>= 20` observed days in Sep–Dec 2025) as well as cumulative totals using IQR (`1.5 * IQR`) and MAD modified Z-score (`|MZ| > 3.5`).

## 2. Known Limitations

1. **Absent Population & Infrastructure Denominators:** Without Census/projected population or centre capacity tables, per-capita rates and service-gap claims are out of scope.
2. **Non-Uniform Reporting Cadence:** Sparse monthly exports (Mar–Jul 2025), missing August 2025, and daily Sep–Dec exports prevent annual seasonality estimation and confound raw monthly totals.
3. **Event Counts vs. Unique Individuals:** Operational counts represent transactions across categories, not deduplicated Aadhaar holders.
4. **Legacy Geographic Artifacts:** Historical Andhra Pradesh/Telangana tagging, J&K/Ladakh pincode overlaps, and undivided districts (`Andamans`, `Medinipur`) retained from Phase 2/3 remain flagged.
5. **No Geographic Polygons:** Without district boundary shapefiles, geographic analyses are tabular and heatmap-based rather than fabricated coordinate maps.