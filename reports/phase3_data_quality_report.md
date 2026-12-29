# Phase 3 Data Quality & Missingness Semantics Report

- **Generated (UTC):** `2026-12-29T13:15:24.252200+00:00`
- **Automated Validation Status:** `{'keys_unique': True, 'counts_non_negative': True, 'missingness_preserved': True, 'calendar_totals_matched': True, 'shares_and_ratios_valid': True, 'temporal_leakage_free': True}`

## Missing Reporting vs. Observed Zero Activity

- Observed zero-count records in cleaned inputs (e.g., `11` biometric rows, `1,653` demographic rows where age counts sum to `0`) are preserved with `*_observed = True` and `total_* = 0`.
- Unobserved `(date, state, district)` combinations retain `*_observed = False` and `pd.NA` in source count columns, preventing artificial zero-inflation of daily averages or rolling windows.
- Zero-denominator ratios (`total_enroll == 0`, `active_pincodes == 0`) and undefined age shares (`total_* == 0`) evaluate to `NaN` cleanly.
- No population-adjusted or synthetic accessibility labels are fabricated.