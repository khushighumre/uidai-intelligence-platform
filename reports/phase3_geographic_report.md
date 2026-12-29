# Phase 3 Geographic Integration & Coverage Report

- **Generated (UTC):** `2026-12-29T13:15:24.252200+00:00`
- **Canonical States/UTs:** `36`
- **Canonical State-District Pairs:** `807`
- **Districts Observed in All 3 Sources (at least 1 day):** `785`
- **Districts Missing Biometric / Demographic / Enrolment Entirely:** `7` / `2` / `13`

## Outer-Join Observation Breakdown (`district_daily_features`)

- **Total `(date, state, district)` rows:** `81,446`
- **All 3 sources observed:** `45,796` (56.23%)
- **Exactly 2 sources observed:** `21,907` (26.90%)
- **Biometric only:** `1,864`
- **Demographic only:** `4,514`
- **Enrolment only:** `7,365`

## Geographic & Pincode Limitations Preserved

- Multi-state border and historical reorganization pincodes (e.g., Andhra Pradesh / Telangana, Jammu & Kashmir / Ladakh) are preserved with `pincode_multi_state_count` indicators rather than forced into a single guessed state.
- `active_pincodes` counts distinct pincodes with positive activity (`> 0`) per `(date, state, district)` across the union of all three sources, preventing cross-source or cross-district double-counting.
- Legacy undivided districts (e.g., `Andamans`, `Medinipur`) and sub-district/block labels retained from Phase 2 remain state-qualified (`state + district`).