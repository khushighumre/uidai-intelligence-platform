# Phase 1 Validation Report — UIDAI Intelligence Platform

- **Generated (UTC):** `2026-12-29T12:22:50.444501+00:00`
- **Inspection Chunk Size:** `100,000` rows
- **Environment:** Python `3.13.1`, Pandas `2.3.3`, NumPy `2.6.0`

## 1. Executive Summary & Audit Reconciliation

- **Discovered CSV Files:** `12` (209.75 MB / 219,934,416 bytes)
- **Total Verified Rows:** `4,938,837`
- **Overall Date Coverage:** `2025-03-01` to `2025-12-31`
- **Overall Unique Geographic Labels (Raw / Normalized):** `68` / `55` states, `1028` / `999` districts, `19,815` pincodes

### Comparison with Prior Audit Figures

| Metric | Previously Reported | Observed (Verified) | Status / Discrepancy |
|---|---:|---:|---|
| CSV file count | 12 | 12 | Exact match |
| Total rows | ~4,940,000 (approx.) | 4,938,837 | -1,163 rows vs 4.94M rounded figure |

> **Note on Original Repo Documentation Discrepancy:** While the `UIDAI/Dataset/` directory contains these exact 12 raw API CSV files, `UIDAI/README.md` and `UIDAI/analysis/codes/config.py` reference higher/derived counts (e.g., 6.11M augmented records and `corrected_dataset/` / `cleaned/` directories) that are not present in `UIDAI/Dataset/`. Only the 12 original raw CSV files exist in `UIDAI/Dataset/`.

## 2. Category Summary & Cross-File Reconciliation

| Category | Files | Total Rows | Size (MB) | Date Range | Exact Dups (Category) | Key Dups (Category) | Raw States / Districts / Pincodes |
|---|---:|---:|---:|---|---:|---:|---|
| biometric | 4 | 1,861,108 | 78.62 | 2025-03-01 to 2025-12-29 | 94,896 (5.10%) | 94,896 | 57 / 973 / 19,707 |
| demographic | 5 | 2,071,700 | 87.37 | 2025-03-01 to 2025-12-29 | 473,601 (22.86%) | 473,601 | 65 / 982 / 19,742 |
| enrolment | 3 | 1,006,029 | 43.76 | 2025-03-02 to 2025-12-31 | 22,957 (2.28%) | 22,957 | 55 / 984 / 19,463 |

## 3. File-Level Inventory

| Category | Filename | Rows | Cols | Size (MB) | Date Range | Missing Cells | Within-File Exact Dups | Negative Rows | Source Verified |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| biometric | `api_data_aadhar_biometric_0_500000.csv` | 500,000 | 6 | 21.29 | 2025-03-01 to 2025-09-19 | 0 (0.0000%) | 10,318 | 0 | Match (bytes+SHA256) |
| biometric | `api_data_aadhar_biometric_500000_1000000.csv` | 500,000 | 6 | 21.07 | 2025-09-19 to 2025-11-07 | 0 (0.0000%) | 31,222 | 0 | Match (bytes+SHA256) |
| biometric | `api_data_aadhar_biometric_1000000_1500000.csv` | 500,000 | 6 | 21.07 | 2025-11-07 to 2025-12-08 | 0 (0.0000%) | 30,585 | 0 | Match (bytes+SHA256) |
| biometric | `api_data_aadhar_biometric_1500000_1861108.csv` | 361,108 | 6 | 15.19 | 2025-12-08 to 2025-12-29 | 0 (0.0000%) | 21,306 | 0 | Match (bytes+SHA256) |
| demographic | `api_data_aadhar_demographic_0_500000.csv` | 500,000 | 6 | 21.11 | 2025-03-01 to 2025-12-29 | 0 (0.0000%) | 81,207 | 0 | Match (bytes+SHA256) |
| demographic | `api_data_aadhar_demographic_500000_1000000.csv` | 500,000 | 6 | 21.06 | 2025-03-01 to 2025-12-29 | 0 (0.0000%) | 0 | 0 | Match (bytes+SHA256) |
| demographic | `api_data_aadhar_demographic_1000000_1500000.csv` | 500,000 | 6 | 21.10 | 2025-03-01 to 2025-12-29 | 0 (0.0000%) | 27,829 | 0 | Match (bytes+SHA256) |
| demographic | `api_data_aadhar_demographic_1500000_2000000.csv` | 500,000 | 6 | 21.08 | 2025-03-01 to 2025-12-29 | 0 (0.0000%) | 0 | 0 | Match (bytes+SHA256) |
| demographic | `api_data_aadhar_demographic_2000000_2071700.csv` | 71,700 | 6 | 3.03 | 2025-11-25 to 2025-12-29 | 0 (0.0000%) | 0 | 0 | Match (bytes+SHA256) |
| enrolment | `api_data_aadhar_enrolment_0_500000.csv` | 500,000 | 7 | 21.75 | 2025-03-02 to 2025-10-26 | 0 (0.0000%) | 6,036 | 0 | Match (bytes+SHA256) |
| enrolment | `api_data_aadhar_enrolment_500000_1000000.csv` | 500,000 | 7 | 21.75 | 2025-10-26 to 2025-12-31 | 0 (0.0000%) | 15,804 | 0 | Match (bytes+SHA256) |
| enrolment | `api_data_aadhar_enrolment_1000000_1006029.csv` | 6,029 | 7 | 0.26 | 2025-12-31 to 2025-12-31 | 0 (0.0000%) | 0 | 0 | Match (bytes+SHA256) |

## 4. Schema Verification by Category

### `biometric`
- **Expected Columns:** `['date', 'state', 'district', 'pincode', 'bio_age_5_17', 'bio_age_17_']`
- **Schema Consistent Across Files:** `True`
- **Observed Date Formats:** `{"DD-MM-YYYY": 1861108}`

### `demographic`
- **Expected Columns:** `['date', 'state', 'district', 'pincode', 'demo_age_5_17', 'demo_age_17_']`
- **Schema Consistent Across Files:** `True`
- **Observed Date Formats:** `{"DD-MM-YYYY": 2071700}`

### `enrolment`
- **Expected Columns:** `['date', 'state', 'district', 'pincode', 'age_0_5', 'age_5_17', 'age_18_greater']`
- **Schema Consistent Across Files:** `True`
- **Observed Date Formats:** `{"DD-MM-YYYY": 1006029}`

## 5. Data Quality Investigation (Confirmed Errors vs. Potential Anomalies)

### `biometric`
#### Confirmed Errors
- **Exact duplicate rows:** `94,896` total in category (`93,431` within-file + `1,465` cross-file).
- **Missing cells:** `0` (`{"date": 0, "state": 0, "district": 0, "pincode": 0, "bio_age_5_17": 0, "bio_age_17_": 0}`).
- **Invalid / unparseable dates:** `0` (out-of-range dates: `0`).
- **Negative operational counts:** `0` rows.
- **Invalid pincodes (non-numeric, non-6-digit, starting with 0/9, or `100000`):** `0` (samples: `[]`).
- **Numeric/non-alphabetic garbage in state or district:** states=`{}`, numeric districts=`{}`, non-alpha districts=`{'?': 1}`.

#### Potential Anomalies & Suspicious Observations
- **Key-level duplicate records `(date, state, district, pincode)`:** `94,896` total key collisions, of which `0` share the same key with differing operational counts (could represent multiple reporting batches or unmerged split records).
- **State naming variations / non-standard labels:** `57` raw states collapse to `45` normalized labels; case/whitespace variants=8, non-standard labels (`12`): `['Chhatisgarh', 'Dadra & Nagar Haveli', 'Dadra and Nagar Haveli', 'Daman & Diu', 'Daman and Diu', 'Orissa', 'Pondicherry', 'Tamilnadu', 'Uttaranchal', 'WESTBENGAL', 'West Bangal', 'Westbengal']`.
- **District naming variations:** `973` raw districts collapse to `947` normalized labels (`22` case/whitespace/ampersand variant groups).
- **Cross-column geographic collisions (normalized):** `1432` pincodes map to >1 state; `7554` pincodes map to >1 district; `70` districts map to >1 state.
- **Numeric column ranges & extreme counts (>=10,000):** `{"pincode": {"min": 110001, "max": 855456, "invalid_total_count": 0, "non_numeric_count": 0, "invalid_length_count": 0, "invalid_prefix_or_100000_count": 0}, "bio_age_5_17": {"min": 0, "max": 8002, "sum": 34226855, "negative_count": 0, "non_numeric_count": 0, "extreme_high_count_ge_10000": 0}, "bio_age_17_": {"min": 0, "max": 7625, "sum": 35536240, "negative_count": 0, "non_numeric_count": 0, "extreme_high_count_ge_10000": 0}}`

### `demographic`
#### Confirmed Errors
- **Exact duplicate rows:** `473,601` total in category (`109,036` within-file + `364,565` cross-file).
- **Missing cells:** `0` (`{"date": 0, "state": 0, "district": 0, "pincode": 0, "demo_age_5_17": 0, "demo_age_17_": 0}`).
- **Invalid / unparseable dates:** `0` (out-of-range dates: `0`).
- **Negative operational counts:** `0` rows.
- **Invalid pincodes (non-numeric, non-6-digit, starting with 0/9, or `100000`):** `2` (samples: `['100000']`).
- **Numeric/non-alphabetic garbage in state or district:** states=`{'100000': 2}`, numeric districts=`{'100000': 2}`, non-alpha districts=`{}`.

#### Potential Anomalies & Suspicious Observations
- **Key-level duplicate records `(date, state, district, pincode)`:** `473,601` total key collisions, of which `0` share the same key with differing operational counts (could represent multiple reporting batches or unmerged split records).
- **State naming variations / non-standard labels:** `65` raw states collapse to `53` normalized labels; case/whitespace variants=8, non-standard labels (`20`): `['100000', 'BALANAGAR', 'Chhatisgarh', 'Dadra & Nagar Haveli', 'Dadra and Nagar Haveli', 'Daman & Diu', 'Daman and Diu', 'Darbhanga', 'Jaipur', 'Madanapalle', 'Nagpur', 'Orissa', 'Pondicherry', 'Puttenahalli', 'Raja Annamalai Puram', 'Uttaranchal', 'WESTBENGAL', 'West Bangal', 'West Bengli', 'Westbengal']`.
- **District naming variations:** `982` raw districts collapse to `958` normalized labels (`20` case/whitespace/ampersand variant groups).
- **Cross-column geographic collisions (normalized):** `1392` pincodes map to >1 state; `7698` pincodes map to >1 district; `66` districts map to >1 state.
- **Numeric column ranges & extreme counts (>=10,000):** `{"pincode": {"min": 100000, "max": 855456, "invalid_total_count": 2, "non_numeric_count": 0, "invalid_length_count": 0, "invalid_prefix_or_100000_count": 2}, "demo_age_5_17": {"min": 0, "max": 2690, "sum": 4863424, "negative_count": 0, "non_numeric_count": 0, "extreme_high_count_ge_10000": 0}, "demo_age_17_": {"min": 0, "max": 16166, "sum": 44431763, "negative_count": 0, "non_numeric_count": 0, "extreme_high_count_ge_10000": 21}}`

### `enrolment`
#### Confirmed Errors
- **Exact duplicate rows:** `22,957` total in category (`21,840` within-file + `1,117` cross-file).
- **Missing cells:** `0` (`{"date": 0, "state": 0, "district": 0, "pincode": 0, "age_0_5": 0, "age_5_17": 0, "age_18_greater": 0}`).
- **Invalid / unparseable dates:** `0` (out-of-range dates: `0`).
- **Negative operational counts:** `0` rows.
- **Invalid pincodes (non-numeric, non-6-digit, starting with 0/9, or `100000`):** `22` (samples: `['100000']`).
- **Numeric/non-alphabetic garbage in state or district:** states=`{'100000': 22}`, numeric districts=`{'100000': 22}`, non-alpha districts=`{}`.

#### Potential Anomalies & Suspicious Observations
- **Key-level duplicate records `(date, state, district, pincode)`:** `22,957` total key collisions, of which `0` share the same key with differing operational counts (could represent multiple reporting batches or unmerged split records).
- **State naming variations / non-standard labels:** `55` raw states collapse to `44` normalized labels; case/whitespace variants=8, non-standard labels (`11`): `['100000', 'Dadra & Nagar Haveli', 'Dadra and Nagar Haveli', 'Daman & Diu', 'Daman and Diu', 'Orissa', 'Pondicherry', 'The Dadra And Nagar Haveli And Daman And Diu', 'WESTBENGAL', 'West Bangal', 'Westbengal']`.
- **District naming variations:** `984` raw districts collapse to `962` normalized labels (`18` case/whitespace/ampersand variant groups).
- **Cross-column geographic collisions (normalized):** `1196` pincodes map to >1 state; `6558` pincodes map to >1 district; `63` districts map to >1 state.
- **Numeric column ranges & extreme counts (>=10,000):** `{"pincode": {"min": 100000, "max": 855456, "invalid_total_count": 22, "non_numeric_count": 0, "invalid_length_count": 0, "invalid_prefix_or_100000_count": 22}, "age_0_5": {"min": 0, "max": 2688, "sum": 3546965, "negative_count": 0, "non_numeric_count": 0, "extreme_high_count_ge_10000": 0}, "age_5_17": {"min": 0, "max": 1812, "sum": 1720384, "negative_count": 0, "non_numeric_count": 0, "extreme_high_count_ge_10000": 0}, "age_18_greater": {"min": 0, "max": 855, "sum": 168353, "negative_count": 0, "non_numeric_count": 0, "extreme_high_count_ge_10000": 0}}`

## 6. Limitations

- **No silent cleaning performed:** Counts above reflect raw strings (with whitespace trimmed for set comparisons where noted) prior to canonical state/district alias mapping.
- **Geographic reference boundary:** State standard check compares against the 36 official Indian States and Union Territories; district/pincode validity against an external India Post directory is deferred to Phase 2.
- **Key-level collisions:** Records sharing `(date, state, district, pincode)` with different counts require domain confirmation before deciding between summation vs. deduplication.

## 7. Recommendations for Phase 2

1. **Exact Duplicate Removal:** Deduplicate exact identical rows across all files within each category, logging exact counts removed per category.
2. **Geographic Canonicalization:** Build an explicit, versioned state and district alias mapping table (handling legacy names such as `Orissa`, `Uttaranchal`, `Pondicherry`, merged UTs, spelling variants like `West Bangal` / `Chhatisgarh`, and case/whitespace inconsistencies) and quarantine invalid numeric labels (e.g., `100000`).
3. **Pincode & Date Validation Rules:** Parse dates explicitly using `%d-%m-%Y`, enforce 6-digit Indian pincode rules (rejecting/quarantining `100000` and invalid prefixes), and resolve multi-state/multi-district pincodes.
4. **Key-Collision Aggregation Policy:** Inspect non-exact `(date, state, district, pincode)` collisions to determine whether operational counts should be summed per key after deduplicating exact rows.
5. **Immutable Raw Storage:** Keep `data/raw/` strictly read-only and write cleaned Phase 2 datasets to `data/processed/` or `data/cleaned/`.
