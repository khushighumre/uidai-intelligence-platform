# Geography Mapping Metadata

This directory defines the explicit, versioned geographic standardization tables used in Phase 2 (`uidai-intelligence-platform/src/data_engineering/geographic_cleaner.py`).

## Files

1. `state_aliases.csv`
   - Columns: `raw_state_normalized, canonical_state, mapping_type, notes`
   - Lookup key: whitespace-collapsed, lowercased raw `state` string (`re.sub(r"\s+", " ", val.strip().lower())`).
   - Maps all verified casing, whitespace, ampersand, typo (`Chhatisgarh`, `Tamilnadu`, `West Bangal`, `West Bengli`, `Westbengal`), historical (`Orissa -> Odisha`, `Pondicherry -> Puducherry`, `Uttaranchal -> Uttarakhand`), and merged Union Territory (`Dadra and Nagar Haveli`, `Daman and Diu`, `The Dadra And Nagar Haveli And Daman And Diu`) variants to the **36 canonical Indian States and Union Territories**.
   - Any label not in `state_aliases.csv` (such as `"100000"` or locality names like `"BALANAGAR"`, `"Darbhanga"`, `"Jaipur"`, `"Madanapalle"`, `"Nagpur"`, `"Puttenahalli"`, `"Raja Annamalai Puram"`) is **quarantined** rather than guessed or retained.

2. `district_aliases.csv`
   - Columns: `canonical_state, raw_district, canonical_district, mapping_type, notes`
   - **State-qualified lookup:** Matches `(canonical_state, raw_district)` (with exact fallback on whitespace-collapsed comparison) so homonymous districts across states (e.g., `Aurangabad` in Bihar vs. Maharashtra; `Bijapur` in Chhattisgarh vs. Karnataka; `Raigarh` in Chhattisgarh vs. Maharashtra; `Hamirpur` in HP vs. UP; `Pratapgarh` in Rajasthan vs. UP; `Bilaspur` in Chhattisgarh vs. HP) are **never merged across state boundaries**.
   - Only verified spelling, transliteration, official renaming, encoding-corruption (`Medchal?malkajgiri` -> `Medchal-Malkajgiri`), and census asterisk (`*`) variants observed in the Phase 1 raw datasets are mapped.
   - Undivided historical districts where a split happened without sub-district disambiguation (e.g., `Andamans`, `Medinipur`) are preserved as-is rather than guessed.
   - Invalid district placeholders (`?`, `100000`, empty/missing) and verified cross-state district misassignments (`Chandigarh` + `Mohali`/`Rupnagar`, `Meghalaya` + `Kamrup`, `Puducherry` + `Cuddalore`/`Viluppuram`) are explicitly **quarantined** with reason codes.

## Design Principles

- **Zero silent fabrication:** Unknown or ambiguous states/districts are never imputed.
- **No blind `.title()` or punctuation stripping:** Preserves hyphens, parenthetical qualifiers, and legitimate acronyms unless explicitly aliased.
- **Traceability:** Every cleaned record retains `state_raw` and `district_raw` alongside canonical `state` and `district`, and summary counts per mapping are exported to `reports/phase2_geography_mapping_summary.csv`.
