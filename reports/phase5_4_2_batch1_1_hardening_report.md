# Phase 5.4.2 Batch 1.1 — Defensive Hardening of ML Feature Construction

**Status:** Complete (**No ML models trained; Batch 2 not started.**)

---

## 1. Files Inspected

- [ml_features.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/ml_features.py)
- [test_phase5_4_2_ml_features.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase5_4_2_ml_features.py)
- [phase5_4_ml.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_4_ml.yaml)
- [dataset_builder.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/dataset_builder.py)

---

## 2. Files Created or Modified

- **Modified:** [ml_features.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/ml_features.py)
- **Modified:** [test_phase5_4_2_ml_features.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase5_4_2_ml_features.py)
- **Created:** [phase5_4_2_batch1_1_hardening_report.md](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_2_batch1_1_hardening_report.md)
- **Protected Artifacts:** Unchanged (`UIDAI/`, raw CSVs, Phase 1–5.4.1 reports/configs/datasets/notebooks/baselines untouched; `ml_models.py` not created).

---

## 3. Duplicate Identity Validation Implemented

- Added `COMPOSITE_IDENTITY_COLUMNS = ("geography_level", "geography_id", "target_name", "forecast_horizon", "forecast_origin_date")` and centralized `validate_unique_identities(df)` in `ml_features.py`.
- **Batch 1.1.1 Correction (`forecast_horizon` pre-integer validation):** Before casting to `np.int64`, `validate_unique_identities` explicitly rejects null/missing values, booleans (`bool`/`np.bool_`), non-numeric strings, `±inf`, and fractional values (`np.floor(h) != h`, e.g., `1.5`), preventing silent truncation or rounding while preserving exact integer values (including integer floats such as `1.0`).
- **Batch 1.1.2 Correction (`np.int64` representable range validation):** Before converting to `np.int64`, `validate_unique_identities` rejects any finite integer or float values outside `[-2**63, 2**63 - 1]` across signed/unsigned integer dtypes (`uint64 > 2**63 - 1`), Python `int` object Series (`2**63`, `-2**63 - 1`), and `float64` (`< -9223372036854775808.0` or `>= 9223372036854775808.0`, avoiding float64 precision loss at `2**63 - 1`), raising a clear `ValueError` without wrap-around or truncation.
- **Batch 1.1.3 Correction (Pandas nullable `"UInt64"` extension dtype):** Replaced `h_raw.dtype == np.uint64` with `pd.api.types.is_unsigned_integer_dtype(h_raw.dtype)` and exact `np.uint64` comparison (`h_raw.to_numpy(dtype=np.uint64) > np.uint64(_INT64_MAX)`), catching pandas nullable `"UInt64"` values `> 2**63 - 1` while preserving valid `"UInt64"` values up through `np.iinfo(np.int64).max`.
- Normalizes only the 5 identity columns without mutating or copying the full DataFrame, detects any duplicates (`duplicated(keep=False)`), never deduplicates silently, and raises `ValueError` reporting both the total duplicate row count, distinct duplicate key count, and sample keys.
- Preserves valid distinct rows sharing geography/origin across different `target_name`, `forecast_horizon`, or `geography_level`.
- Enforced at both source validation (`validate_source_panel`) and output feature safety (`validate_feature_origin_safety`).

---

## 4. Numerical Finiteness Validation Implemented

- Added centralized `validate_numerical_finiteness(df, columns, allow_nan=True, context="predictors")` in `ml_features.py`.
- Rejects `+inf` and `-inf` across all numeric source predictors, constructed `ML_NUMERIC_PREDICTOR_COLUMNS` (including derived `trailing_7d_vs_14d_ratio`), and observed `target_value` rows with exact `+inf` / `-inf` counts per column.
- Preserves legitimate `NaN` predictor values (no zero replacement or infinity coercion).

---

## 5. Target Integrity Validation Implemented

- Added centralized `validate_target_integrity(df)` in `ml_features.py` enforcing:
  - `target_observed` contains zero nulls and strictly valid boolean values only (rejecting `int`, `float`, and `str` representations).
  - When `target_observed == True`: `target_value` must be numeric, non-`NaN`, finite (no `+inf`/`-inf`), and `>= 0` (preserving genuine `0.0` as valid).
  - When `target_observed == False`: `target_value` must remain `NaN` (rejecting non-`NaN` coerced or zero-filled unobserved rows).
- Enforced in both `validate_source_panel` and `validate_feature_origin_safety`.

---

## 6. Hardening Tests Added (`tests/test_phase5_4_2_ml_features.py`)

1. `test_duplicate_composite_identity_rejection_and_legitimate_keys` — verifies zero duplicates on shuffled valid multi-target/horizon/grain data, preserves 4 legitimate rows sharing `(geography, origin)` across targets/horizons, and rejects an injected exact duplicate identity with explicit row/key counts.
2. `test_numerical_finiteness_rejects_infinity_preserves_nan[inf|-inf]` — verifies predictor `NaN`s remain valid while `+inf` and `-inf` in predictors or observed targets fail cleanly.
3. `test_target_integrity_hardening_all_error_cases` — verifies valid positive/zero observed and `NaN` unobserved targets pass, while null `target_observed`, `int`/`str` `target_observed`, negative observed target, missing (`NaN`) observed target, and non-`NaN` unobserved target all raise clear `ValueError` exceptions.
4. `test_composite_identity_horizon_validation_rejects_fractional_null_nonnumeric_and_inf` (**Batch 1.1.1 Correction**) — verifies valid integer horizons (`1`, `7`, exact float `1.0`) pass and duplicate `(1, 1.0)` triggers duplicate-identity rejection, while fractional (`1.5`), null (`None`), `+inf`, `-inf`, non-numeric strings (`"one"`), and boolean (`True`/`False`) horizons all raise explicit `ValueError` errors without silent truncation or rounding.
5. `test_composite_identity_horizon_int64_range_boundaries` (**Batch 1.1.2 Correction**) — verifies exact `np.iinfo(np.int64).min`/`max` pass without precision loss while positive and negative out-of-range finite integers (`1e25`, `float(2**63)`, Python `2**63`, `uint64(2**63)`, `-1e25`, Python `-2**63 - 1`) raise clear `ValueError` exceptions citing the `np.int64` range constraint.
6. `test_composite_identity_horizon_nullable_uint64_extension_dtype` (**Batch 1.1.3 Correction**) — verifies `pd.Series([1, 7], dtype="UInt64")` and `pd.Series([np.iinfo(np.int64).max, 7], dtype="UInt64")` pass cleanly while `pd.Series([2**63, 7], dtype="UInt64")` raises `ValueError` before casting.

---

## 7. Exact Test Execution Results

1. **Targeted ML Feature Suite (post Batch 1.1.3 correction):**
   `python -m pytest tests/test_phase5_4_2_ml_features.py -v`
   → **`19 passed in 28.47s`** (`0` failed, `0` skipped).
2. **Relevant Phase 5 Forecasting Suite (post Batch 1.1.3 correction):**
   `python -m pytest tests/test_phase5_4_2_ml_features.py tests/test_phase5_1_feasibility.py tests/test_phase5_2_forecasting_framework.py tests/test_phase5_3_1_colab_setup.py tests/test_phase5_3_2_baseline_experiment.py -v`
   → **`38 passed in 133.55s (0:02:13)`** (`0` failed, `0` skipped).

---

## 8. Protected Artifact Checksum Verification

- Verified **`132 / 132`** protected Phase 1–5.4.1 artifacts (raw datasets, feature store Parquets, Phase 1–5.4.1 reports, YAML/CSV configs, notebooks, Phase 5.3.2 baseline manifests/predictions/metrics/plots, and existing `src/forecasting/` modules) via SHA-256 before and after Batch 1.1 changes: **`MISMATCHES=0`**.

---

## 9. Limitations / Unresolved Issues

- None. Existing feature generation schemas and leakage safeguards remain intact. Awaiting approval before starting Batch 2 (`ml_models.py`).
