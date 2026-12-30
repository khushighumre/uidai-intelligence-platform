# Windows vs. Google Colab ML Preprocessing Reproducibility Diagnostic

- **Generated Date:** `2026-12-30`
- **Scope & Safety:** Strictly read-only, in-memory diagnostic executed against the existing Phase 3 processed feature store (`data/processed/feature_store/`) using unmodified `load_prepared_forecasting_source`, `build_ml_feature_dataframe`, `build_validation_cutoff_slices`, `split_ml_features_target_meta`, and `build_tree_preprocessor`. Zero models trained, zero code/manifests/artifacts altered.
- **Target Slice Evaluated:** `target_name = "total_demo"`, `horizon = 1`, `geography_level = "state"`, `validation_cutoff = "2025-11-09"`, `random_seed = 42`, `target_encoder_cv = 5`.

---

## 1. Windows vs. Google Colab Side-by-Side Comparison

| Metric / Check | Google Colab Reference | Windows Local Observed | Status |
|---|---|---|---|
| **Dataset Fingerprint (SHA-256)** | `53816c37c9c028146337cdcfdfe79ee3eb6400114c2716116f88c763ba53b1b8` | `53816c37c9c028146337cdcfdfe79ee3eb6400114c2716116f88c763ba53b1b8` | **`EXACT MATCH`** |
| **Dataset Shape** | `(388448, 36)` | `(388448, 36)` | **`EXACT MATCH`** |
| **Training Row Count** | `679` | `679` | **`EXACT MATCH`** |
| **Training Feature Count** | `26` | `26` | **`EXACT MATCH`** |
| **Transformed Matrix Shape** | `(679, 26)` | `(679, 26)` | **`EXACT MATCH`** |
| **Transformed Matrix Dtype** | `float64` | `float64` | **`EXACT MATCH`** |
| **NaN Count (`X_array`)** | `74` | `74` | **`EXACT MATCH`** |
| **Inf Count (`X_array`)** | `0` | `0` | **`EXACT MATCH`** |
| **Matrix SHA-256 (contiguous bytes)** | `d063c1c8e68ce151668d40a197ce76a04e4baaddbc546c60776f3b4c8cf27203` | `d063c1c8e68ce151668d40a197ce76a04e4baaddbc546c60776f3b4c8cf27203` | **`EXACT MATCH`** |
| **Target SHA-256 (contiguous bytes)** | `62f29b5f0957777d84f581a69b37183870c4f939e678ab0997dd0e7cf0b3692d` | `62f29b5f0957777d84f581a69b37183870c4f939e678ab0997dd0e7cf0b3692d` | **`EXACT MATCH`** |
| **TargetEncoder Categories (`geography_id`)** | Not printed in reference table | `36` states sorted alphabetically (`Andaman And Nicobar Islands` .. `West Bengal`) | **`NOT VERIFIED`** *(category values consistent via Matrix SHA-256 match)* |
| **State OrdinalEncoder Categories (`parent_state`)** | Not printed in reference table | `36` states sorted alphabetically (`Andaman And Nicobar Islands` .. `West Bengal`) | **`NOT VERIFIED`** *(category values consistent via Matrix SHA-256 match)* |
| **Python / Package Versions** | Not printed in reference table | `Python 3.13.1`, `NumPy 2.6.0`, `Pandas 2.3.3`, `scikit-learn 1.8.0`, `XGBoost 3.2.0` | **`NOT VERIFIED`** |
| **OS / Architecture** | Not printed in reference table (Colab Linux VM) | `Windows-11-10.0.26200-SP0`, `AMD64 / ('64bit', 'WindowsPE')` | **`NOT VERIFIED`** *(expected cross-OS difference)* |

*(Note: `X_array` returned by `ColumnTransformer` had flags `C_CONTIGUOUS=False, F_CONTIGUOUS=True`; both `np.ascontiguousarray(X_array).tobytes()` and `X_array.tobytes()` yielded identical SHA-256 `d063c1c8...` because `ndarray.tobytes()` serializes in C-order by default.)*

---

## 2. Observed Encoder Categories on Windows (`36` States/UTs)

Both `geo_te` (`TargetEncoder`) and `state_ord` (`OrdinalEncoder`) learned the identical canonical list of `36` sorted states/UTs:
`['Andaman And Nicobar Islands', 'Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 'Chandigarh', 'Chhattisgarh', 'Dadra And Nagar Haveli And Daman And Diu', 'Delhi', 'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jammu And Kashmir', 'Jharkhand', 'Karnataka', 'Kerala', 'Ladakh', 'Lakshadweep', 'Madhya Pradesh', 'Maharashtra', 'Manipur', 'Meghalaya', 'Mizoram', 'Nagaland', 'Odisha', 'Puducherry', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil Nadu', 'Telangana', 'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal']`

---

## 3. Discrepancy Analysis & Evidence-Based Conclusions

- **Discrepancies Found:** **`0`** across all `10` comparable Colab reference metrics and SHA-256 checksums.
- **Root-Cause Verification Not Needed:** Because both the target vector (`62f29b5f...`) and the full preprocessed floating-point matrix (`d063c1c8...`, including all `24` numeric predictors with `74` preserved `NaN`s, `5`-fold shuffled `TargetEncoder` out-of-fold values with `random_state=42`, and `OrdinalEncoder` codes) are **bit-for-bit identical** between Google Colab and Windows 11, row ordering, cutoff mask construction, feature dtypes, missing-value semantics, and cross-fitted target encoding are verified 100% deterministic across both environments.
- **Limitations:** While preprocessing determinism is bit-exact for the tested `(total_demo, h=1, state, cutoff=2025-11-09)` fold, downstream tree/boosting estimators (`XGBoost`, `HistGBR`, `RandomForest`) were not trained or compared here, and Colab-side runtime library versions / category lists were not printed in the supplied Colab reference summary.
