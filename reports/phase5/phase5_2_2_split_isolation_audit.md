# Phase 5.2.2 Evaluation Mask Split-Isolation Audit Report

**Audit Timestamp (UTC):** 2026-12-29  
**Audit Result:** **PASS (Hardening Correction Applied)**  
**Scope:** Focused audit of Phase 5.2.1 evaluation masks (`get_validation_eval_mask`, `get_test_eval_mask`, `get_expanding_training_mask`) and split-isolation guarantees without training predictive models or starting Phase 5.3.

---

## 1. Files Inspected
- [split_generator.py](file:///C:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/split_generator.py) (`assign_origin_and_target_splits`, `get_validation_eval_mask`, `get_test_eval_mask`, `get_expanding_training_mask`, `effective_split`, `validation_purged_dec_overlap`)
- [dataset_builder.py](file:///C:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/dataset_builder.py)
- [test_phase5_2_forecasting_framework.py](file:///C:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase5_2_forecasting_framework.py)
- [forecast_split_summary.csv](file:///C:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/data/processed/forecasting/forecast_split_summary.csv)
- [phase5_2_1_horizon_boundary_audit.md](file:///C:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5/phase5_2_1_horizon_boundary_audit.md)

---

## 2. Audit Finding & Defect Identified

### Did the original Phase 5.2.1 masks enforce split membership?
Partially via `origin_split`, **not directly via `effective_split`**:
- In Phase 5.2.1, `get_validation_eval_mask` checked `origin_split == "validation"` and `~validation_purged_dec_overlap`, and re-assigned splits only if `"validation_purged_dec_overlap" not in df.columns`. It did **not** explicitly check `effective_split == "validation"`.
- `get_test_eval_mask` checked `origin_split == "test"`, and re-assigned splits only if `"origin_split" not in df.columns`. It did **not** explicitly check `effective_split == "test"` or `~validation_purged_dec_overlap`.
- While all rows produced by `assign_origin_and_target_splits` happened to yield equivalent sets because `origin_split == "validation"` and `target_date < 2025-12-01` coincided, defense-in-depth split isolation requires checking **`effective_split`** explicitly and recomputing splits unless `_REQUIRED_SPLIT_COLS = {"origin_split", "effective_split", "validation_purged_dec_overlap", "target_in_study_range"}` are all present.

---

## 3. Exact Implementation Changes ([split_generator.py](file:///C:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/split_generator.py))

1. Added `_REQUIRED_SPLIT_COLS = {"origin_split", "effective_split", "validation_purged_dec_overlap", "target_in_study_range"}`.
2. Updated `get_validation_eval_mask(df)` to enforce:
   - `work["effective_split"] == "validation"`
   - `work["origin_split"] == "validation"`
   - `~work["validation_purged_dec_overlap"].eq(True)`
   - `target_date < 2025-12-01`
   - `target_in_study_range == True`
   - `target_observed == True`
   - `eligible_origin == True`
3. Updated `get_test_eval_mask(df)` to enforce:
   - `work["effective_split"] == "test"`
   - `work["origin_split"] == "test"`
   - `~work["validation_purged_dec_overlap"].eq(True)`
   - `target_date >= 2025-12-01`
   - `target_in_study_range == True`
   - `target_observed == True`
   - `eligible_origin == True`

Phase 5.2.1 horizon boundaries and `forecast_split_summary.csv` remain completely unchanged.

---

## 4. Workspace Verification Results (Real Feature Store)

- **Validation Evaluation Mask (`get_validation_eval_mask`):**
  - Total rows: **`28,474`** (`h=1`: `18,989`; `h=7`: `9,485`)
  - Unique `effective_split` values: `['validation']`
  - Realized target date range: `2025-11-11` to `2025-11-29` (`Nov 30` unobserved in bio/demo)
  - Purged rows included: **`0`**
- **Test Evaluation Mask (`get_test_eval_mask`):**
  - Total rows: **`69,893`** (`h=1`: `39,697`; `h=7`: `30,196`)
  - Unique `effective_split` values: `['test']`
  - Realized target date range: `2025-12-02` to `2025-12-29` (`<= 2025-12-31`; bio/demo end `Dec 29`)
  - Purged validation rows included: **`0`**
- **Mask Overlap (`val_mask & test_mask`):** **`0`** rows.

---

## 5. Horizon Boundaries, Cutoff & Missing-vs-Zero Verification
- **`h = 1` validation:** Remains `2025-11-10..2025-11-29` (`0` purged rows).
- **`h = 7` validation:** Remains `2025-11-10..2025-11-23`; `2025-11-24..2025-11-29` (`target_date` `Dec 1–6`) remain `effective_split == "validation_purged_dec_overlap"`.
- **Expanding training cutoff (`get_expanding_training_mask`):** Verified for every date `2025-11-10..2025-12-31` on both `h=1` and `h=7`: `target_observed == True`, `eligible_origin == True`, and `target_date <= eval_origin_date`.
- **Missing vs. Zero:** Observed zeros on valid dates remain in validation/test evaluation; missing dates (`2025-11-30`) and out-of-range dates (`> 2025-12-31`) remain excluded.

---

## 6. Test Suite & Checksum Verification
- **Pytest (`python -m pytest tests/ -v`):** **`35 passed, 0 failed`** (`test_phase5_2_2_evaluation_mask_split_isolation` added in [test_phase5_2_forecasting_framework.py](file:///C:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase5_2_forecasting_framework.py)).
- **Phase 1–3 Checksum Audit:** **`50 / 50` SHA-256 checksums matched (`MISMATCHES: 0`)**.
- **Protected Artifacts:** `UIDAI/`, raw CSVs, Phase 1–3, Phase 4, Phase 5.1, non-split Phase 5.2 outputs, and Phase 5.2.1 outputs remain unchanged. No predictive models were trained.

