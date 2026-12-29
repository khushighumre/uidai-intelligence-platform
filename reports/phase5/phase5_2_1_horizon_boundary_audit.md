# Phase 5.2.1 Horizon-Aware Validation Boundary Audit Report

- **Audit Timestamp (UTC):** `2026-12-29T16:19:14.180761+00:00`
- **Scope:** Audit and purge `h=7` validation targets overlapping the held-out December (`2025-12-01`..`2025-12-31`) test window without redesigning Phase 5.2 or training predictive models.

## 1. Audit Finding

- **Primary Test Target Window:** Fixed at `2025-12-01` through `2025-12-31`.
- **`h = 1` Status (Unchanged):** Validation origins `2025-11-10`..`2025-11-29` target `2025-11-11`..`2025-11-30` (`< 2025-12-01`). **Purged rows = `0`** across all targets and grains.
- **`h = 7` Boundary Leak Prevented:** Candidate validation origins `2025-11-10`..`2025-11-29` targeted `2025-11-17`..`2025-12-06`. Origins **`2025-11-24`..`2025-11-29`** (`6` origins/geography, targeting **`2025-12-01`..`2025-12-06`**) overlapped December held-out test targets (`9,552` candidate eligible validation rows; `9,496` December observed targets).

## 2. Implemented Purging Rule (`split_generator.py`)

1. `assign_origin_and_target_splits` flags `validation_purged_dec_overlap = (origin_split == 'validation') & (target_date >= '2025-12-01')` and sets `effective_split = 'validation_purged_dec_overlap'`.
2. `get_validation_eval_mask` enforces `origin_split == 'validation'`, `target_date < '2025-12-01'`, `target_in_study_range`, `target_observed`, and `eligible_origin`.
3. `get_test_eval_mask` enforces `origin_split == 'test'`, `target_date >= '2025-12-01'`, `target_in_study_range` (`<= '2025-12-31'`), `target_observed`, and `eligible_origin`.
4. `get_expanding_training_mask` restricts training pairs at origin `t` strictly to `target_date <= t` and `target_observed == True`.

## 3. Validation Window Impact Table (`h=1` vs. `h=7`)

| Target | Horizon | Grain | Candidate Val Origins | Purged Dec Overlap (`2025-11-24..29` -> `12-01..06`) | Remaining Val Origins | Unpurged Val Span | Unpurged Scorable Targets | Purged Dec Targets Blocked |
|---|---:|---|---:|---:|---:|---|---:|---:|
| `total_bio` | `h=1` | `district` | 15,180 | 0 | 15,180 | 2025-11-10..2025-11-29 (`target` 2025-11-11..2025-11-30) | 7,557 | 0 |
| `total_bio` | `h=1` | `national` | 20 | 0 | 20 | 2025-11-10..2025-11-29 (`target` 2025-11-11..2025-11-30) | 10 | 0 |
| `total_bio` | `h=1` | `state` | 720 | 0 | 720 | 2025-11-10..2025-11-29 (`target` 2025-11-11..2025-11-30) | 360 | 0 |
| `total_bio` | `h=7` | `district` | 15,180 | 4,554 | 10,626 | 2025-11-10..2025-11-23 (`target` 2025-11-17..2025-11-30) | 3,022 | 4,548 |
| `total_bio` | `h=7` | `national` | 20 | 6 | 14 | 2025-11-10..2025-11-23 (`target` 2025-11-17..2025-11-30) | 4 | 6 |
| `total_bio` | `h=7` | `state` | 720 | 216 | 504 | 2025-11-10..2025-11-23 (`target` 2025-11-17..2025-11-30) | 144 | 216 |
| `total_demo` | `h=1` | `district` | 15,180 | 0 | 15,180 | 2025-11-10..2025-11-29 (`target` 2025-11-11..2025-11-30) | 10,544 | 0 |
| `total_demo` | `h=1` | `national` | 20 | 0 | 20 | 2025-11-10..2025-11-29 (`target` 2025-11-11..2025-11-30) | 14 | 0 |
| `total_demo` | `h=1` | `state` | 720 | 0 | 720 | 2025-11-10..2025-11-29 (`target` 2025-11-11..2025-11-30) | 504 | 0 |
| `total_demo` | `h=7` | `district` | 15,180 | 4,554 | 10,626 | 2025-11-10..2025-11-23 (`target` 2025-11-17..2025-11-30) | 6,019 | 4,505 |
| `total_demo` | `h=7` | `national` | 20 | 6 | 14 | 2025-11-10..2025-11-23 (`target` 2025-11-17..2025-11-30) | 8 | 6 |
| `total_demo` | `h=7` | `state` | 720 | 216 | 504 | 2025-11-10..2025-11-23 (`target` 2025-11-17..2025-11-30) | 288 | 215 |
