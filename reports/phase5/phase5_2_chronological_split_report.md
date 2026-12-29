# Phase 5.2 Chronological Split & Target Boundary Report

- **Generated (UTC):** `2026-12-29T16:19:14.180761+00:00`

## 1. Horizon-Aware Origin vs. Target Split Boundaries

- **Initial Training Origins (`train_initial`):** `2025-09-01` to `2025-11-09` (`70` calendar days; origins meeting `>= 14/30d` history begin mid-October).
- **Held-Out Test Target Window (`test`):** `2025-12-01` to `2025-12-31` (`31` calendar days; targets `> 2025-12-31` are `out_of_study_range` with `target_observed = False`).
- **`h = 1` Validation Window:** Origins `2025-11-10` to `2025-11-29` target `2025-11-11` to `2025-11-30` (`0` rows overlap December; unchanged).
- **`h = 7` Horizon-Purged Validation Window:** Candidate origins `2025-11-10` to `2025-11-29` initially targeted `2025-11-17` to `2025-12-06`. Origins **`2025-11-24` to `2025-11-29`** (targeting **`2025-12-01` to `2025-12-06`**) are **purged (`validation_purged_dec_overlap = True`)**, leaving strictly uncontaminated validation origins **`2025-11-10` to `2025-11-23`** (`14` origins/unit, targeting `2025-11-17` to `2025-11-30`).
- **Explicit Boundary Gap (`boundary_gap`):** `2025-11-30` (Sunday, unobserved nationally).
- **Expanding Training Cutoff:** Under `get_expanding_training_mask(..., eval_origin_date=t)`, only observed pairs with `target_date <= t` may enter training.

## 2. Split Breakdown Across Eligible Rows (Post Validation Purging)

| Target | Horizon | Grain | Origin Split | Candidate Elig | Purged Dec Overlap | Remaining Unpurged | In-Range | Out-of-Range | Scorable Targets | Origin Span (Unpurged) | Target Span (Unpurged) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `total_bio` | `h=1` | `district` | `boundary_gap` | 759 | 0 | 759 | 759 | 0 | 757 | 2025-11-30..2025-11-30 | 2025-12-01..2025-12-01 |
| `total_bio` | `h=1` | `district` | `test` | 23,527 | 0 | 23,527 | 22,768 | 759 | 17,538 | 2025-12-01..2025-12-31 | 2025-12-02..2026-01-01 |
| `total_bio` | `h=1` | `district` | `train_initial` | 26,804 | 0 | 26,804 | 26,804 | 0 | 14,116 | 2025-09-14..2025-11-09 | 2025-09-15..2025-11-10 |
| `total_bio` | `h=1` | `district` | `validation` | 15,180 | 0 | 15,180 | 15,180 | 0 | 7,557 | 2025-11-10..2025-11-29 | 2025-11-11..2025-11-30 |
| `total_bio` | `h=1` | `national` | `boundary_gap` | 1 | 0 | 1 | 1 | 0 | 1 | 2025-11-30..2025-11-30 | 2025-12-01..2025-12-01 |
| `total_bio` | `h=1` | `national` | `test` | 31 | 0 | 31 | 30 | 1 | 25 | 2025-12-01..2025-12-31 | 2025-12-02..2026-01-01 |
| `total_bio` | `h=1` | `national` | `train_initial` | 37 | 0 | 37 | 37 | 0 | 20 | 2025-09-14..2025-11-09 | 2025-09-15..2025-11-10 |
| `total_bio` | `h=1` | `national` | `validation` | 20 | 0 | 20 | 20 | 0 | 10 | 2025-11-10..2025-11-29 | 2025-11-11..2025-11-30 |
| `total_bio` | `h=1` | `state` | `boundary_gap` | 36 | 0 | 36 | 36 | 0 | 36 | 2025-11-30..2025-11-30 | 2025-12-01..2025-12-01 |
| `total_bio` | `h=1` | `state` | `test` | 1,116 | 0 | 1,116 | 1,080 | 36 | 864 | 2025-12-01..2025-12-31 | 2025-12-02..2026-01-01 |
| `total_bio` | `h=1` | `state` | `train_initial` | 1,316 | 0 | 1,316 | 1,316 | 0 | 707 | 2025-09-14..2025-11-09 | 2025-09-15..2025-11-10 |
| `total_bio` | `h=1` | `state` | `validation` | 720 | 0 | 720 | 720 | 0 | 360 | 2025-11-10..2025-11-29 | 2025-11-11..2025-11-30 |
| `total_bio` | `h=7` | `district` | `boundary_gap` | 759 | 0 | 759 | 759 | 0 | 754 | 2025-11-30..2025-11-30 | 2025-12-07..2025-12-07 |
| `total_bio` | `h=7` | `district` | `test` | 23,527 | 0 | 23,527 | 18,214 | 5,313 | 12,995 | 2025-12-01..2025-12-31 | 2025-12-08..2026-01-07 |
| `total_bio` | `h=7` | `district` | `train_initial` | 26,804 | 0 | 26,804 | 26,804 | 0 | 10,259 | 2025-09-14..2025-11-09 | 2025-09-21..2025-11-16 |
| `total_bio` | `h=7` | `district` | `validation` | 15,180 | 4,554 | 10,626 | 10,626 | 0 | 3,022 | 2025-11-10..2025-11-23 | 2025-11-17..2025-11-30 |
| `total_bio` | `h=7` | `national` | `boundary_gap` | 1 | 0 | 1 | 1 | 0 | 1 | 2025-11-30..2025-11-30 | 2025-12-07..2025-12-07 |
| `total_bio` | `h=7` | `national` | `test` | 31 | 0 | 31 | 24 | 7 | 19 | 2025-12-01..2025-12-31 | 2025-12-08..2026-01-07 |
| `total_bio` | `h=7` | `national` | `train_initial` | 37 | 0 | 37 | 37 | 0 | 15 | 2025-09-14..2025-11-09 | 2025-09-21..2025-11-16 |
| `total_bio` | `h=7` | `national` | `validation` | 20 | 6 | 14 | 14 | 0 | 4 | 2025-11-10..2025-11-23 | 2025-11-17..2025-11-30 |
| `total_bio` | `h=7` | `state` | `boundary_gap` | 36 | 0 | 36 | 36 | 0 | 36 | 2025-11-30..2025-11-30 | 2025-12-07..2025-12-07 |
| `total_bio` | `h=7` | `state` | `test` | 1,116 | 0 | 1,116 | 864 | 252 | 648 | 2025-12-01..2025-12-31 | 2025-12-08..2026-01-07 |
| `total_bio` | `h=7` | `state` | `train_initial` | 1,316 | 0 | 1,316 | 1,316 | 0 | 526 | 2025-09-14..2025-11-09 | 2025-09-21..2025-11-16 |
| `total_bio` | `h=7` | `state` | `validation` | 720 | 216 | 504 | 504 | 0 | 144 | 2025-11-10..2025-11-23 | 2025-11-17..2025-11-30 |
| `total_demo` | `h=1` | `district` | `boundary_gap` | 759 | 0 | 759 | 759 | 0 | 742 | 2025-11-30..2025-11-30 | 2025-12-01..2025-12-01 |
| `total_demo` | `h=1` | `district` | `test` | 23,529 | 0 | 23,529 | 22,770 | 759 | 20,271 | 2025-12-01..2025-12-31 | 2025-12-02..2026-01-01 |
| `total_demo` | `h=1` | `district` | `train_initial` | 27,636 | 0 | 27,636 | 27,636 | 0 | 14,772 | 2025-09-14..2025-11-09 | 2025-09-15..2025-11-10 |
| `total_demo` | `h=1` | `district` | `validation` | 15,180 | 0 | 15,180 | 15,180 | 0 | 10,544 | 2025-11-10..2025-11-29 | 2025-11-11..2025-11-30 |
| `total_demo` | `h=1` | `national` | `boundary_gap` | 1 | 0 | 1 | 1 | 0 | 1 | 2025-11-30..2025-11-30 | 2025-12-01..2025-12-01 |
| `total_demo` | `h=1` | `national` | `test` | 31 | 0 | 31 | 30 | 1 | 27 | 2025-12-01..2025-12-31 | 2025-12-02..2026-01-01 |
| `total_demo` | `h=1` | `national` | `train_initial` | 37 | 0 | 37 | 37 | 0 | 20 | 2025-09-14..2025-11-09 | 2025-09-15..2025-11-10 |
| `total_demo` | `h=1` | `national` | `validation` | 20 | 0 | 20 | 20 | 0 | 14 | 2025-11-10..2025-11-29 | 2025-11-11..2025-11-30 |
| `total_demo` | `h=1` | `state` | `boundary_gap` | 36 | 0 | 36 | 36 | 0 | 35 | 2025-11-30..2025-11-30 | 2025-12-01..2025-12-01 |
| `total_demo` | `h=1` | `state` | `test` | 1,116 | 0 | 1,116 | 1,080 | 36 | 972 | 2025-12-01..2025-12-31 | 2025-12-02..2026-01-01 |
| `total_demo` | `h=1` | `state` | `train_initial` | 1,325 | 0 | 1,325 | 1,325 | 0 | 715 | 2025-09-14..2025-11-09 | 2025-09-15..2025-11-10 |
| `total_demo` | `h=1` | `state` | `validation` | 720 | 0 | 720 | 720 | 0 | 504 | 2025-11-10..2025-11-29 | 2025-11-11..2025-11-30 |
| `total_demo` | `h=7` | `district` | `boundary_gap` | 759 | 0 | 759 | 759 | 0 | 751 | 2025-11-30..2025-11-30 | 2025-12-07..2025-12-07 |
| `total_demo` | `h=7` | `district` | `test` | 23,529 | 0 | 23,529 | 18,216 | 5,313 | 15,757 | 2025-12-01..2025-12-31 | 2025-12-08..2026-01-07 |
| `total_demo` | `h=7` | `district` | `train_initial` | 27,636 | 0 | 27,636 | 27,636 | 0 | 11,029 | 2025-09-14..2025-11-09 | 2025-09-21..2025-11-16 |
| `total_demo` | `h=7` | `district` | `validation` | 15,180 | 4,554 | 10,626 | 10,626 | 0 | 6,019 | 2025-11-10..2025-11-23 | 2025-11-17..2025-11-30 |
| `total_demo` | `h=7` | `national` | `boundary_gap` | 1 | 0 | 1 | 1 | 0 | 1 | 2025-11-30..2025-11-30 | 2025-12-07..2025-12-07 |
| `total_demo` | `h=7` | `national` | `test` | 31 | 0 | 31 | 24 | 7 | 21 | 2025-12-01..2025-12-31 | 2025-12-08..2026-01-07 |
| `total_demo` | `h=7` | `national` | `train_initial` | 37 | 0 | 37 | 37 | 0 | 15 | 2025-09-14..2025-11-09 | 2025-09-21..2025-11-16 |
| `total_demo` | `h=7` | `national` | `validation` | 20 | 6 | 14 | 14 | 0 | 8 | 2025-11-10..2025-11-23 | 2025-11-17..2025-11-30 |
| `total_demo` | `h=7` | `state` | `boundary_gap` | 36 | 0 | 36 | 36 | 0 | 36 | 2025-11-30..2025-11-30 | 2025-12-07..2025-12-07 |
| `total_demo` | `h=7` | `state` | `test` | 1,116 | 0 | 1,116 | 864 | 252 | 756 | 2025-12-01..2025-12-31 | 2025-12-08..2026-01-07 |
| `total_demo` | `h=7` | `state` | `train_initial` | 1,325 | 0 | 1,325 | 1,325 | 0 | 536 | 2025-09-14..2025-11-09 | 2025-09-21..2025-11-16 |
| `total_demo` | `h=7` | `state` | `validation` | 720 | 216 | 504 | 504 | 0 | 288 | 2025-11-10..2025-11-23 | 2025-11-17..2025-11-30 |
