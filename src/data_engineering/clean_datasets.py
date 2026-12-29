"""Phase 2 Advanced Data Cleaning & Geographic Standardisation Pipeline.

Processes raw CSVs (biometric, demographic, enrolment) one category at a time
in bounded chunks, writes clean and quarantined Parquet datasets, and verifies
strict row conservation:
    Original rows == Cleaned rows + Quarantined rows + Exact duplicates removed
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .cleaning_report import write_phase2_reports
from .date_cleaner import validate_and_parse_dates
from .duplicate_handler import CategoryDuplicateTracker, FileDuplicateStats, compute_row_hashes
from .geographic_cleaner import GeographicCleaner
from .numeric_validator import DEFAULT_EXTREME_VALUE_THRESHOLD, validate_operational_counts
from .pincode_validator import classify_pincode_state_conflicts, validate_pincode_format
from .quarantine_manager import QuarantineManager

LOGGER = logging.getLogger("uidai.phase2.clean")

CATEGORY_SCHEMAS: dict[str, tuple[str, ...]] = {
    "biometric": ("date", "state", "district", "pincode", "bio_age_5_17", "bio_age_17_"),
    "demographic": ("date", "state", "district", "pincode", "demo_age_5_17", "demo_age_17_"),
    "enrolment": ("date", "state", "district", "pincode", "age_0_5", "age_5_17", "age_18_greater"),
}


def _natural_sort_key(text: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def _build_quarantine_annotations(
    row_indices: list[int],
    date_res: Any,
    num_res: Any,
    geo_res: Any,
    pin_res: Any,
) -> tuple[list[str], list[str]]:
    """Build deterministic primary quarantine_reason and full triggering_rule list."""
    reasons: list[str] = []
    rules: list[str] = []

    for idx in row_indices:
        triggered: list[str] = []
        if date_res.missing_mask.loc[idx]:
            triggered.append("missing_date")
        elif date_res.unparseable_mask.loc[idx]:
            triggered.append("invalid_date_format")
        elif date_res.out_of_range_mask.loc[idx]:
            triggered.append("out_of_range_date")

        if num_res.missing_mask.loc[idx]:
            triggered.append("missing_numeric")
        if num_res.non_numeric_mask.loc[idx]:
            triggered.append("non_numeric_operational_count")
        if num_res.fractional_mask.loc[idx]:
            triggered.append("fractional_operational_count")
        if num_res.negative_mask.loc[idx]:
            triggered.append("negative_operational_count")

        if geo_res.placeholder_100000_mask.loc[idx]:
            triggered.append("placeholder_geography_100000")
        if geo_res.district_question_mark_mask.loc[idx]:
            triggered.append("district_question_mark")
        if geo_res.missing_mask.loc[idx]:
            triggered.append("missing_geography")
        if geo_res.unmapped_state_mask.loc[idx]:
            triggered.append("unmapped_or_non_state_label")
        if geo_res.cross_state_district_mask.loc[idx]:
            triggered.append("cross_state_district_mismatch")
        if geo_res.invalid_district_mask.loc[idx]:
            triggered.append("invalid_district_value")

        if pin_res.missing_mask.loc[idx]:
            triggered.append("missing_pincode")
        elif pin_res.placeholder_mask.loc[idx]:
            triggered.append("placeholder_pincode_100000")
        elif pin_res.invalid_format_mask.loc[idx]:
            triggered.append("invalid_pincode_format")

        # Priority order for primary reason
        if any(t in triggered for t in ("missing_date", "invalid_date_format", "out_of_range_date")):
            primary = "invalid_or_missing_date"
        elif any(
            t in triggered
            for t in (
                "missing_numeric",
                "non_numeric_operational_count",
                "fractional_operational_count",
                "negative_operational_count",
            )
        ):
            primary = "invalid_or_negative_numeric"
        elif "placeholder_geography_100000" in triggered:
            primary = "placeholder_geography_100000"
        elif "district_question_mark" in triggered:
            primary = "invalid_district_placeholder_question_mark"
        elif "missing_geography" in triggered:
            primary = "missing_geography"
        elif "unmapped_or_non_state_label" in triggered:
            primary = "unmapped_or_non_state_label"
        elif "cross_state_district_mismatch" in triggered:
            primary = "cross_state_district_mismatch"
        elif "invalid_district_value" in triggered:
            primary = "invalid_district_value"
        elif any(t in triggered for t in ("missing_pincode", "placeholder_pincode_100000", "invalid_pincode_format")):
            primary = "invalid_or_placeholder_pincode"
        else:
            primary = "unknown_validation_failure"

        reasons.append(primary)
        rules.append("|".join(triggered) if triggered else primary)

    return reasons, rules


def _verify_clean_parquet(
    clean_path: Path,
    operational_cols: list[str],
    expected_rows: int,
) -> dict[str, bool]:
    """Reopen Parquet output and verify schema, dates, non-negativity, and zero duplicates."""
    if expected_rows == 0:
        df = pd.read_parquet(clean_path)
        return {
            "parquet_reopenable": len(df) == 0,
            "zero_exact_duplicates": True,
            "all_dates_valid": True,
            "all_counts_non_negative": True,
        }

    seen_hashes: set[int] = set()
    dup_found = False
    invalid_dates = False
    negative_found = False
    total_read = 0
    raw_equiv_cols = ["date", "state_raw", "district_raw", "pincode", *operational_cols]

    with clean_path.open("rb") as fh:
        pf = pq.ParquetFile(fh)
        for batch in pf.iter_batches(batch_size=100_000):
            pdf = batch.to_pandas()
            total_read += len(pdf)
            if pdf["date"].isna().any():
                invalid_dates = True
            for col in operational_cols:
                if pdf[col].isna().any() or (pdf[col] < 0).any():
                    negative_found = True
            # Check exact duplicates across raw-equivalent columns
            for h in compute_row_hashes(pdf[raw_equiv_cols].astype(str)):
                if h in seen_hashes:
                    dup_found = True
                    break
                seen_hashes.add(h)

    return {
        "parquet_reopenable": total_read == expected_rows,
        "zero_exact_duplicates": not dup_found,
        "all_dates_valid": not invalid_dates,
        "all_counts_non_negative": not negative_found,
    }


def clean_category(
    category: str,
    raw_cat_dir: Path,
    processed_dir: Path,
    quarantine_dir: Path,
    state_aliases_path: Path,
    district_aliases_path: Path,
    chunk_size: int = 100_000,
    extreme_threshold: int = DEFAULT_EXTREME_VALUE_THRESHOLD,
) -> dict[str, Any]:
    """Clean one dataset category end-to-end with bounded memory."""
    if category not in CATEGORY_SCHEMAS:
        raise ValueError(f"Unsupported category: {category}")
    if not raw_cat_dir.is_dir():
        raise FileNotFoundError(f"Raw category directory missing: {raw_cat_dir}")

    csv_files = sorted(
        [p for p in raw_cat_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"],
        key=lambda p: _natural_sort_key(p.name),
    )
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_cat_dir}")

    expected_cols = list(CATEGORY_SCHEMAS[category])
    operational_cols = [c for c in expected_cols if c not in ("date", "state", "district", "pincode")]

    dup_tracker = CategoryDuplicateTracker(category=category)
    geo_cleaner = GeographicCleaner(
        state_aliases_path=state_aliases_path,
        district_aliases_path=district_aliases_path,
    )
    quarantine_path = quarantine_dir / f"{category}_quarantine.parquet"
    quarantine_mgr = QuarantineManager(
        output_path=quarantine_path,
        category=category,
        raw_columns=expected_cols,
    )

    clean_path = processed_dir / f"{category}_clean.parquet"
    tmp_pass1_path = processed_dir / f"._{category}_pass1_tmp.parquet"
    processed_dir.mkdir(parents=True, exist_ok=True)
    if tmp_pass1_path.exists():
        tmp_pass1_path.unlink()

    pass1_writer: pq.ParquetWriter | None = None
    pass1_schema: pa.Schema | None = None
    pass1_rows = 0

    pincode_state_counts: dict[str, Counter[str]] = defaultdict(Counter)
    raw_unique_states: set[str] = set()
    raw_unique_districts: set[str] = set()

    # Pass 1: exact dedup + date/numeric/geo/pincode-format checks
    for csv_path in csv_files:
        LOGGER.info("Cleaning [%s] %s", category, csv_path.name)
        file_stat = FileDuplicateStats(category=category, file_name=csv_path.name)
        file_seen_hashes: set[int] = set()

        reader = pd.read_csv(csv_path, dtype=str, keep_default_na=False, chunksize=chunk_size)
        for chunk in reader:
            if chunk.empty:
                continue
            if list(chunk.columns) != expected_cols:
                raise ValueError(
                    f"Schema mismatch in {csv_path}: expected {expected_cols}, got {list(chunk.columns)}"
                )

            raw_unique_states.update(chunk["state"].str.strip().unique().tolist())
            raw_unique_districts.update(chunk["district"].str.strip().unique().tolist())

            dedup_chunk = dup_tracker.deduplicate_chunk(chunk, file_seen_hashes, file_stat)
            if dedup_chunk.empty:
                continue

            date_res = validate_and_parse_dates(dedup_chunk["date"])
            num_res = validate_operational_counts(dedup_chunk, operational_cols, extreme_threshold=extreme_threshold)
            geo_res = geo_cleaner.clean_chunk(dedup_chunk["state"], dedup_chunk["district"])
            pin_res = validate_pincode_format(dedup_chunk["pincode"])

            pass_mask = date_res.valid_mask & num_res.valid_mask & geo_res.valid_mask & pin_res.valid_mask

            fail_mask = ~pass_mask
            if fail_mask.any():
                fail_indices = dedup_chunk.index[fail_mask].tolist()
                q_reasons, q_rules = _build_quarantine_annotations(
                    fail_indices, date_res, num_res, geo_res, pin_res
                )
                quarantine_mgr.write_chunk(
                    dedup_chunk.loc[fail_mask],
                    source_file=csv_path.name,
                    reasons=q_reasons,
                    rules=q_rules,
                )

            if pass_mask.any():
                pass_df = pd.DataFrame(index=dedup_chunk.index[pass_mask])
                pass_df["date"] = date_res.parsed_dates.loc[pass_mask].astype("datetime64[ns]")
                pass_df["state"] = geo_res.state_clean.loc[pass_mask].astype(str)
                pass_df["district"] = geo_res.district_clean.loc[pass_mask].astype(str)
                pass_df["pincode"] = pin_res.cleaned_pincode.loc[pass_mask].astype(str)
                for col in operational_cols:
                    pass_df[col] = num_res.cleaned_columns[col].loc[pass_mask].astype(np.int64)
                pass_df["state_raw"] = geo_res.state_raw.loc[pass_mask].astype(str)
                pass_df["district_raw"] = geo_res.district_raw.loc[pass_mask].astype(str)
                pass_df["date_raw"] = dedup_chunk.loc[pass_mask, "date"].astype(str)
                pass_df["source_file"] = csv_path.name
                pass_df["is_extreme_value"] = num_res.extreme_value_mask.loc[pass_mask].astype(bool)

                for pin_v, st_v in zip(pass_df["pincode"].tolist(), pass_df["state"].tolist()):
                    pincode_state_counts[pin_v][st_v] += 1

                pass1_rows += len(pass_df)
                table = pa.Table.from_pandas(pass_df, preserve_index=False)
                if pass1_writer is None:
                    pass1_schema = table.schema
                    pass1_writer = pq.ParquetWriter(tmp_pass1_path, pass1_schema, compression="snappy")
                else:
                    table = table.cast(pass1_schema)
                pass1_writer.write_table(table)

        dup_tracker.file_stats.append(file_stat)

    if pass1_writer is not None:
        pass1_writer.close()

    # Cross-row pincode-to-state conflict audit
    conflict_q_map, multi_state_pincodes, conflict_audit_rows = classify_pincode_state_conflicts(
        pincode_state_counts
    )
    for row in conflict_audit_rows:
        row["category"] = category

    # Pass 2: stream pass1 Parquet, quarantine non-adjacent pincode conflicts, write final clean Parquet
    clean_cols_order = [
        "date",
        "state",
        "district",
        "pincode",
        *operational_cols,
        "state_raw",
        "district_raw",
        "source_file",
        "is_extreme_value",
        "pincode_multi_state_flag",
    ]
    clean_writer: pq.ParquetWriter | None = None
    clean_schema: pa.Schema | None = None
    clean_rows = 0
    extreme_flagged = 0
    quarantined_conflict_rows = 0
    clean_unique_states: set[str] = set()
    clean_unique_districts: set[str] = set()
    seen_canonical_keys: set[int] = set()
    post_std_key_collisions = 0

    if tmp_pass1_path.exists():
        with tmp_pass1_path.open("rb") as fh:
            pf_pass1 = pq.ParquetFile(fh)
            for batch in pf_pass1.iter_batches(batch_size=chunk_size):
                pdf = batch.to_pandas()
                if conflict_q_map:
                    is_conflict_q = pd.Series(
                        [
                            st in conflict_q_map.get(pin, set())
                            for pin, st in zip(pdf["pincode"].tolist(), pdf["state"].tolist())
                        ],
                        index=pdf.index,
                    )
                else:
                    is_conflict_q = pd.Series(False, index=pdf.index)

                if is_conflict_q.any():
                    q_sub = pdf.loc[is_conflict_q]
                    quarantined_conflict_rows += len(q_sub)
                    # Reconstruct original raw columns faithfully
                    for src_f, grp in q_sub.groupby("source_file", sort=False):
                        raw_equiv = pd.DataFrame(
                            {
                                "date": grp["date_raw"].astype(str),
                                "state": grp["state_raw"].astype(str),
                                "district": grp["district_raw"].astype(str),
                                "pincode": grp["pincode"].astype(str),
                                **{col: grp[col].astype(str) for col in operational_cols},
                            },
                            index=grp.index,
                        )
                        quarantine_mgr.write_chunk(
                            raw_equiv,
                            source_file=str(src_f),
                            reasons=["unresolved_pincode_state_conflict"] * len(grp),
                            rules=["non_adjacent_pincode_state_conflict"] * len(grp),
                        )

                keep_df = pdf.loc[~is_conflict_q].copy()
                if keep_df.empty:
                    continue

                keep_df["pincode_multi_state_flag"] = keep_df["pincode"].isin(multi_state_pincodes)
                final_df = keep_df[clean_cols_order].copy()

                clean_rows += len(final_df)
                extreme_flagged += int(final_df["is_extreme_value"].sum())
                clean_unique_states.update(final_df["state"].unique().tolist())
                clean_unique_districts.update(final_df["district"].unique().tolist())

                # Audit post-standardization key collisions on (date, state, district, pincode)
                key_df = final_df[["date", "state", "district", "pincode"]].copy()
                key_df["date"] = key_df["date"].dt.strftime("%Y-%m-%d")
                for kh in compute_row_hashes(key_df):
                    if kh in seen_canonical_keys:
                        post_std_key_collisions += 1
                    else:
                        seen_canonical_keys.add(kh)

                out_table = pa.Table.from_pandas(final_df, preserve_index=False)
                if clean_writer is None:
                    clean_schema = out_table.schema
                    clean_writer = pq.ParquetWriter(clean_path, clean_schema, compression="snappy")
                else:
                    out_table = out_table.cast(clean_schema)
                clean_writer.write_table(out_table)

        tmp_pass1_path.unlink()

    if clean_writer is None:
        empty_clean: dict[str, Any] = {
            "date": pd.Series([], dtype="datetime64[ns]"),
            "state": pd.Series([], dtype="object"),
            "district": pd.Series([], dtype="object"),
            "pincode": pd.Series([], dtype="object"),
            **{col: pd.Series([], dtype="int64") for col in operational_cols},
            "state_raw": pd.Series([], dtype="object"),
            "district_raw": pd.Series([], dtype="object"),
            "source_file": pd.Series([], dtype="object"),
            "is_extreme_value": pd.Series([], dtype="bool"),
            "pincode_multi_state_flag": pd.Series([], dtype="bool"),
        }
        empty_table = pa.Table.from_pandas(pd.DataFrame(empty_clean), preserve_index=False)
        clean_writer = pq.ParquetWriter(clean_path, empty_table.schema, compression="snappy")
        clean_writer.write_table(empty_table)
    clean_writer.close()

    quarantine_mgr.close()

    orig_rows = sum(s.raw_rows for s in dup_tracker.file_stats)
    within_dups = sum(s.within_file_duplicates for s in dup_tracker.file_stats)
    cross_dups = sum(s.cross_file_duplicates for s in dup_tracker.file_stats)
    total_dups = within_dups + cross_dups
    total_quar = quarantine_mgr.total_quarantined

    if orig_rows != (clean_rows + total_quar + total_dups):
        raise AssertionError(
            f"Row conservation failed for {category}: orig={orig_rows}, "
            f"clean={clean_rows}, quar={total_quar}, dups={total_dups}"
        )

    verification = _verify_clean_parquet(clean_path, operational_cols, clean_rows)
    allowed_multistate = sum(
        1 for r in conflict_audit_rows if r["classification"] == "allowed_border_or_reorganization_overlap"
    )

    return {
        "category": category,
        "original_rows": orig_rows,
        "within_file_duplicates": within_dups,
        "cross_file_duplicates": cross_dups,
        "exact_duplicates_removed": total_dups,
        "quarantined_rows": total_quar,
        "cleaned_rows": clean_rows,
        "post_standardization_key_collisions": post_std_key_collisions,
        "raw_unique_states": len(raw_unique_states),
        "clean_unique_states": len(clean_unique_states),
        "raw_unique_districts": len(raw_unique_districts),
        "clean_unique_districts": len(clean_unique_districts),
        "allowed_multistate_pincodes": allowed_multistate,
        "quarantined_pincode_conflicts": quarantined_conflict_rows,
        "extreme_value_rows_flagged": extreme_flagged,
        "file_duplicate_stats": dup_tracker.file_stats,
        "geography_mapping_rows": geo_cleaner.mapping_summary_rows(),
        "pincode_conflict_audit_rows": conflict_audit_rows,
        "quarantine_reason_counts": quarantine_mgr.reason_counts,
        "verification": verification,
    }


def run_cleaning_pipeline(
    raw_dir: Path,
    processed_dir: Path,
    reports_dir: Path,
    geography_config_dir: Path,
    chunk_size: int = 100_000,
    extreme_threshold: int = DEFAULT_EXTREME_VALUE_THRESHOLD,
) -> dict[str, Any]:
    """Run Phase 2 cleaning sequentially across all three categories."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw directory does not exist: {raw_dir}")

    quarantine_dir = processed_dir / "quarantine"
    state_aliases_path = geography_config_dir / "state_aliases.csv"
    district_aliases_path = geography_config_dir / "district_aliases.csv"

    category_results: dict[str, dict[str, Any]] = {}
    duplicate_rows: list[dict[str, Any]] = []
    geography_mapping_rows: list[dict[str, Any]] = []
    pincode_conflict_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []

    for category in ("biometric", "demographic", "enrolment"):
        res = clean_category(
            category=category,
            raw_cat_dir=raw_dir / category,
            processed_dir=processed_dir,
            quarantine_dir=quarantine_dir,
            state_aliases_path=state_aliases_path,
            district_aliases_path=district_aliases_path,
            chunk_size=chunk_size,
            extreme_threshold=extreme_threshold,
        )
        category_results[category] = res

        for fstat in res["file_duplicate_stats"]:
            duplicate_rows.append(
                {
                    "category": fstat.category,
                    "file_name": fstat.file_name,
                    "raw_rows": fstat.raw_rows,
                    "within_file_duplicates_removed": fstat.within_file_duplicates,
                    "cross_file_duplicates_removed": fstat.cross_file_duplicates,
                    "total_duplicates_removed": fstat.total_duplicates_removed,
                    "retained_after_dedup": fstat.retained_rows,
                    "post_standardization_key_collisions": "",
                }
            )
        duplicate_rows.append(
            {
                "category": category,
                "file_name": "__CATEGORY_TOTAL__",
                "raw_rows": res["original_rows"],
                "within_file_duplicates_removed": res["within_file_duplicates"],
                "cross_file_duplicates_removed": res["cross_file_duplicates"],
                "total_duplicates_removed": res["exact_duplicates_removed"],
                "retained_after_dedup": res["original_rows"] - res["exact_duplicates_removed"],
                "post_standardization_key_collisions": res["post_standardization_key_collisions"],
            }
        )

        for grow in res["geography_mapping_rows"]:
            geography_mapping_rows.append({"category": category, **grow})

        pincode_conflict_rows.extend(res["pincode_conflict_audit_rows"])

        for (q_reason, q_rule), q_cnt in sorted(res["quarantine_reason_counts"].items()):
            quarantine_rows.append(
                {
                    "category": category,
                    "quarantine_reason": q_reason,
                    "triggering_rule": q_rule,
                    "row_count": q_cnt,
                    "pct_of_category_raw": round((q_cnt / res["original_rows"]) * 100.0, 6)
                    if res["original_rows"] > 0
                    else 0.0,
                }
            )

    write_phase2_reports(
        output_dir=reports_dir,
        category_results=category_results,
        duplicate_rows=duplicate_rows,
        geography_mapping_rows=geography_mapping_rows,
        pincode_conflict_rows=pincode_conflict_rows,
        quarantine_rows=quarantine_rows,
    )
    return category_results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments with portable relative defaults."""
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Phase 2 Aadhaar Data Cleaning & Standardisation.")
    parser.add_argument("--raw-dir", type=Path, default=default_root / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=default_root / "data" / "processed")
    parser.add_argument("--reports-dir", type=Path, default=default_root / "reports")
    parser.add_argument("--geography-config-dir", type=Path, default=default_root / "configs" / "geography")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--extreme-threshold", type=int, default=DEFAULT_EXTREME_VALUE_THRESHOLD)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        results = run_cleaning_pipeline(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
            geography_config_dir=args.geography_config_dir,
            chunk_size=args.chunk_size,
            extreme_threshold=args.extreme_threshold,
        )
        for cat, res in results.items():
            LOGGER.info(
                "Summary [%s]: orig=%d, dups=%d, quar=%d, clean=%d",
                cat,
                res["original_rows"],
                res["exact_duplicates_removed"],
                res["quarantined_rows"],
                res["cleaned_rows"],
            )
        return 0
    except Exception as exc:
        LOGGER.exception("Phase 2 cleaning failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
