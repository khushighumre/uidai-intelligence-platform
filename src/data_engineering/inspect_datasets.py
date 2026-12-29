"""Phase 1 Dataset Discovery, Schema Verification, and Data Quality Inspection.

This module inspects raw Aadhaar operational CSV datasets (biometric,
demographic, and enrolment) in memory-efficient chunks without modifying or
transforming the raw files. It generates:
  - reports/phase1_dataset_inventory.csv
  - reports/phase1_schema_summary.json
  - reports/phase1_validation_report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("uidai.phase1.inspect")

EXPECTED_CATEGORIES: tuple[str, ...] = ("biometric", "demographic", "enrolment")

EXPECTED_COLUMNS_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    "biometric": ("date", "state", "district", "pincode", "bio_age_5_17", "bio_age_17_"),
    "demographic": ("date", "state", "district", "pincode", "demo_age_5_17", "demo_age_17_"),
    "enrolment": ("date", "state", "district", "pincode", "age_0_5", "age_5_17", "age_18_greater"),
}

PREVIOUS_AUDIT_BENCHMARK: dict[str, Any] = {
    "expected_total_files": 12,
    "expected_total_rows_approx": 4_940_000,
    "notes": "Previous technical audit reported 12 CSV files and approximately 4.94 million rows.",
}

NA_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "null", "none", "nan", "nil"})

DATE_PATTERN_SPECS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("DD-MM-YYYY", re.compile(r"^\d{2}-\d{2}-\d{4}$"), "%d-%m-%Y"),
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{2}-\d{2}$"), "%Y-%m-%d"),
    ("DD/MM/YYYY", re.compile(r"^\d{2}/\d{2}/\d{4}$"), "%d/%m/%Y"),
    ("YYYY/MM/DD", re.compile(r"^\d{4}/\d{2}/\d{2}$"), "%Y/%m/%d"),
    ("D-M-YYYY", re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$"), "%d-%m-%Y"),
    ("D/M/YYYY", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"), "%d/%m/%Y"),
)

# Canonical Indian states and UTs (36 entities) for suspicious-name comparison only.
KNOWN_STANDARD_STATES: frozenset[str] = frozenset(
    {
        "andaman and nicobar islands",
        "andhra pradesh",
        "arunachal pradesh",
        "assam",
        "bihar",
        "chandigarh",
        "chhattisgarh",
        "dadra and nagar haveli and daman and diu",
        "delhi",
        "goa",
        "gujarat",
        "haryana",
        "himachal pradesh",
        "jammu and kashmir",
        "jharkhand",
        "karnataka",
        "kerala",
        "ladakh",
        "lakshadweep",
        "madhya pradesh",
        "maharashtra",
        "manipur",
        "meghalaya",
        "mizoram",
        "nagaland",
        "odisha",
        "puducherry",
        "punjab",
        "rajasthan",
        "sikkim",
        "tamil nadu",
        "telangana",
        "tripura",
        "uttar pradesh",
        "uttarakhand",
        "west bengal",
    }
)


def natural_sort_key(text: str) -> list[Any]:
    """Return a sort key that orders embedded integers numerically."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def compute_sha256(file_path: Path, buffer_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(buffer_size):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_geo_label(value: str) -> str:
    """Normalize a geographic label solely for variant-grouping inspection."""
    collapsed = re.sub(r"\s+", " ", value.strip().lower())
    collapsed = collapsed.replace("&", " and ")
    collapsed = re.sub(r"\s+", " ", collapsed).strip()
    return collapsed


def is_missing_series(series: pd.Series) -> pd.Series:
    """Return boolean mask of missing values (empty/whitespace or NA tokens)."""
    stripped = series.astype(str).str.strip()
    return stripped.str.lower().isin(NA_TOKENS)


def _hash_dataframe_rows(df: pd.DataFrame) -> list[int]:
    """Compute 128-bit composite row hashes without modifying row order."""
    if df.empty:
        return []
    h1 = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)
    # Reverse columns and salt first column name to make second hash independent.
    rev = df.iloc[:, ::-1].copy()
    rev.columns = [f"s_{i}" for i in range(rev.shape[1])]
    h2 = pd.util.hash_pandas_object(rev, index=False).to_numpy(dtype=np.uint64)
    return [(int(a) << 64) | int(b) for a, b in zip(h1.tolist(), h2.tolist())]


@dataclass
class DiscoveredFile:
    """Metadata for a discovered raw CSV file."""

    category: str
    file_name: str
    path: Path
    relative_path: str
    file_size_bytes: int
    sha256: str
    source_path: str | None = None
    source_size_match: bool | None = None
    source_hash_match: bool | None = None


@dataclass
class NumericStatsAccumulator:
    """Streaming accumulator for numeric column inspection."""

    non_missing_count: int = 0
    valid_numeric_count: int = 0
    non_numeric_count: int = 0
    fractional_count: int = 0
    negative_count: int = 0
    zero_count: int = 0
    min_value: float | None = None
    max_value: float | None = None
    total_sum: float = 0.0
    sample_non_numeric: list[str] = field(default_factory=list)
    sample_negative: list[str] = field(default_factory=list)
    extreme_high_count: int = 0  # Values >= 10,000 as suspicious spike indicator
    sample_extreme_high: list[float] = field(default_factory=list)

    def update(self, raw_non_missing: pd.Series) -> None:
        if raw_non_missing.empty:
            return
        stripped = raw_non_missing.str.strip()
        self.non_missing_count += int(len(stripped))

        numeric = pd.to_numeric(stripped, errors="coerce")
        invalid_mask = numeric.isna()
        if invalid_mask.any():
            self.non_numeric_count += int(invalid_mask.sum())
            if len(self.sample_non_numeric) < 10:
                needed = 10 - len(self.sample_non_numeric)
                self.sample_non_numeric.extend(stripped[invalid_mask].unique()[:needed].tolist())

        valid = numeric.dropna()
        if valid.empty:
            return

        self.valid_numeric_count += int(len(valid))
        arr = valid.to_numpy(dtype=np.float64)
        finite_mask = np.isfinite(arr)
        arr = arr[finite_mask]
        if arr.size == 0:
            return

        col_min = float(np.min(arr))
        col_max = float(np.max(arr))
        self.min_value = col_min if self.min_value is None else min(self.min_value, col_min)
        self.max_value = col_max if self.max_value is None else max(self.max_value, col_max)
        self.total_sum += float(np.sum(arr))

        neg_mask = arr < 0
        if np.any(neg_mask):
            self.negative_count += int(np.sum(neg_mask))
            if len(self.sample_negative) < 10:
                needed = 10 - len(self.sample_negative)
                self.sample_negative.extend([str(x) for x in arr[neg_mask][:needed]])

        self.zero_count += int(np.sum(arr == 0))
        frac_mask = np.mod(arr, 1.0) != 0.0
        if np.any(frac_mask):
            self.fractional_count += int(np.sum(frac_mask))

        extreme_mask = arr >= 10_000
        if np.any(extreme_mask):
            self.extreme_high_count += int(np.sum(extreme_mask))
            if len(self.sample_extreme_high) < 10:
                needed = 10 - len(self.sample_extreme_high)
                self.sample_extreme_high.extend([float(x) for x in arr[extreme_mask][:needed]])

    def inferred_type(self) -> str:
        if self.non_missing_count == 0:
            return "empty"
        if self.non_numeric_count > 0:
            return "mixed_string_numeric" if self.valid_numeric_count > 0 else "string"
        if self.fractional_count > 0:
            return "float64"
        return "int64"

    def to_dict(self) -> dict[str, Any]:
        mean_val = (
            round(self.total_sum / self.valid_numeric_count, 4)
            if self.valid_numeric_count > 0
            else None
        )
        return {
            "non_missing_count": self.non_missing_count,
            "valid_numeric_count": self.valid_numeric_count,
            "non_numeric_count": self.non_numeric_count,
            "fractional_count": self.fractional_count,
            "negative_count": self.negative_count,
            "zero_count": self.zero_count,
            "min": _clean_number(self.min_value),
            "max": _clean_number(self.max_value),
            "sum": _clean_number(self.total_sum) if self.valid_numeric_count > 0 else None,
            "mean": mean_val,
            "extreme_high_count_ge_10000": self.extreme_high_count,
            "sample_non_numeric": self.sample_non_numeric,
            "sample_negative": self.sample_negative,
            "sample_extreme_high": self.sample_extreme_high,
        }


def _clean_number(value: float | None) -> int | float | None:
    if value is None:
        return None
    if float(value).is_integer():
        return int(value)
    return round(float(value), 6)


def discover_datasets(
    raw_dir: Path,
    source_dir: Path | None = None,
    categories: tuple[str, ...] = EXPECTED_CATEGORIES,
) -> tuple[dict[str, list[DiscoveredFile]], dict[str, Any]]:
    """Discover CSV files under raw_dir grouped by expected category."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")

    discovered: dict[str, list[DiscoveredFile]] = {cat: [] for cat in categories}
    unexpected_dirs: list[str] = []
    root_csvs: list[str] = []

    for child in sorted(raw_dir.iterdir(), key=lambda p: p.name.lower()):
        if child.is_file() and child.suffix.lower() == ".csv":
            root_csvs.append(child.name)
        elif child.is_dir() and child.name not in categories:
            unexpected_dirs.append(child.name)

    source_lookup: dict[str, Path] = {}
    if source_dir is not None and source_dir.exists():
        for src_csv in source_dir.rglob("*.csv"):
            source_lookup[src_csv.name] = src_csv

    for category in categories:
        cat_dir = raw_dir / category
        if not cat_dir.exists() or not cat_dir.is_dir():
            LOGGER.warning("Expected category directory missing: %s", cat_dir)
            continue

        csv_files = sorted(
            [p for p in cat_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"],
            key=lambda p: natural_sort_key(p.name),
        )
        for csv_path in csv_files:
            size_bytes = csv_path.stat().st_size
            sha256 = compute_sha256(csv_path)
            rel_path = csv_path.relative_to(raw_dir).as_posix()

            src_path_str: str | None = None
            src_size_match: bool | None = None
            src_hash_match: bool | None = None
            if csv_path.name in source_lookup:
                src_file = source_lookup[csv_path.name]
                try:
                    src_path_str = src_file.relative_to(source_dir.parent).as_posix() if source_dir else str(src_file)
                except ValueError:
                    src_path_str = str(src_file)
                src_size_match = src_file.stat().st_size == size_bytes
                src_hash_match = compute_sha256(src_file) == sha256

            discovered[category].append(
                DiscoveredFile(
                    category=category,
                    file_name=csv_path.name,
                    path=csv_path,
                    relative_path=rel_path,
                    file_size_bytes=size_bytes,
                    sha256=sha256,
                    source_path=src_path_str,
                    source_size_match=src_size_match,
                    source_hash_match=src_hash_match,
                )
            )

    meta = {
        "missing_category_dirs": [c for c in categories if not (raw_dir / c).is_dir()],
        "empty_category_dirs": [c for c in categories if (raw_dir / c).is_dir() and not discovered[c]],
        "unexpected_subdirectories": unexpected_dirs,
        "root_level_csvs": root_csvs,
    }
    return discovered, meta


def _inspect_date_series(
    raw_non_missing: pd.Series,
    format_counts: Counter[str],
    sample_invalid: list[str],
    sample_out_of_range: list[str],
) -> tuple[pd.Timestamp | None, pd.Timestamp | None, int, int, pd.Series]:
    """Parse dates strictly by detected pattern and return stats + ISO strings."""
    stripped = raw_non_missing.str.strip()
    parsed = pd.Series(pd.NaT, index=stripped.index, dtype="datetime64[ns]")
    unmatched_mask = pd.Series(True, index=stripped.index)

    for fmt_name, regex, strptime_fmt in DATE_PATTERN_SPECS:
        match_mask = unmatched_mask & stripped.str.match(regex, na=False)
        if match_mask.any():
            format_counts[fmt_name] += int(match_mask.sum())
            parsed_subset = pd.to_datetime(
                stripped[match_mask], format=strptime_fmt, errors="coerce"
            )
            parsed.loc[match_mask] = parsed_subset
            unmatched_mask &= ~match_mask

    if unmatched_mask.any():
        format_counts["other_unmatched"] += int(unmatched_mask.sum())

    invalid_mask = parsed.isna()
    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0 and len(sample_invalid) < 15:
        needed = 15 - len(sample_invalid)
        sample_invalid.extend(stripped[invalid_mask].unique()[:needed].tolist())

    valid_dates = parsed.dropna()
    out_of_range_count = 0
    date_min: pd.Timestamp | None = None
    date_max: pd.Timestamp | None = None

    if not valid_dates.empty:
        date_min = valid_dates.min()
        date_max = valid_dates.max()
        # Aadhaar launched in 2009; API records after today+1 are future/suspicious
        min_plausible = pd.Timestamp("2009-01-01")
        max_plausible = pd.Timestamp(datetime.now(timezone.utc).date() + timedelta(days=1))
        oor_mask = (valid_dates < min_plausible) | (valid_dates > max_plausible)
        if oor_mask.any():
            out_of_range_count = int(oor_mask.sum())
            if len(sample_out_of_range) < 15:
                needed = 15 - len(sample_out_of_range)
                sample_out_of_range.extend(
                    valid_dates[oor_mask].dt.strftime("%Y-%m-%d").unique()[:needed].tolist()
                )

    iso_dates = parsed.dt.strftime("%Y-%m-%d").fillna("INVALID_DATE")
    return date_min, date_max, invalid_count, out_of_range_count, iso_dates


def inspect_single_file(
    file_meta: DiscoveredFile,
    chunk_size: int = 100_000,
    category_seen_exact_hashes: set[int] | None = None,
    category_seen_key_hashes: set[int] | None = None,
    category_geo_state_map: dict[str, set[str]] | None = None,
    category_geo_district_map: dict[str, set[str]] | None = None,
    category_district_state_map: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Inspect one CSV file in chunks and update category-level accumulators."""
    LOGGER.info("Inspecting [%s] %s (%d bytes)", file_meta.category, file_meta.file_name, file_meta.file_size_bytes)

    # Probe header and pandas default chunk dtypes on first chunk only
    try:
        header_df = pd.read_csv(file_meta.path, nrows=0)
    except Exception as exc:
        raise RuntimeError(f"Failed to read CSV header for {file_meta.path}: {exc}") from exc

    columns = header_df.columns.tolist()
    stripped_columns = [c.strip() for c in columns]

    # Sample up to 50,000 rows using pandas default inference to detect type surprises
    sample_inferred_df = pd.read_csv(file_meta.path, nrows=50_000, low_memory=False)
    pandas_chunk_dtypes = {col: str(dtype) for col, dtype in sample_inferred_df.dtypes.items()}

    row_count = 0
    missing_by_col: Counter[str] = Counter()
    numeric_acc: dict[str, NumericStatsAccumulator] = {}

    date_col = "date" if "date" in columns else None
    state_col = "state" if "state" in columns else None
    district_col = "district" if "district" in columns else None
    pincode_col = "pincode" if "pincode" in columns else None

    non_numeric_known_cols = {c for c in (date_col, state_col, district_col, pincode_col) if c is not None}
    operational_cols = [c for c in columns if c not in non_numeric_known_cols]
    for col in operational_cols:
        numeric_acc[col] = NumericStatsAccumulator()

    date_format_counts: Counter[str] = Counter()
    sample_invalid_dates: list[str] = []
    sample_oor_dates: list[str] = []
    invalid_date_count = 0
    out_of_range_date_count = 0
    file_date_min: pd.Timestamp | None = None
    file_date_max: pd.Timestamp | None = None

    unique_states_raw: set[str] = set()
    unique_districts_raw: set[str] = set()
    unique_pincodes_raw: set[str] = set()

    whitespace_states: set[str] = set()
    whitespace_districts: set[str] = set()
    numeric_state_values: Counter[str] = Counter()
    numeric_district_values: Counter[str] = Counter()
    non_alpha_district_values: Counter[str] = Counter()

    pincode_non_numeric_count = 0
    pincode_float_suffix_count = 0
    pincode_invalid_length_count = 0
    pincode_invalid_prefix_count = 0
    pincode_sample_invalid: list[str] = []
    pincode_min: int | None = None
    pincode_max: int | None = None

    file_seen_exact_hashes: set[int] = set()
    file_exact_duplicates = 0
    cross_file_exact_duplicates = 0

    file_seen_key_hashes: set[int] = set()
    file_key_duplicates = 0
    cross_file_key_duplicates = 0

    negative_row_count = 0

    reader = pd.read_csv(
        file_meta.path,
        dtype=str,
        keep_default_na=False,
        chunksize=chunk_size,
    )

    for chunk in reader:
        if chunk.empty:
            continue
        chunk_rows = len(chunk)
        row_count += chunk_rows

        # Missing value counts per column
        missing_masks: dict[str, pd.Series] = {}
        for col in columns:
            m_mask = is_missing_series(chunk[col])
            missing_masks[col] = m_mask
            m_count = int(m_mask.sum())
            if m_count > 0:
                missing_by_col[col] += m_count

        # Exact row duplicates (within-file & cross-file)
        row_hashes = _hash_dataframe_rows(chunk)
        for rh in row_hashes:
            if rh in file_seen_exact_hashes:
                file_exact_duplicates += 1
            else:
                file_seen_exact_hashes.add(rh)

            if category_seen_exact_hashes is not None:
                if rh in category_seen_exact_hashes:
                    cross_file_exact_duplicates += 1
                else:
                    category_seen_exact_hashes.add(rh)

        # Potential key-level duplicates on (date, state, district, pincode)
        key_cols = [c for c in (date_col, state_col, district_col, pincode_col) if c is not None]
        if key_cols:
            key_df = chunk[key_cols].apply(lambda s: s.str.strip())
            key_hashes = _hash_dataframe_rows(key_df)
            for kh in key_hashes:
                if kh in file_seen_key_hashes:
                    file_key_duplicates += 1
                else:
                    file_seen_key_hashes.add(kh)
                if category_seen_key_hashes is not None:
                    if kh in category_seen_key_hashes:
                        cross_file_key_duplicates += 1
                    else:
                        category_seen_key_hashes.add(kh)

        # Date inspection
        if date_col is not None:
            non_missing_dates = chunk.loc[~missing_masks[date_col], date_col]
            if not non_missing_dates.empty:
                c_min, c_max, inv_cnt, oor_cnt, _ = _inspect_date_series(
                    non_missing_dates,
                    date_format_counts,
                    sample_invalid_dates,
                    sample_oor_dates,
                )
                invalid_date_count += inv_cnt
                out_of_range_date_count += oor_cnt
                if c_min is not None:
                    file_date_min = c_min if file_date_min is None else min(file_date_min, c_min)
                if c_max is not None:
                    file_date_max = c_max if file_date_max is None else max(file_date_max, c_max)

        # Geographic inspection
        if state_col is not None:
            s_non_missing = chunk.loc[~missing_masks[state_col], state_col]
            for val in s_non_missing.unique():
                if val != val.strip():
                    whitespace_states.add(val)
                s_strip = val.strip()
                unique_states_raw.add(s_strip)
            # Count occurrences of numeric-only or digit-containing state labels
            s_stripped_series = s_non_missing.str.strip()
            digit_state_mask = s_stripped_series.str.contains(r"\d", regex=True, na=False)
            if digit_state_mask.any():
                for k, v in s_stripped_series[digit_state_mask].value_counts().items():
                    numeric_state_values[str(k)] += int(v)

        if district_col is not None:
            d_non_missing = chunk.loc[~missing_masks[district_col], district_col]
            for val in d_non_missing.unique():
                if val != val.strip():
                    whitespace_districts.add(val)
                unique_districts_raw.add(val.strip())
            d_stripped = d_non_missing.str.strip()
            digit_dist_mask = d_stripped.str.fullmatch(r"\d+", na=False)
            if digit_dist_mask.any():
                for k, v in d_stripped[digit_dist_mask].value_counts().items():
                    numeric_district_values[str(k)] += int(v)
            punct_dist_mask = d_stripped.str.fullmatch(r"[^A-Za-z0-9]+", na=False)
            if punct_dist_mask.any():
                for k, v in d_stripped[punct_dist_mask].value_counts().items():
                    non_alpha_district_values[str(k)] += int(v)

        if pincode_col is not None:
            p_non_missing = chunk.loc[~missing_masks[pincode_col], pincode_col].str.strip()
            unique_pincodes_raw.update(p_non_missing.unique().tolist())

            float_like_mask = p_non_missing.str.match(r"^\d+\.0+$", na=False)
            if float_like_mask.any():
                pincode_float_suffix_count += int(float_like_mask.sum())

            digits_only_mask = p_non_missing.str.fullmatch(r"\d+", na=False)
            non_numeric_mask = ~digits_only_mask
            if non_numeric_mask.any():
                pincode_non_numeric_count += int(non_numeric_mask.sum())
                if len(pincode_sample_invalid) < 15:
                    needed = 15 - len(pincode_sample_invalid)
                    pincode_sample_invalid.extend(p_non_missing[non_numeric_mask].unique()[:needed].tolist())

            digits_series = p_non_missing[digits_only_mask]
            if not digits_series.empty:
                len_bad_mask = digits_series.str.len() != 6
                if len_bad_mask.any():
                    pincode_invalid_length_count += int(len_bad_mask.sum())
                    if len(pincode_sample_invalid) < 15:
                        needed = 15 - len(pincode_sample_invalid)
                        pincode_sample_invalid.extend(digits_series[len_bad_mask].unique()[:needed].tolist())

                six_digit = digits_series[~len_bad_mask]
                if not six_digit.empty:
                    bad_prefix_mask = six_digit.str[0].isin(["0", "9"]) | (six_digit == "100000")
                    if bad_prefix_mask.any():
                        pincode_invalid_prefix_count += int(bad_prefix_mask.sum())
                        if len(pincode_sample_invalid) < 15:
                            needed = 15 - len(pincode_sample_invalid)
                            pincode_sample_invalid.extend(six_digit[bad_prefix_mask].unique()[:needed].tolist())

                pin_ints = digits_series.astype(np.int64)
                p_min = int(pin_ints.min())
                p_max = int(pin_ints.max())
                pincode_min = p_min if pincode_min is None else min(pincode_min, p_min)
                pincode_max = p_max if pincode_max is None else max(pincode_max, p_max)

        # Cross-column geo mapping accumulation at category level
        if (
            pincode_col is not None
            and state_col is not None
            and district_col is not None
            and category_geo_state_map is not None
            and category_geo_district_map is not None
            and category_district_state_map is not None
        ):
            valid_geo = (
                ~missing_masks[pincode_col] & ~missing_masks[state_col] & ~missing_masks[district_col]
            )
            if valid_geo.any():
                geo_pairs = chunk.loc[valid_geo, [pincode_col, state_col, district_col]].drop_duplicates()
                for pin_v, st_v, dist_v in geo_pairs.itertuples(index=False, name=None):
                    pin_s = pin_v.strip()
                    st_s = st_v.strip()
                    dist_s = dist_v.strip()
                    category_geo_state_map[pin_s].add(st_s)
                    category_geo_district_map[pin_s].add(dist_s)
                    category_district_state_map[normalize_geo_label(dist_s)].add(normalize_geo_label(st_s))

        # Operational numeric columns
        chunk_neg_mask = pd.Series(False, index=chunk.index)
        for col in operational_cols:
            non_missing_vals = chunk.loc[~missing_masks[col], col]
            numeric_acc[col].update(non_missing_vals)
            if not non_missing_vals.empty:
                parsed_num = pd.to_numeric(non_missing_vals.str.strip(), errors="coerce")
                neg_idx = parsed_num[parsed_num < 0].index
                if len(neg_idx) > 0:
                    chunk_neg_mask.loc[neg_idx] = True
        if chunk_neg_mask.any():
            negative_row_count += int(chunk_neg_mask.sum())

    total_cells = row_count * len(columns)
    total_missing = sum(missing_by_col.values())
    missing_pct = round((total_missing / total_cells) * 100.0, 6) if total_cells > 0 else 0.0

    # Infer per-column semantic types
    inferred_dtypes: dict[str, str] = {}
    for col in columns:
        if col == date_col:
            inferred_dtypes[col] = "date_string"
        elif col in (state_col, district_col):
            inferred_dtypes[col] = "string"
        elif col == pincode_col:
            if pincode_non_numeric_count == 0 and missing_by_col.get(col, 0) == 0:
                inferred_dtypes[col] = "int64_identifier"
            elif pincode_non_numeric_count == 0:
                inferred_dtypes[col] = "nullable_int_identifier"
            else:
                inferred_dtypes[col] = "mixed_string_identifier"
        else:
            inferred_dtypes[col] = numeric_acc[col].inferred_type()

    # Cross-file exact duplicates = total category collisions minus within-file duplicates
    # Wait: cross_file_exact_duplicates counted BOTH within-file and prior-file hits!
    # So duplicates attributable strictly to earlier files in the same category:
    # Let's compute exact cross-file overlap cleanly by checking:
    # file_seen_exact_hashes overlap with category happens on first occurrence in THIS file!
    # Actually, above we incremented cross_file_exact_duplicates on EVERY row already in category_seen_exact_hashes.
    # Let's keep `category_total_duplicates_seen_in_this_file` = cross_file_exact_duplicates,
    # and we'll report within_file_exact_duplicates clearly!
    # Better yet: within_file duplicates are already counted in `file_exact_duplicates`;
    # rows in this file that also appeared in PREVIOUS files = `cross_file_exact_duplicates - file_exact_duplicates`?
    # Careful: if a row appears twice in file B and once in file A, in file B both occurrences hit category_seen_exact_hashes!
    # The first occurrence in file B is a cross-file duplicate; the second is a within-file duplicate (and also matches file A).
    # We'll expose both `exact_duplicate_rows_within_file` and `cumulative_category_duplicate_rows_at_file`!

    numeric_summary = {col: acc.to_dict() for col, acc in numeric_acc.items()}
    if pincode_col is not None:
        numeric_summary[pincode_col] = {
            "non_missing_count": row_count - missing_by_col.get(pincode_col, 0),
            "non_numeric_count": pincode_non_numeric_count,
            "float_suffix_count": pincode_float_suffix_count,
            "invalid_length_count": pincode_invalid_length_count,
            "invalid_prefix_or_100000_count": pincode_invalid_prefix_count,
            "min": pincode_min,
            "max": pincode_max,
            "negative_count": 0,
            "sample_invalid": pincode_sample_invalid,
        }

    return {
        "category": file_meta.category,
        "file_name": file_meta.file_name,
        "relative_path": file_meta.relative_path,
        "source_path": file_meta.source_path,
        "source_size_match": file_meta.source_size_match,
        "source_hash_match": file_meta.source_hash_match,
        "file_size_bytes": file_meta.file_size_bytes,
        "file_size_mb": round(file_meta.file_size_bytes / (1024 * 1024), 4),
        "sha256": file_meta.sha256,
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "has_column_whitespace": columns != stripped_columns,
        "inferred_dtypes": inferred_dtypes,
        "pandas_chunk_dtypes": pandas_chunk_dtypes,
        "date_min": file_date_min.strftime("%Y-%m-%d") if file_date_min is not None else None,
        "date_max": file_date_max.strftime("%Y-%m-%d") if file_date_max is not None else None,
        "invalid_date_count": invalid_date_count,
        "out_of_range_date_count": out_of_range_date_count,
        "sample_invalid_dates": sample_invalid_dates,
        "sample_out_of_range_dates": sample_oor_dates,
        "date_format_counts": dict(date_format_counts),
        "total_missing_cells": total_missing,
        "missing_pct": missing_pct,
        "missing_by_column": {col: int(missing_by_col.get(col, 0)) for col in columns},
        "exact_duplicate_rows_within_file": file_exact_duplicates,
        "cumulative_category_exact_duplicate_rows": cross_file_exact_duplicates,
        "potential_key_duplicates_within_file": file_key_duplicates,
        "cumulative_category_key_duplicates": cross_file_key_duplicates,
        "unique_states_count": len(unique_states_raw),
        "unique_districts_count": len(unique_districts_raw),
        "unique_pincodes_count": len(unique_pincodes_raw),
        "_unique_states_set": unique_states_raw,
        "_unique_districts_set": unique_districts_raw,
        "_unique_pincodes_set": unique_pincodes_raw,
        "whitespace_states": sorted(whitespace_states),
        "whitespace_districts": sorted(whitespace_districts),
        "numeric_state_values": dict(numeric_state_values),
        "numeric_district_values": dict(numeric_district_values),
        "non_alpha_district_values": dict(non_alpha_district_values),
        "pincode_issues": {
            "non_numeric_count": pincode_non_numeric_count,
            "float_suffix_count": pincode_float_suffix_count,
            "invalid_length_count": pincode_invalid_length_count,
            "invalid_prefix_or_100000_count": pincode_invalid_prefix_count,
            "total_invalid_count": pincode_non_numeric_count + pincode_invalid_length_count + pincode_invalid_prefix_count,
            "sample_invalid": pincode_sample_invalid,
        },
        "negative_count_rows": negative_row_count,
        "numeric_summary": numeric_summary,
    }


def _group_geo_variants(raw_labels: set[str]) -> dict[str, list[str]]:
    """Group raw geographic names that collapse to the same normalized key."""
    groups: dict[str, list[str]] = defaultdict(list)
    for label in sorted(raw_labels):
        groups[normalize_geo_label(label)].append(label)
    return {k: sorted(v) for k, v in groups.items() if len(v) > 1}


def inspect_all_datasets(
    raw_dir: Path,
    output_dir: Path,
    source_dir: Path | None = None,
    chunk_size: int = 100_000,
) -> dict[str, Any]:
    """Run full Phase 1 discovery, schema verification, and data-quality audit."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    discovered, discovery_meta = discover_datasets(raw_dir=raw_dir, source_dir=source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    category_summaries: dict[str, Any] = {}
    all_file_reports: list[dict[str, Any]] = []

    overall_states_raw: set[str] = set()
    overall_districts_raw: set[str] = set()
    overall_pincodes: set[str] = set()

    for category in EXPECTED_CATEGORIES:
        cat_files = discovered.get(category, [])
        cat_seen_exact_hashes: set[int] = set()
        cat_seen_key_hashes: set[int] = set()
        cat_pin_state_map: dict[str, set[str]] = defaultdict(set)
        cat_pin_district_map: dict[str, set[str]] = defaultdict(set)
        cat_dist_state_map: dict[str, set[str]] = defaultdict(set)

        cat_file_reports: list[dict[str, Any]] = []
        cat_states_raw: set[str] = set()
        cat_districts_raw: set[str] = set()
        cat_pincodes: set[str] = set()

        for file_meta in cat_files:
            report = inspect_single_file(
                file_meta=file_meta,
                chunk_size=chunk_size,
                category_seen_exact_hashes=cat_seen_exact_hashes,
                category_seen_key_hashes=cat_seen_key_hashes,
                category_geo_state_map=cat_pin_state_map,
                category_geo_district_map=cat_pin_district_map,
                category_district_state_map=cat_dist_state_map,
            )
            cat_states_raw.update(report.pop("_unique_states_set"))
            cat_districts_raw.update(report.pop("_unique_districts_set"))
            cat_pincodes.update(report.pop("_unique_pincodes_set"))
            cat_file_reports.append(report)

        overall_states_raw.update(cat_states_raw)
        overall_districts_raw.update(cat_districts_raw)
        overall_pincodes.update(cat_pincodes)

        # Schema verification across files in this category
        expected_cols = list(EXPECTED_COLUMNS_BY_CATEGORY.get(category, ()))
        baseline_cols = cat_file_reports[0]["columns"] if cat_file_reports else expected_cols
        schema_discrepancies: list[dict[str, Any]] = []
        for f_rep in cat_file_reports:
            f_cols = f_rep["columns"]
            f_matches_baseline = f_cols == baseline_cols
            f_matches_expected = f_cols == expected_cols if expected_cols else True
            f_rep["schema_matches_category_baseline"] = f_matches_baseline
            f_rep["schema_matches_expected"] = f_matches_expected
            if not f_matches_baseline or not f_matches_expected:
                schema_discrepancies.append(
                    {
                        "file_name": f_rep["file_name"],
                        "columns": f_cols,
                        "missing_vs_expected": [c for c in expected_cols if c not in f_cols],
                        "extra_vs_expected": [c for c in f_cols if c not in expected_cols],
                        "order_differs_vs_baseline": (set(f_cols) == set(baseline_cols)) and (f_cols != baseline_cols),
                    }
                )

            # Also check pandas chunk dtype discrepancies across files in category
            all_file_reports.append(f_rep)

        dtype_discrepancies: dict[str, set[str]] = defaultdict(set)
        for f_rep in cat_file_reports:
            for col, dt in f_rep["inferred_dtypes"].items():
                dtype_discrepancies[col].add(dt)
        mixed_dtype_cols = {col: sorted(dts) for col, dts in dtype_discrepancies.items() if len(dts) > 1}

        # Category totals & aggregations
        total_cat_rows = sum(r["row_count"] for r in cat_file_reports)
        total_cat_bytes = sum(r["file_size_bytes"] for r in cat_file_reports)
        total_cat_exact_dups = total_cat_rows - len(cat_seen_exact_hashes)
        sum_within_file_dups = sum(r["exact_duplicate_rows_within_file"] for r in cat_file_reports)
        cross_file_only_exact_dups = total_cat_exact_dups - sum_within_file_dups

        total_cat_key_dups = total_cat_rows - len(cat_seen_key_hashes)
        sum_within_file_key_dups = sum(r["potential_key_duplicates_within_file"] for r in cat_file_reports)

        cat_date_formats: Counter[str] = Counter()
        cat_missing_by_col: Counter[str] = Counter()
        cat_numeric_state_vals: Counter[str] = Counter()
        cat_numeric_district_vals: Counter[str] = Counter()
        cat_non_alpha_district_vals: Counter[str] = Counter()
        cat_dates_min: list[str] = []
        cat_dates_max: list[str] = []

        for r in cat_file_reports:
            cat_date_formats.update(r["date_format_counts"])
            cat_missing_by_col.update(r["missing_by_column"])
            cat_numeric_state_vals.update(r["numeric_state_values"])
            cat_numeric_district_vals.update(r["numeric_district_values"])
            cat_non_alpha_district_vals.update(r["non_alpha_district_values"])
            if r["date_min"]:
                cat_dates_min.append(r["date_min"])
            if r["date_max"]:
                cat_dates_max.append(r["date_max"])

        # Category-level numeric min/max/negatives
        cat_numeric_summary: dict[str, Any] = {}
        for col in expected_cols:
            if col in ("date", "state", "district"):
                continue
            mins = [r["numeric_summary"][col]["min"] for r in cat_file_reports if col in r["numeric_summary"] and r["numeric_summary"][col]["min"] is not None]
            maxs = [r["numeric_summary"][col]["max"] for r in cat_file_reports if col in r["numeric_summary"] and r["numeric_summary"][col]["max"] is not None]
            negs = sum(r["numeric_summary"][col]["negative_count"] for r in cat_file_reports if col in r["numeric_summary"])
            non_nums = sum(r["numeric_summary"][col]["non_numeric_count"] for r in cat_file_reports if col in r["numeric_summary"])
            if col == "pincode":
                cat_numeric_summary[col] = {
                    "min": min(mins) if mins else None,
                    "max": max(maxs) if maxs else None,
                    "invalid_total_count": sum(r["pincode_issues"]["total_invalid_count"] for r in cat_file_reports),
                    "non_numeric_count": sum(r["pincode_issues"]["non_numeric_count"] for r in cat_file_reports),
                    "invalid_length_count": sum(r["pincode_issues"]["invalid_length_count"] for r in cat_file_reports),
                    "invalid_prefix_or_100000_count": sum(r["pincode_issues"]["invalid_prefix_or_100000_count"] for r in cat_file_reports),
                }
            else:
                total_sum = sum(
                    r["numeric_summary"][col]["sum"]
                    for r in cat_file_reports
                    if col in r["numeric_summary"] and r["numeric_summary"][col]["sum"] is not None
                )
                extreme_cnt = sum(
                    r["numeric_summary"][col]["extreme_high_count_ge_10000"]
                    for r in cat_file_reports
                    if col in r["numeric_summary"]
                )
                cat_numeric_summary[col] = {
                    "min": min(mins) if mins else None,
                    "max": max(maxs) if maxs else None,
                    "sum": total_sum,
                    "negative_count": negs,
                    "non_numeric_count": non_nums,
                    "extreme_high_count_ge_10000": extreme_cnt,
                }

        # State variants and non-standard state names
        state_variants = _group_geo_variants(cat_states_raw)
        district_variants = _group_geo_variants(cat_districts_raw)
        non_standard_states = sorted(
            [s for s in cat_states_raw if normalize_geo_label(s) not in KNOWN_STANDARD_STATES]
        )

        # Geo cross-consistency conflicts
        pins_multi_state = {p: sorted(st) for p, st in cat_pin_state_map.items() if len(st) > 1}
        pins_multi_state_norm = {
            p: sorted({normalize_geo_label(s) for s in st})
            for p, st in cat_pin_state_map.items()
            if len({normalize_geo_label(s) for s in st}) > 1
        }
        pins_multi_district = {p: sorted(dt) for p, dt in cat_pin_district_map.items() if len(dt) > 1}
        pins_multi_district_norm = {
            p: sorted({normalize_geo_label(d) for d in dt})
            for p, dt in cat_pin_district_map.items()
            if len({normalize_geo_label(d) for d in dt}) > 1
        }
        dists_multi_state_norm = {
            d: sorted(st) for d, st in cat_dist_state_map.items() if len(st) > 1
        }

        category_summaries[category] = {
            "file_count": len(cat_file_reports),
            "files": [r["file_name"] for r in cat_file_reports],
            "total_size_bytes": total_cat_bytes,
            "total_size_mb": round(total_cat_bytes / (1024 * 1024), 4),
            "total_rows": total_cat_rows,
            "expected_columns": expected_cols,
            "schema_consistent_across_files": len(schema_discrepancies) == 0,
            "schema_discrepancies": schema_discrepancies,
            "inferred_dtype_discrepancies_across_files": mixed_dtype_cols,
            "date_coverage": {
                "min": min(cat_dates_min) if cat_dates_min else None,
                "max": max(cat_dates_max) if cat_dates_max else None,
                "format_counts": dict(cat_date_formats),
                "invalid_date_count": sum(r["invalid_date_count"] for r in cat_file_reports),
                "out_of_range_date_count": sum(r["out_of_range_date_count"] for r in cat_file_reports),
            },
            "missing_by_column": dict(cat_missing_by_col),
            "total_missing_cells": sum(cat_missing_by_col.values()),
            "duplicates": {
                "exact_duplicate_rows_total_in_category": total_cat_exact_dups,
                "exact_duplicate_rows_within_files": sum_within_file_dups,
                "exact_duplicate_rows_cross_file_only": cross_file_only_exact_dups,
                "exact_duplicate_pct_of_rows": round((total_cat_exact_dups / total_cat_rows) * 100, 4)
                if total_cat_rows > 0
                else 0.0,
                "potential_key_duplicates_total_in_category": total_cat_key_dups,
                "potential_key_duplicates_within_files": sum_within_file_key_dups,
                "potential_key_duplicates_cross_file_only": total_cat_key_dups - sum_within_file_key_dups,
                "non_exact_key_collisions": total_cat_key_dups - total_cat_exact_dups,
            },
            "geography": {
                "unique_states_raw_count": len(cat_states_raw),
                "unique_states_normalized_count": len({normalize_geo_label(s) for s in cat_states_raw}),
                "unique_states_raw": sorted(cat_states_raw),
                "non_standard_state_labels": non_standard_states,
                "state_case_whitespace_variants": state_variants,
                "numeric_state_value_counts": dict(cat_numeric_state_vals),
                "unique_districts_raw_count": len(cat_districts_raw),
                "unique_districts_normalized_count": len({normalize_geo_label(d) for d in cat_districts_raw}),
                "district_case_whitespace_variants_count": len(district_variants),
                "district_case_whitespace_variants_sample": dict(list(district_variants.items())[:25]),
                "numeric_district_value_counts": dict(cat_numeric_district_vals),
                "non_alpha_district_value_counts": dict(cat_non_alpha_district_vals),
                "unique_pincodes_count": len(cat_pincodes),
                "pincodes_mapped_to_multiple_raw_states_count": len(pins_multi_state),
                "pincodes_mapped_to_multiple_norm_states_count": len(pins_multi_state_norm),
                "pincodes_mapped_to_multiple_norm_states_sample": dict(list(pins_multi_state_norm.items())[:15]),
                "pincodes_mapped_to_multiple_raw_districts_count": len(pins_multi_district),
                "pincodes_mapped_to_multiple_norm_districts_count": len(pins_multi_district_norm),
                "pincodes_mapped_to_multiple_norm_districts_sample": dict(list(pins_multi_district_norm.items())[:15]),
                "norm_districts_mapped_to_multiple_norm_states_count": len(dists_multi_state_norm),
                "norm_districts_mapped_to_multiple_norm_states_sample": dict(list(dists_multi_state_norm.items())[:15]),
            },
            "numeric_summary": cat_numeric_summary,
            "negative_operational_row_count": sum(r["negative_count_rows"] for r in cat_file_reports),
        }

    total_files = len(all_file_reports)
    total_rows = sum(r["row_count"] for r in all_file_reports)
    total_bytes = sum(r["file_size_bytes"] for r in all_file_reports)
    all_mins = [c["date_coverage"]["min"] for c in category_summaries.values() if c["date_coverage"]["min"]]
    all_maxs = [c["date_coverage"]["max"] for c in category_summaries.values() if c["date_coverage"]["max"]]

    overall_summary = {
        "total_files": total_files,
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 4),
        "total_rows": total_rows,
        "total_exact_duplicates_within_categories": sum(
            c["duplicates"]["exact_duplicate_rows_total_in_category"] for c in category_summaries.values()
        ),
        "total_potential_key_duplicates_within_categories": sum(
            c["duplicates"]["potential_key_duplicates_total_in_category"] for c in category_summaries.values()
        ),
        "date_coverage_overall": {
            "min": min(all_mins) if all_mins else None,
            "max": max(all_maxs) if all_maxs else None,
        },
        "unique_states_raw_overall": len(overall_states_raw),
        "unique_states_normalized_overall": len({normalize_geo_label(s) for s in overall_states_raw}),
        "unique_districts_raw_overall": len(overall_districts_raw),
        "unique_districts_normalized_overall": len({normalize_geo_label(d) for d in overall_districts_raw}),
        "unique_pincodes_overall": len(overall_pincodes),
        "previous_audit_reconciliation": {
            "reported_file_count": PREVIOUS_AUDIT_BENCHMARK["expected_total_files"],
            "observed_file_count": total_files,
            "file_count_match": total_files == PREVIOUS_AUDIT_BENCHMARK["expected_total_files"],
            "reported_rows_approx": PREVIOUS_AUDIT_BENCHMARK["expected_total_rows_approx"],
            "observed_rows_exact": total_rows,
            "row_difference_vs_4_94M": total_rows - PREVIOUS_AUDIT_BENCHMARK["expected_total_rows_approx"],
        },
    }

    summary_payload = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "raw_dir": raw_dir.name,
            "chunk_size": chunk_size,
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "discovery_notes": discovery_meta,
        },
        "overall_summary": overall_summary,
        "categories": category_summaries,
        "files": all_file_reports,
    }

    _write_inventory_csv(all_file_reports, output_dir / "phase1_dataset_inventory.csv")
    _write_schema_json(summary_payload, output_dir / "phase1_schema_summary.json")
    _write_validation_report_md(summary_payload, output_dir / "phase1_validation_report.md")

    return summary_payload


def _write_inventory_csv(file_reports: list[dict[str, Any]], output_path: Path) -> None:
    """Write flat per-file inventory CSV."""
    rows: list[dict[str, Any]] = []
    for r in file_reports:
        op_mins = {
            col: vals.get("min")
            for col, vals in r["numeric_summary"].items()
            if col != "pincode"
        }
        op_maxs = {
            col: vals.get("max")
            for col, vals in r["numeric_summary"].items()
            if col != "pincode"
        }
        op_negs = {
            col: vals.get("negative_count", 0)
            for col, vals in r["numeric_summary"].items()
            if col != "pincode"
        }
        rows.append(
            {
                "category": r["category"],
                "file_name": r["file_name"],
                "relative_path": r["relative_path"],
                "source_path": r["source_path"] or "",
                "source_size_match": r["source_size_match"],
                "source_hash_match": r["source_hash_match"],
                "file_size_bytes": r["file_size_bytes"],
                "file_size_mb": r["file_size_mb"],
                "sha256": r["sha256"],
                "row_count": r["row_count"],
                "column_count": r["column_count"],
                "columns": "|".join(r["columns"]),
                "inferred_dtypes": json.dumps(r["inferred_dtypes"], sort_keys=True),
                "pandas_chunk_dtypes": json.dumps(r["pandas_chunk_dtypes"], sort_keys=True),
                "date_min": r["date_min"] or "",
                "date_max": r["date_max"] or "",
                "invalid_date_count": r["invalid_date_count"],
                "out_of_range_date_count": r["out_of_range_date_count"],
                "date_formats": json.dumps(r["date_format_counts"], sort_keys=True),
                "total_missing_cells": r["total_missing_cells"],
                "missing_pct": r["missing_pct"],
                "missing_by_column": json.dumps(r["missing_by_column"], sort_keys=True),
                "exact_duplicate_rows_within_file": r["exact_duplicate_rows_within_file"],
                "potential_key_duplicates_within_file": r["potential_key_duplicates_within_file"],
                "unique_states_count": r["unique_states_count"],
                "unique_districts_count": r["unique_districts_count"],
                "unique_pincodes_count": r["unique_pincodes_count"],
                "invalid_pincode_count": r["pincode_issues"]["total_invalid_count"],
                "numeric_min": json.dumps(op_mins, sort_keys=True),
                "numeric_max": json.dumps(op_maxs, sort_keys=True),
                "negative_count_rows": r["negative_count_rows"],
                "negative_counts_by_column": json.dumps(op_negs, sort_keys=True),
                "schema_matches_category_baseline": r["schema_matches_category_baseline"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    LOGGER.info("Wrote dataset inventory CSV: %s", output_path)


def _write_schema_json(payload: dict[str, Any], output_path: Path) -> None:
    """Write structured JSON schema and data-quality summary."""
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    LOGGER.info("Wrote schema summary JSON: %s", output_path)


def _write_validation_report_md(payload: dict[str, Any], output_path: Path) -> None:
    """Generate human-readable Markdown validation report from inspection stats."""
    overall = payload["overall_summary"]
    categories = payload["categories"]
    files = payload["files"]
    recon = overall["previous_audit_reconciliation"]

    lines: list[str] = [
        "# Phase 1 Validation Report — UIDAI Intelligence Platform",
        "",
        f"- **Generated (UTC):** `{payload['metadata']['generated_at_utc']}`",
        f"- **Inspection Chunk Size:** `{payload['metadata']['chunk_size']:,}` rows",
        f"- **Environment:** Python `{payload['metadata']['python_version']}`, "
        f"Pandas `{payload['metadata']['pandas_version']}`, NumPy `{payload['metadata']['numpy_version']}`",
        "",
        "## 1. Executive Summary & Audit Reconciliation",
        "",
        f"- **Discovered CSV Files:** `{overall['total_files']}` "
        f"({overall['total_size_mb']:.2f} MB / {overall['total_size_bytes']:,} bytes)",
        f"- **Total Verified Rows:** `{overall['total_rows']:,}`",
        f"- **Overall Date Coverage:** `{overall['date_coverage_overall']['min']}` to "
        f"`{overall['date_coverage_overall']['max']}`",
        f"- **Overall Unique Geographic Labels (Raw / Normalized):** "
        f"`{overall['unique_states_raw_overall']}` / `{overall['unique_states_normalized_overall']}` states, "
        f"`{overall['unique_districts_raw_overall']}` / `{overall['unique_districts_normalized_overall']}` districts, "
        f"`{overall['unique_pincodes_overall']:,}` pincodes",
        "",
        "### Comparison with Prior Audit Figures",
        "",
        "| Metric | Previously Reported | Observed (Verified) | Status / Discrepancy |",
        "|---|---:|---:|---|",
        f"| CSV file count | {recon['reported_file_count']} | {recon['observed_file_count']} | "
        f"{'Exact match' if recon['file_count_match'] else 'Discrepancy'} |",
        f"| Total rows | ~{recon['reported_rows_approx']:,} (approx.) | {recon['observed_rows_exact']:,} | "
        f"{recon['row_difference_vs_4_94M']:+,} rows vs 4.94M rounded figure |",
        "",
        "> **Note on Original Repo Documentation Discrepancy:** While the `UIDAI/Dataset/` directory "
        "contains these exact 12 raw API CSV files, `UIDAI/README.md` and `UIDAI/analysis/codes/config.py` "
        "reference higher/derived counts (e.g., 6.11M augmented records and `corrected_dataset/` / `cleaned/` "
        "directories) that are not present in `UIDAI/Dataset/`. Only the 12 original raw CSV files exist in `UIDAI/Dataset/`.",
        "",
        "## 2. Category Summary & Cross-File Reconciliation",
        "",
        "| Category | Files | Total Rows | Size (MB) | Date Range | Exact Dups (Category) | Key Dups (Category) | Raw States / Districts / Pincodes |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]

    for cat in EXPECTED_CATEGORIES:
        c = categories[cat]
        dups = c["duplicates"]
        geo = c["geography"]
        lines.append(
            f"| {cat} | {c['file_count']} | {c['total_rows']:,} | {c['total_size_mb']:.2f} | "
            f"{c['date_coverage']['min']} to {c['date_coverage']['max']} | "
            f"{dups['exact_duplicate_rows_total_in_category']:,} ({dups['exact_duplicate_pct_of_rows']:.2f}%) | "
            f"{dups['potential_key_duplicates_total_in_category']:,} | "
            f"{geo['unique_states_raw_count']} / {geo['unique_districts_raw_count']} / {geo['unique_pincodes_count']:,} |"
        )

    lines.extend([
        "",
        "## 3. File-Level Inventory",
        "",
        "| Category | Filename | Rows | Cols | Size (MB) | Date Range | Missing Cells | Within-File Exact Dups | Negative Rows | Source Verified |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ])
    for f in files:
        verified = (
            "Match (bytes+SHA256)"
            if f["source_size_match"] and f["source_hash_match"]
            else ("Not checked" if f["source_path"] is None else "MISMATCH")
        )
        lines.append(
            f"| {f['category']} | `{f['file_name']}` | {f['row_count']:,} | {f['column_count']} | "
            f"{f['file_size_mb']:.2f} | {f['date_min']} to {f['date_max']} | "
            f"{f['total_missing_cells']:,} ({f['missing_pct']:.4f}%) | "
            f"{f['exact_duplicate_rows_within_file']:,} | {f['negative_count_rows']:,} | {verified} |"
        )

    lines.extend(["", "## 4. Schema Verification by Category", ""])
    for cat in EXPECTED_CATEGORIES:
        c = categories[cat]
        lines.append(f"### `{cat}`")
        lines.append(f"- **Expected Columns:** `{c['expected_columns']}`")
        lines.append(f"- **Schema Consistent Across Files:** `{c['schema_consistent_across_files']}`")
        if c["schema_discrepancies"]:
            lines.append(f"- **Schema Discrepancies:** `{json.dumps(c['schema_discrepancies'])}`")
        if c["inferred_dtype_discrepancies_across_files"]:
            lines.append(
                f"- **Inferred Dtype Variations Across Files:** `{json.dumps(c['inferred_dtype_discrepancies_across_files'])}`"
            )
        lines.append(f"- **Observed Date Formats:** `{json.dumps(c['date_coverage']['format_counts'])}`")
        lines.append("")

    lines.extend(["## 5. Data Quality Investigation (Confirmed Errors vs. Potential Anomalies)", ""])
    for cat in EXPECTED_CATEGORIES:
        c = categories[cat]
        geo = c["geography"]
        dups = c["duplicates"]
        dcov = c["date_coverage"]
        cat_files = [f for f in files if f["category"] == cat]
        total_invalid_pins = sum(f["pincode_issues"]["total_invalid_count"] for f in cat_files)
        pin_samples = []
        for f in cat_files:
            for s in f["pincode_issues"]["sample_invalid"]:
                if s not in pin_samples:
                    pin_samples.append(s)

        lines.extend([
            f"### `{cat}`",
            "#### Confirmed Errors",
            f"- **Exact duplicate rows:** `{dups['exact_duplicate_rows_total_in_category']:,}` total in category "
            f"(`{dups['exact_duplicate_rows_within_files']:,}` within-file + "
            f"`{dups['exact_duplicate_rows_cross_file_only']:,}` cross-file).",
            f"- **Missing cells:** `{c['total_missing_cells']:,}` (`{json.dumps(c['missing_by_column'])}`).",
            f"- **Invalid / unparseable dates:** `{dcov['invalid_date_count']:,}` "
            f"(out-of-range dates: `{dcov['out_of_range_date_count']:,}`).",
            f"- **Negative operational counts:** `{c['negative_operational_row_count']:,}` rows.",
            f"- **Invalid pincodes (non-numeric, non-6-digit, starting with 0/9, or `100000`):** "
            f"`{total_invalid_pins:,}` (samples: `{pin_samples[:10]}`).",
            f"- **Numeric/non-alphabetic garbage in state or district:** "
            f"states=`{geo['numeric_state_value_counts']}`, "
            f"numeric districts=`{geo['numeric_district_value_counts']}`, "
            f"non-alpha districts=`{geo['non_alpha_district_value_counts']}`.",
            "",
            "#### Potential Anomalies & Suspicious Observations",
            f"- **Key-level duplicate records `(date, state, district, pincode)`:** "
            f"`{dups['potential_key_duplicates_total_in_category']:,}` total key collisions, of which "
            f"`{dups['non_exact_key_collisions']:,}` share the same key with differing operational counts "
            "(could represent multiple reporting batches or unmerged split records).",
            f"- **State naming variations / non-standard labels:** "
            f"`{geo['unique_states_raw_count']}` raw states collapse to `{geo['unique_states_normalized_count']}` "
            f"normalized labels; case/whitespace variants={len(geo['state_case_whitespace_variants'])}, "
            f"non-standard labels (`{len(geo['non_standard_state_labels'])}`): `{geo['non_standard_state_labels']}`.",
            f"- **District naming variations:** `{geo['unique_districts_raw_count']}` raw districts collapse to "
            f"`{geo['unique_districts_normalized_count']}` normalized labels "
            f"(`{geo['district_case_whitespace_variants_count']}` case/whitespace/ampersand variant groups).",
            f"- **Cross-column geographic collisions (normalized):** "
            f"`{geo['pincodes_mapped_to_multiple_norm_states_count']}` pincodes map to >1 state; "
            f"`{geo['pincodes_mapped_to_multiple_norm_districts_count']}` pincodes map to >1 district; "
            f"`{geo['norm_districts_mapped_to_multiple_norm_states_count']}` districts map to >1 state.",
            f"- **Numeric column ranges & extreme counts (>=10,000):** `{json.dumps(c['numeric_summary'])}`",
            "",
        ])

    lines.extend([
        "## 6. Limitations",
        "",
        "- **No silent cleaning performed:** Counts above reflect raw strings (with whitespace trimmed for set comparisons where noted) prior to canonical state/district alias mapping.",
        "- **Geographic reference boundary:** State standard check compares against the 36 official Indian States and Union Territories; district/pincode validity against an external India Post directory is deferred to Phase 2.",
        "- **Key-level collisions:** Records sharing `(date, state, district, pincode)` with different counts require domain confirmation before deciding between summation vs. deduplication.",
        "",
        "## 7. Recommendations for Phase 2",
        "",
        "1. **Exact Duplicate Removal:** Deduplicate exact identical rows across all files within each category, logging exact counts removed per category.",
        "2. **Geographic Canonicalization:** Build an explicit, versioned state and district alias mapping table (handling legacy names such as `Orissa`, `Uttaranchal`, `Pondicherry`, merged UTs, spelling variants like `West Bangal` / `Chhatisgarh`, and case/whitespace inconsistencies) and quarantine invalid numeric labels (e.g., `100000`).",
        "3. **Pincode & Date Validation Rules:** Parse dates explicitly using `%d-%m-%Y`, enforce 6-digit Indian pincode rules (rejecting/quarantining `100000` and invalid prefixes), and resolve multi-state/multi-district pincodes.",
        "4. **Key-Collision Aggregation Policy:** Inspect non-exact `(date, state, district, pincode)` collisions to determine whether operational counts should be summed per key after deduplicating exact rows.",
        "5. **Immutable Raw Storage:** Keep `data/raw/` strictly read-only and write cleaned Phase 2 datasets to `data/processed/` or `data/cleaned/`.",
        "",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Wrote validation report Markdown: %s", output_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Phase 1 dataset discovery, schema verification, and data-quality inspection."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=default_root / "data" / "raw",
        help="Path to raw datasets directory containing biometric/, demographic/, enrolment/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_root / "reports",
        help="Directory where Phase 1 reports will be written.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional read-only path to original dataset directory for copy verification.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Number of rows per chunk when streaming CSV files.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        summary = inspect_all_datasets(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            source_dir=args.source_dir,
            chunk_size=args.chunk_size,
        )
        overall = summary["overall_summary"]
        LOGGER.info(
            "Inspection complete: %d files, %d total rows, date coverage %s to %s",
            overall["total_files"],
            overall["total_rows"],
            overall["date_coverage_overall"]["min"],
            overall["date_coverage_overall"]["max"],
        )
        return 0
    except Exception as exc:
        LOGGER.exception("Phase 1 dataset inspection failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
