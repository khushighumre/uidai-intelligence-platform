"""Independent per-category aggregation from Phase 2 cleaned Parquet datasets."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LOGGER = logging.getLogger("uidai.phase3.aggregation")


@dataclass(frozen=True)
class CategorySpec:
    """Schema specification for one Aadhaar dataset category."""

    category: str
    short_name: str
    op_columns: tuple[str, ...]
    total_column: str


CATEGORY_SPECS: dict[str, CategorySpec] = {
    "biometric": CategorySpec(
        category="biometric",
        short_name="bio",
        op_columns=("bio_age_5_17", "bio_age_17_"),
        total_column="total_bio",
    ),
    "demographic": CategorySpec(
        category="demographic",
        short_name="demo",
        op_columns=("demo_age_5_17", "demo_age_17_"),
        total_column="total_demo",
    ),
    "enrolment": CategorySpec(
        category="enrolment",
        short_name="enroll",
        op_columns=("age_0_5", "age_5_17", "age_18_greater"),
        total_column="total_enroll",
    ),
}


@dataclass
class CategoryAggregationResult:
    """Outputs and source statistics for a single aggregated category."""

    category: str
    spec: CategorySpec
    source_rows: int
    source_sums: dict[str, int]
    collision_rows: int
    collision_groups: int
    pincode_daily: pd.DataFrame
    district_daily: pd.DataFrame
    state_daily: pd.DataFrame
    national_daily: pd.DataFrame
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    unique_dates: int
    unique_states: int
    unique_districts: int
    unique_pincodes: int


def aggregate_category(
    category: str,
    clean_parquet_path: Path,
    aggregated_dir: Path,
    chunk_size: int = 200_000,
) -> CategoryAggregationResult:
    """Aggregate one cleaned dataset independently at pincode, district, state, and national grains.

    Streams the Phase 2 Parquet in bounded batches so only partial aggregates reside in RAM.
    """
    if category not in CATEGORY_SPECS:
        raise ValueError(f"Unsupported category: {category}")
    if not clean_parquet_path.is_file():
        raise FileNotFoundError(f"Cleaned Parquet not found: {clean_parquet_path}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    spec = CATEGORY_SPECS[category]
    read_cols = ["date", "state", "district", "pincode", *spec.op_columns, "pincode_multi_state_flag"]

    source_rows = 0
    source_sums = {col: 0 for col in spec.op_columns}
    partial_pincode_frames: list[pd.DataFrame] = []

    LOGGER.info("Aggregating [%s] from %s (batch_size=%d)", category, clean_parquet_path.name, chunk_size)

    with clean_parquet_path.open("rb") as fh:
        pf = pq.ParquetFile(fh)
        for batch in pf.iter_batches(batch_size=chunk_size, columns=read_cols):
            pdf = batch.to_pandas()
            if pdf.empty:
                continue

            source_rows += len(pdf)
            for col in spec.op_columns:
                pdf[col] = pdf[col].astype(np.int64)
                source_sums[col] += int(pdf[col].sum())

            pdf["raw_record_count"] = np.int64(1)
            pdf["pincode_multi_state_flag"] = pdf["pincode_multi_state_flag"].astype(bool)

            agg_dict: dict[str, str] = {col: "sum" for col in spec.op_columns}
            agg_dict["raw_record_count"] = "sum"
            agg_dict["pincode_multi_state_flag"] = "max"

            grouped = (
                pdf.groupby(["date", "state", "district", "pincode"], sort=False, as_index=False)
                .agg(agg_dict)
            )
            partial_pincode_frames.append(grouped)

    if not partial_pincode_frames:
        raise ValueError(f"Cleaned dataset is empty: {clean_parquet_path}")

    combined_partial = pd.concat(partial_pincode_frames, ignore_index=True)
    del partial_pincode_frames

    final_agg_dict: dict[str, str] = {col: "sum" for col in spec.op_columns}
    final_agg_dict["raw_record_count"] = "sum"
    final_agg_dict["pincode_multi_state_flag"] = "max"

    pincode_daily = (
        combined_partial.groupby(["date", "state", "district", "pincode"], sort=True, as_index=False)
        .agg(final_agg_dict)
    )
    del combined_partial

    for col in spec.op_columns:
        pincode_daily[col] = pincode_daily[col].astype(np.int64)
    pincode_daily["raw_record_count"] = pincode_daily["raw_record_count"].astype(np.int64)
    pincode_daily["collision_count"] = (pincode_daily["raw_record_count"] - 1).astype(np.int64)
    pincode_daily["pincode_multi_state_flag"] = pincode_daily["pincode_multi_state_flag"].astype(bool)
    pincode_daily[spec.total_column] = pincode_daily[list(spec.op_columns)].sum(axis=1).astype(np.int64)

    source_sums[spec.total_column] = sum(source_sums[c] for c in spec.op_columns)
    collision_groups = int((pincode_daily["raw_record_count"] > 1).sum())
    collision_rows = int(pincode_daily["collision_count"].sum())

    # 2. Aggregate pincode_daily -> district_daily
    pincode_daily["_active_pin_flag"] = (pincode_daily[spec.total_column] > 0).astype(np.int64)
    pincode_daily["_multi_pin_flag"] = pincode_daily["pincode_multi_state_flag"].astype(np.int64)

    dist_agg: dict[str, tuple[str, str]] = {
        col: (col, "sum") for col in (*spec.op_columns, spec.total_column)
    }
    dist_agg[f"active_pincodes_{spec.short_name}"] = ("_active_pin_flag", "sum")
    dist_agg[f"observed_pincodes_{spec.short_name}"] = ("pincode", "nunique")
    dist_agg[f"pincode_multi_state_count_{spec.short_name}"] = ("_multi_pin_flag", "sum")
    dist_agg[f"raw_record_count_{spec.short_name}"] = ("raw_record_count", "sum")

    district_daily = (
        pincode_daily.groupby(["date", "state", "district"], sort=True, as_index=False)
        .agg(**dist_agg)
    )
    pincode_daily.drop(columns=["_active_pin_flag", "_multi_pin_flag"], inplace=True)

    # 3. Aggregate district_daily -> state_daily
    state_agg_cols = [*spec.op_columns, spec.total_column, f"raw_record_count_{spec.short_name}"]
    state_daily = (
        district_daily.groupby(["date", "state"], sort=True, as_index=False)[state_agg_cols]
        .sum()
    )
    state_daily[f"observed_districts_{spec.short_name}"] = (
        district_daily.groupby(["date", "state"], sort=True)["district"].nunique().to_numpy(dtype=np.int64)
    )

    # 4. Aggregate state_daily -> national_daily
    national_daily = (
        state_daily.groupby(["date"], sort=True, as_index=False)[state_agg_cols]
        .sum()
    )
    national_daily[f"observed_states_{spec.short_name}"] = (
        state_daily.groupby(["date"], sort=True)["state"].nunique().to_numpy(dtype=np.int64)
    )

    # Persist all 4 per-category aggregated Parquet files
    aggregated_dir.mkdir(parents=True, exist_ok=True)
    pincode_daily.to_parquet(aggregated_dir / f"{category}_pincode_daily.parquet", index=False, compression="snappy")
    district_daily.to_parquet(aggregated_dir / f"{category}_district_daily.parquet", index=False, compression="snappy")
    state_daily.to_parquet(aggregated_dir / f"{category}_state_daily.parquet", index=False, compression="snappy")
    national_daily.to_parquet(aggregated_dir / f"{category}_national_daily.parquet", index=False, compression="snappy")

    LOGGER.info(
        "Aggregated [%s]: source_rows=%d -> pincode_daily=%d, district_daily=%d, state_daily=%d, national_daily=%d",
        category,
        source_rows,
        len(pincode_daily),
        len(district_daily),
        len(state_daily),
        len(national_daily),
    )

    return CategoryAggregationResult(
        category=category,
        spec=spec,
        source_rows=source_rows,
        source_sums=source_sums,
        collision_rows=collision_rows,
        collision_groups=collision_groups,
        pincode_daily=pincode_daily,
        district_daily=district_daily,
        state_daily=state_daily,
        national_daily=national_daily,
        date_min=pd.Timestamp(pincode_daily["date"].min()),
        date_max=pd.Timestamp(pincode_daily["date"].max()),
        unique_dates=int(pincode_daily["date"].nunique()),
        unique_states=int(pincode_daily["state"].nunique()),
        unique_districts=int(district_daily[["state", "district"]].drop_duplicates().shape[0]),
        unique_pincodes=int(pincode_daily["pincode"].nunique()),
    )
