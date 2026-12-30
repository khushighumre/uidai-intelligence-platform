"""Memory-efficient, leakage-safe data preparation for Phase 6.2 anomaly feature engineering.

Selectively projects only needed columns from `district_daily_features.parquet` and
`state_daily_features.parquet` using PyArrow predicate pushdown restricted to the
pre-December dense reporting window (`2025-09-01` .. `2025-11-30`), preserves `NaN` vs
observed `0.0`, isolates districts from states, and rejects full-period summary columns.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

APPROVED_DEV_START_DATE = "2025-09-01"
APPROVED_DEV_END_DATE = "2025-11-30"
HELD_OUT_DECEMBER_START = "2025-12-01"

DEFAULT_DISTRICT_PARQUET = Path("data/processed/feature_store/district_daily_features.parquet")
DEFAULT_STATE_PARQUET = Path("data/processed/feature_store/state_daily_features.parquet")
DEFAULT_ELIGIBILITY_CSV = Path("data/processed/forecasting/forecast_eligibility_summary.csv")

DISTRICT_SELECT_COLUMNS: tuple[str, ...] = (
    "date",
    "state",
    "district",
    "total_bio",
    "total_demo",
    "total_enroll",
    "biometric_observed",
    "demographic_observed",
    "enrolment_observed",
    "observed_source_count",
    "all_sources_observed",
    "active_pincodes",
    "active_pincodes_bio",
    "active_pincodes_demo",
    "active_pincodes_enroll",
    "pincode_multi_state_count",
    "bio_per_active_pincode",
    "demo_per_active_pincode",
    "enroll_per_active_pincode",
    "day_of_week",
    "is_weekend",
)

STATE_SELECT_COLUMNS: tuple[str, ...] = (
    "date",
    "state",
    "total_bio",
    "total_demo",
    "total_enroll",
    "biometric_observed",
    "demographic_observed",
    "enrolment_observed",
    "observed_source_count",
    "all_sources_observed",
    "observed_districts",
    "active_pincodes",
    "pincode_multi_state_count",
    "bio_per_active_pincode",
    "demo_per_active_pincode",
    "enroll_per_active_pincode",
    "day_of_week",
    "is_weekend",
)

# Full-period Mar-Dec summary & coverage-confounded fields prohibited in causal anomaly features
FORBIDDEN_FULL_PERIOD_COLUMNS: frozenset[str] = frozenset(
    {
        "first_observed_date",
        "last_observed_date",
        "active_reporting_days",
        "district_reporting_days",
        "district_active_days",
        "biometric_observed_days",
        "demographic_observed_days",
        "enrolment_observed_days",
        "all_sources_observed_days",
        "total_enroll_sum",
        "total_bio_sum",
        "total_demo_sum",
        "total_operations_sum",
        "total_operations",
        "total_operations_all_sources",
        "enroll_daily_mean",
        "enroll_daily_median",
        "enroll_daily_std",
        "bio_daily_mean",
        "bio_daily_median",
        "bio_daily_std",
        "demo_daily_mean",
        "demo_daily_median",
        "demo_daily_std",
        "reporting_coverage_pct",
        "total_calendar_days",
        "missing_calendar_days",
    }
)

_SOURCE_PAIRS: tuple[tuple[str, str], ...] = (
    ("biometric_observed", "total_bio"),
    ("demographic_observed", "total_demo"),
    ("enrolment_observed", "total_enroll"),
)


class DataPreparationError(ValueError):
    """Raised on schema, leakage-window, missingness-integrity, or cohort contract violations."""


@dataclass(frozen=True)
class PreparedAnomalyData:
    """Isolated district & state pre-December development inputs plus governance & memory metrics."""

    district_df: pd.DataFrame
    state_df: pd.DataFrame
    cohort_summary: Mapping[str, Any]
    metadata: Mapping[str, Any]


def _detect_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(project_root: Path, rel_or_abs: Path | str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (project_root / p).resolve()


def _validate_dev_window(start_date: str | pd.Timestamp, end_date: str | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if pd.isna(start_ts) or pd.isna(end_ts) or start_ts > end_ts:
        raise DataPreparationError(f"Invalid date window: start={start_date!r}, end={end_date!r}.")
    if start_ts < pd.Timestamp(APPROVED_DEV_START_DATE):
        raise DataPreparationError(
            f"Start date {start_ts.strftime('%Y-%m-%d')} crosses the July-to-September reporting regime boundary; "
            f"Phase 6.2 prohibits pre-{APPROVED_DEV_START_DATE} sparse snapshots."
        )
    if end_ts >= pd.Timestamp(HELD_OUT_DECEMBER_START):
        raise DataPreparationError(
            f"End date {end_ts.strftime('%Y-%m-%d')} touches held-out December 2025 test window; "
            f"Phase 6.2 restricts development reads to <= {APPROVED_DEV_END_DATE}."
        )
    return start_ts, end_ts


def load_cohort_eligibility_table(eligibility_csv: Path | str = DEFAULT_ELIGIBILITY_CSV, *, project_root: Path | None = None) -> pd.DataFrame:
    """Load Phase 5.1 governance cohort table cleanly without modifying protected artifacts."""
    root = project_root.resolve() if project_root is not None else _detect_project_root()
    path = _resolve_path(root, eligibility_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Cohort eligibility CSV missing at {path}")
    cols = ["geography_level", "geography_id", "cohort_eligible", "cohort_tier", "cohort_exclusion_reason"]
    df = pd.read_csv(path, usecols=cols)
    df["cohort_eligible"] = df["cohort_eligible"].astype(bool)
    df["cohort_tier"] = df["cohort_tier"].astype(str)
    return df


def _validate_and_normalize_prepared_frame(
    df: pd.DataFrame,
    *,
    geography_level: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame:
    forbidden_hit = sorted(set(df.columns).intersection(FORBIDDEN_FULL_PERIOD_COLUMNS))
    if forbidden_hit:
        raise DataPreparationError(
            f"Leaky full-period or coverage-confounded columns prohibited in Phase 6.2: {forbidden_hit}"
        )

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.normalize()

    # Enforce strict regime and December boundary isolation even on in-memory test inputs
    bad_low = out["date"] < start_ts
    bad_dec = out["date"] >= pd.Timestamp(HELD_OUT_DECEMBER_START)
    bad_high = out["date"] > end_ts
    if bad_dec.any():
        raise DataPreparationError("December 2025 rows detected; held-out December data must remain untouched in Phase 6.2.")
    if bad_low.any() or bad_high.any():
        raise DataPreparationError(
            f"Rows outside approved window [{start_ts.strftime('%Y-%m-%d')}, {end_ts.strftime('%Y-%m-%d')}] detected."
        )

    id_cols = ["date", "state", "district"] if geography_level == "district" else ["date", "state"]
    if out.duplicated(subset=id_cols).any():
        raise DataPreparationError(f"Duplicate composite keys found on {id_cols} in {geography_level} frame.")

    out["geography_level"] = geography_level
    if geography_level == "district":
        out["geography_id"] = out["state"].astype(str) + " | " + out["district"].astype(str)
        out["parent_state"] = out["state"].astype(str)
    else:
        out["geography_id"] = out["state"].astype(str)
        out["parent_state"] = out["state"].astype(str)

    # Preserve unobserved NaNs vs genuine 0.0 and cast numeric payloads cleanly to float32
    for obs_col, val_col in _SOURCE_PAIRS:
        if obs_col not in out.columns or val_col not in out.columns:
            raise DataPreparationError(f"Missing required source/value pair ({obs_col!r}, {val_col!r}).")
        obs_mask = out[obs_col].astype(bool)
        vals = pd.to_numeric(out[val_col], errors="coerce").to_numpy(dtype=np.float64)

        unobs_non_na = (~obs_mask.to_numpy()) & (~np.isnan(vals))
        if unobs_non_na.any():
            raise DataPreparationError(
                f"Missingness integrity violated in {val_col!r}: unobserved rows ({obs_col}==False) contain non-NaN values."
            )
        obs_invalid = obs_mask.to_numpy() & (np.isnan(vals) | np.isinf(vals) | (vals < 0.0))
        if obs_invalid.any():
            raise DataPreparationError(
                f"Observed rows ({obs_col}==True) in {val_col!r} contain NaN, Inf, or negative values."
            )
        out[obs_col] = obs_mask
        out[val_col] = vals.astype(np.float32)

    computed_cnt = (
        out["biometric_observed"].astype(np.int8)
        + out["demographic_observed"].astype(np.int8)
        + out["enrolment_observed"].astype(np.int8)
    ).astype(np.int8)
    computed_all = (computed_cnt == 3).astype(bool)
    out["observed_source_count"] = (
        out["observed_source_count"].astype(np.int8) if "observed_source_count" in out.columns else computed_cnt
    )
    out["all_sources_observed"] = (
        out["all_sources_observed"].astype(bool) if "all_sources_observed" in out.columns else computed_all
    )
    if "is_weekend" in out.columns:
        out["is_weekend"] = out["is_weekend"].astype(bool)
    if "day_of_week" in out.columns:
        out["day_of_week"] = out["day_of_week"].astype(np.int8)
    if "pincode_multi_state_count" in out.columns:
        out["pincode_multi_state_count"] = pd.to_numeric(out["pincode_multi_state_count"], errors="coerce").fillna(0).astype(np.int32)

    for opt_float_col in (
        "active_pincodes",
        "active_pincodes_bio",
        "active_pincodes_demo",
        "active_pincodes_enroll",
        "observed_districts",
        "bio_per_active_pincode",
        "demo_per_active_pincode",
        "enroll_per_active_pincode",
    ):
        if opt_float_col in out.columns:
            out[opt_float_col] = pd.to_numeric(out[opt_float_col], errors="coerce").astype(np.float32)

    sort_cols = ["geography_id", "date"]
    return out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def prepare_district_anomaly_frame(
    raw_district_df: pd.DataFrame | None = None,
    *,
    parquet_path: Path | str = DEFAULT_DISTRICT_PARQUET,
    eligibility_df: pd.DataFrame | None = None,
    eligibility_csv: Path | str = DEFAULT_ELIGIBILITY_CSV,
    project_root: Path | None = None,
    start_date: str = APPROVED_DEV_START_DATE,
    end_date: str = APPROVED_DEV_END_DATE,
    tier1_only: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load/validate district panel with PyArrow selective projection and Tier-1 cohort governance."""
    root = project_root.resolve() if project_root is not None else _detect_project_root()
    start_ts, end_ts = _validate_dev_window(start_date, end_date)

    if raw_district_df is None:
        pq_path = _resolve_path(root, parquet_path)
        if not pq_path.is_file():
            raise FileNotFoundError(f"District feature store missing at {pq_path}")
        table = pq.read_table(
            pq_path,
            columns=list(DISTRICT_SELECT_COLUMNS),
            filters=[("date", ">=", start_ts), ("date", "<=", end_ts)],
        )
        df = table.to_pandas()
    else:
        df = raw_district_df.copy()

    norm_df = _validate_and_normalize_prepared_frame(
        df,
        geography_level="district",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    if eligibility_df is None:
        elig_tbl = load_cohort_eligibility_table(eligibility_csv, project_root=root)
    else:
        elig_tbl = eligibility_df.copy()

    dist_elig = elig_tbl.loc[elig_tbl["geography_level"] == "district", ["geography_id", "cohort_eligible", "cohort_tier", "cohort_exclusion_reason"]].copy()
    merged = norm_df.merge(dist_elig, on="geography_id", how="left", validate="many_to_one")
    merged["cohort_eligible"] = merged["cohort_eligible"].fillna(False).astype(bool)
    merged["cohort_tier"] = merged["cohort_tier"].fillna("unregistered").astype(str)

    all_units = int(merged["geography_id"].nunique())
    elig_units = int(merged.loc[merged["cohort_eligible"], "geography_id"].nunique())
    excl_units = all_units - elig_units
    rows_before = int(len(merged))

    if tier1_only:
        merged = merged.loc[merged["cohort_eligible"]].sort_values(["geography_id", "date"], kind="mergesort").reset_index(drop=True)

    summary = {
        "rows_all_districts_dev": rows_before,
        "rows_returned": int(len(merged)),
        "unique_districts_dev": all_units,
        "eligible_tier1_districts_present": elig_units,
        "excluded_districts_present": excl_units,
        "tier1_only_filter_applied": bool(tier1_only),
    }
    return merged, summary


def prepare_state_anomaly_frame(
    raw_state_df: pd.DataFrame | None = None,
    *,
    parquet_path: Path | str = DEFAULT_STATE_PARQUET,
    eligibility_df: pd.DataFrame | None = None,
    eligibility_csv: Path | str = DEFAULT_ELIGIBILITY_CSV,
    project_root: Path | None = None,
    start_date: str = APPROVED_DEV_START_DATE,
    end_date: str = APPROVED_DEV_END_DATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load/validate state daily panel strictly inside the pre-December development regime."""
    root = project_root.resolve() if project_root is not None else _detect_project_root()
    start_ts, end_ts = _validate_dev_window(start_date, end_date)

    if raw_state_df is None:
        pq_path = _resolve_path(root, parquet_path)
        if not pq_path.is_file():
            raise FileNotFoundError(f"State feature store missing at {pq_path}")
        table = pq.read_table(
            pq_path,
            columns=list(STATE_SELECT_COLUMNS),
            filters=[("date", ">=", start_ts), ("date", "<=", end_ts)],
        )
        df = table.to_pandas()
    else:
        df = raw_state_df.copy()

    norm_df = _validate_and_normalize_prepared_frame(
        df,
        geography_level="state",
        start_ts=start_ts,
        end_ts=end_ts,
    )

    if eligibility_df is None:
        elig_tbl = load_cohort_eligibility_table(eligibility_csv, project_root=root)
    else:
        elig_tbl = eligibility_df.copy()

    state_elig = elig_tbl.loc[elig_tbl["geography_level"] == "state", ["geography_id", "cohort_eligible", "cohort_tier", "cohort_exclusion_reason"]].copy()
    merged = norm_df.merge(state_elig, on="geography_id", how="left", validate="many_to_one")
    merged["cohort_eligible"] = merged["cohort_eligible"].fillna(False).astype(bool)
    merged["cohort_tier"] = merged["cohort_tier"].fillna("unregistered").astype(str)

    summary = {
        "rows_returned": int(len(merged)),
        "unique_states_present": int(merged["geography_id"].nunique()),
        "eligible_states_present": int(merged.loc[merged["cohort_eligible"], "geography_id"].nunique()),
    }
    return merged, summary


def prepare_anomaly_datasets(
    *,
    project_root: Path | None = None,
    start_date: str = APPROVED_DEV_START_DATE,
    end_date: str = APPROVED_DEV_END_DATE,
    tier1_only: bool = True,
) -> PreparedAnomalyData:
    """Selectively prepare district and state pre-December data with memory and timing telemetry."""
    root = project_root.resolve() if project_root is not None else _detect_project_root()
    t0 = time.perf_counter()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    try:
        elig_tbl = load_cohort_eligibility_table(project_root=root)
        dist_df, dist_sum = prepare_district_anomaly_frame(
            eligibility_df=elig_tbl,
            project_root=root,
            start_date=start_date,
            end_date=end_date,
            tier1_only=tier1_only,
        )
        state_df, state_sum = prepare_state_anomaly_frame(
            eligibility_df=elig_tbl,
            project_root=root,
            start_date=start_date,
            end_date=end_date,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    elapsed_sec = time.perf_counter() - t0
    cohort_summary = {
        "district": dist_sum,
        "state": state_sum,
    }
    metadata = {
        "start_date": str(pd.Timestamp(start_date).strftime("%Y-%m-%d")),
        "end_date": str(pd.Timestamp(end_date).strftime("%Y-%m-%d")),
        "december_data_accessed": False,
        "district_columns_projected": list(DISTRICT_SELECT_COLUMNS),
        "state_columns_projected": list(STATE_SELECT_COLUMNS),
        "prep_runtime_seconds": round(elapsed_sec, 4),
        "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
        "district_df_memory_mb": round(float(dist_df.memory_usage(deep=False).sum()) / (1024 * 1024), 2),
        "state_df_memory_mb": round(float(state_df.memory_usage(deep=False).sum()) / (1024 * 1024), 2),
    }
    return PreparedAnomalyData(
        district_df=dist_df,
        state_df=state_df,
        cohort_summary=cohort_summary,
        metadata=metadata,
    )
