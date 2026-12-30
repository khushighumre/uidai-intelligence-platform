"""Leakage-safe supervised ML feature construction for UIDAI forecasting (Phase 5.4.2 Batch 1).

Consumes prepared Phase 5.2 forecasting frames (`build_forecasting_dataset_from_frames` schema)
and Phase 5.4.1 configuration (`configs/phase5_4_ml.yaml`), derives strictly causal origin-time
and deterministic target-calendar features, preserves missingness semantics (`NaN` vs genuine zero),
and isolates predictors (`X`) from targets (`y`), split labels, and forbidden columns.

Does NOT train any ML models or modify Phase 1-5.4.1 approved artifacts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

SUPPORTED_ML_TARGETS: tuple[str, ...] = ("total_bio", "total_demo")
SUPPORTED_ML_HORIZONS: tuple[int, ...] = (1, 7)
SUPPORTED_ML_GRAINS: tuple[str, ...] = ("district", "state")

CORE_ORIGIN_NUMERIC_COLUMNS: tuple[str, ...] = (
    "hist_at_t",
    "hist_at_t_minus_1",
    "hist_at_t_minus_7",
    "hist_at_t_minus_14",
    "trailing_7d_mean",
    "trailing_7d_median",
    "trailing_7d_std",
    "trailing_7d_obs_count",
    "trailing_14d_mean",
    "trailing_14d_median",
    "trailing_14d_obs_count",
    "trailing_30d_obs_count",
    "last_obs_value",
    "days_since_last_obs",
)

CORE_ORIGIN_CALENDAR_COLUMNS: tuple[str, ...] = (
    "origin_day_of_week",
    "origin_is_weekend",
)

CORE_TARGET_CALENDAR_COLUMNS: tuple[str, ...] = (
    "target_day_of_week",
    "target_is_weekend",
)

DERIVED_CAUSAL_COLUMNS: tuple[str, ...] = (
    "hist_at_t_is_observed",
    "hist_at_t_minus_7_is_observed",
    "trailing_7d_vs_14d_ratio",
    "target_day_of_month",
    "target_is_month_start",
    "target_is_month_end",
)

ML_NUMERIC_PREDICTOR_COLUMNS: tuple[str, ...] = (
    *CORE_ORIGIN_NUMERIC_COLUMNS,
    *CORE_ORIGIN_CALENDAR_COLUMNS,
    *CORE_TARGET_CALENDAR_COLUMNS,
    *DERIVED_CAUSAL_COLUMNS,
)

ML_CATEGORICAL_PREDICTOR_COLUMNS: tuple[str, ...] = (
    "parent_state",
    "geography_id",
)

ML_ALL_PREDICTOR_COLUMNS: tuple[str, ...] = (
    *ML_NUMERIC_PREDICTOR_COLUMNS,
    *ML_CATEGORICAL_PREDICTOR_COLUMNS,
)

ROW_IDENTIFIER_COLUMNS: tuple[str, ...] = (
    "geography_level",
    "geography_id",
    "forecast_origin_date",
    "target_date",
    "forecast_horizon",
    "target_name",
    "target_observed",
)

COMPOSITE_IDENTITY_COLUMNS: tuple[str, ...] = (
    "geography_level",
    "geography_id",
    "target_name",
    "forecast_horizon",
    "forecast_origin_date",
)

OPTIONAL_META_COLUMNS: tuple[str, ...] = (
    "target_value",
    "eligible_origin",
    "exclusion_reason",
    "origin_split",
    "effective_split",
    "validation_purged_dec_overlap",
    "target_window",
    "target_in_study_range",
    "is_cross_boundary_target",
)

# Explicit leakage, regime-extrapolation, and identifier exclusions (Phase 5.4.1 audit)
FORBIDDEN_LEAKY_COLUMNS: frozenset[str] = frozenset(
    {
        "target_value",
        "target_observed",
        "origin_month",
        "target_month",
        "forecast_origin_date",
        "target_date",
        "forecast_horizon",
        "target_name",
        "geography_level",
        "eligible_origin",
        "exclusion_reason",
        "origin_split",
        "effective_split",
        "validation_purged_dec_overlap",
        "target_window",
        "target_in_study_range",
        "is_cross_boundary_target",
        "total_bio",
        "total_demo",
        "total_enroll",
        "total_operations",
        "total_operations_all_sources",
        "biometric_observed",
        "demographic_observed",
        "enrolment_observed",
        "all_sources_observed",
        "observed_source_count",
        "any_source_observed",
        "active_pincodes",
        "observed_pincodes",
        "pincode_multi_state_count",
        "observed_districts",
        "observed_states",
        "district_reporting_days",
        "district_active_days",
        "day_name",
        "quarter",
        "first_observed_date",
        "last_observed_date",
        "active_reporting_days",
        "reporting_coverage_pct",
    }
)

_FORBIDDEN_SUBSTRING_PATTERNS: tuple[str, ...] = (
    "_lag_",
    "_rolling_mean_",
    "_rolling_std_",
    "_daily_mean",
    "_daily_median",
    "_daily_std",
    "_max_daily",
    "_min_daily",
    "_observed_days",
    "_per_active_pincode",
    "_share",
    "_ratio",
    "_sum",
)

# Approved exception in _FORBIDDEN_SUBSTRING_PATTERNS
_APPROVED_EXCEPTIONS: frozenset[str] = frozenset({"trailing_7d_vs_14d_ratio"})

_REQUIRED_INPUT_COLUMNS: tuple[str, ...] = (
    *ROW_IDENTIFIER_COLUMNS,
    "target_value",
    *CORE_ORIGIN_NUMERIC_COLUMNS,
    *CORE_ORIGIN_CALENDAR_COLUMNS,
    *CORE_TARGET_CALENDAR_COLUMNS,
)


def load_ml_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load and validate the Phase 5.4 YAML configuration against approved feature lists."""
    path = config_path or (Path(__file__).resolve().parents[2] / "configs" / "phase5_4_ml.yaml")
    if not path.is_file():
        raise FileNotFoundError(f"Phase 5.4 ML config not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "features" not in cfg:
        raise ValueError(f"Invalid Phase 5.4 YAML config structure in {path}")

    feat_cfg = cfg["features"]
    configured_approved = set(feat_cfg.get("core_origin_numeric", []))
    configured_approved.update(feat_cfg.get("core_origin_boolean_or_int", []))
    configured_approved.update(feat_cfg.get("core_target_calendar", []))
    configured_approved.update(feat_cfg.get("derived_causal_features_5_4_2", []))
    configured_approved.update(feat_cfg.get("geography_identifier", []))

    expected = set(ML_ALL_PREDICTOR_COLUMNS)
    if configured_approved != expected:
        raise ValueError(
            f"Config feature allowlist mismatch vs ml_features.py: "
            f"missing={sorted(expected - configured_approved)}, extra={sorted(configured_approved - expected)}"
        )
    return cfg


def extract_parent_state(geography_id: pd.Series, geography_level: pd.Series) -> pd.Series:
    """Deterministically derive canonical parent_state from (geography_level, geography_id).

    - District rows must follow canonical `'State | District'` formatting; raises ValueError otherwise.
    - State rows map directly to stripped state name.
    - Unsupported levels fail explicitly rather than guessing or dropping rows.
    """
    if len(geography_id) != len(geography_level):
        raise ValueError("geography_id and geography_level lengths must match.")

    levels = geography_level.astype(str).to_numpy()
    geo_ids = geography_id.astype(str).to_numpy()
    out = np.empty(len(geo_ids), dtype=object)

    for idx, (lvl, gid) in enumerate(zip(levels, geo_ids)):
        gid_clean = gid.strip()
        if not gid_clean or gid_clean.lower() == "nan":
            raise ValueError(f"Empty or null geography_id encountered at index position {idx}.")
        if lvl == "district":
            if " | " not in gid_clean:
                raise ValueError(
                    f"Malformed district geography_id {gid!r}: expected canonical 'State | District'."
                )
            state_part, dist_part = gid_clean.split(" | ", 1)
            if not state_part.strip() or not dist_part.strip():
                raise ValueError(f"Empty state or district segment in geography_id {gid!r}.")
            out[idx] = state_part.strip()
        elif lvl == "state":
            out[idx] = gid_clean
        else:
            raise ValueError(
                f"Unsupported geography_level {lvl!r} for ML feature construction; "
                f"expected one of {SUPPORTED_ML_GRAINS}."
            )
    return pd.Series(out, index=geography_id.index, dtype="object", name="parent_state")


def validate_no_forbidden_columns(columns: Sequence[str]) -> None:
    """Verify that no forbidden leaky, split-control, or Phase 3 lag/summary columns appear in predictors."""
    cols = list(columns)
    direct_hits = sorted(set(cols) & FORBIDDEN_LEAKY_COLUMNS)
    if direct_hits:
        raise ValueError(f"Forbidden leaky or control columns detected in predictors: {direct_hits}")

    pattern_hits = sorted(
        c
        for c in cols
        if c not in _APPROVED_EXCEPTIONS and any(pat in c for pat in _FORBIDDEN_SUBSTRING_PATTERNS)
    )
    if pattern_hits:
        raise ValueError(f"Forbidden Phase 3 lag/rolling/summary columns detected in predictors: {pattern_hits}")


_INT64_MIN: int = int(np.iinfo(np.int64).min)
_INT64_MAX: int = int(np.iinfo(np.int64).max)
_FLOAT64_INT64_LOWER: float = float(_INT64_MIN)   # -2**63, exact in float64
_FLOAT64_INT64_UPPER_EXCL: float = float(2**63)   # 2**63, smallest float64 above int64 max


def validate_unique_identities(df: pd.DataFrame) -> None:
    """Reject duplicate composite identities without silently deduplicating rows."""
    missing = [c for c in COMPOSITE_IDENTITY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Cannot validate composite identity; missing columns: {missing}")

    h_raw = df["forecast_horizon"]
    if h_raw.isna().any():
        n_null = int(h_raw.isna().sum())
        raise ValueError(
            f"Invalid 'forecast_horizon' in composite identity: {n_null} null/missing values detected."
        )
    if pd.api.types.is_bool_dtype(h_raw) or (
        h_raw.dtype == object and any(type(v) in (bool, np.bool_) for v in h_raw.tolist())
    ):
        raise ValueError("Invalid 'forecast_horizon' in composite identity: boolean values are not valid integer horizons.")

    if pd.api.types.is_integer_dtype(h_raw):
        if pd.api.types.is_unsigned_integer_dtype(h_raw.dtype):
            h_u64 = h_raw.to_numpy(dtype=np.uint64)
            oob_u64 = h_u64 > np.uint64(_INT64_MAX)
            if oob_u64.any():
                sample_oob = [int(v) for v in h_u64[oob_u64][:3]]
                raise ValueError(
                    f"Invalid 'forecast_horizon' in composite identity: integer values outside representable "
                    f"np.int64 range [{_INT64_MIN}, {_INT64_MAX}] detected (sample={sample_oob})."
                )
        horizons = pd.Series(h_raw.to_numpy(dtype=np.int64), index=df.index, dtype=np.int64)
    elif h_raw.dtype == object and all(
        isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in h_raw.tolist()
    ):
        oob_py = [int(v) for v in h_raw.tolist() if int(v) < _INT64_MIN or int(v) > _INT64_MAX]
        if oob_py:
            raise ValueError(
                f"Invalid 'forecast_horizon' in composite identity: integer values outside representable "
                f"np.int64 range [{_INT64_MIN}, {_INT64_MAX}] detected (sample={oob_py[:3]})."
            )
        horizons = pd.Series([int(v) for v in h_raw.tolist()], index=df.index, dtype=np.int64)
    else:
        if h_raw.dtype == object:
            oob_py = [
                int(v)
                for v in h_raw.tolist()
                if isinstance(v, (int, np.integer))
                and not isinstance(v, (bool, np.bool_))
                and (int(v) < _INT64_MIN or int(v) > _INT64_MAX)
            ]
            if oob_py:
                raise ValueError(
                    f"Invalid 'forecast_horizon' in composite identity: integer values outside representable "
                    f"np.int64 range [{_INT64_MIN}, {_INT64_MAX}] detected (sample={oob_py[:3]})."
                )
        try:
            h_num = pd.to_numeric(h_raw, errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid 'forecast_horizon' in composite identity: non-numeric values detected ({exc})."
            ) from exc

        if np.isinf(h_num).any():
            pos_cnt = int(np.isposinf(h_num).sum())
            neg_cnt = int(np.isneginf(h_num).sum())
            raise ValueError(
                f"Invalid 'forecast_horizon' in composite identity: non-finite infinity values (+inf={pos_cnt}, -inf={neg_cnt})."
            )
        if (np.floor(h_num) != h_num).any():
            sample_frac = [float(v) for v in h_num[np.floor(h_num) != h_num][:3]]
            raise ValueError(
                f"Invalid 'forecast_horizon' in composite identity: fractional values detected (sample={sample_frac}). "
                "Horizons must be exact integers without truncation or rounding."
            )
        oob_mask = (h_num < _FLOAT64_INT64_LOWER) | (h_num >= _FLOAT64_INT64_UPPER_EXCL)
        if oob_mask.any():
            sample_oob = [float(v) for v in h_num[oob_mask][:3]]
            raise ValueError(
                f"Invalid 'forecast_horizon' in composite identity: finite values outside representable "
                f"np.int64 range [{_INT64_MIN}, {_INT64_MAX}] detected (sample={sample_oob})."
            )
        horizons = pd.Series(h_num.astype(np.int64), index=df.index, dtype=np.int64)

    # Normalize only the 5 identity columns to detect exact or mixed-representation duplicates cheaply
    origins = pd.to_datetime(df["forecast_origin_date"], errors="raise")
    id_view = pd.DataFrame(
        {
            "geography_level": df["geography_level"].astype(str),
            "geography_id": df["geography_id"].astype(str),
            "target_name": df["target_name"].astype(str),
            "forecast_horizon": horizons,
            "forecast_origin_date": origins,
        },
        index=df.index,
    )
    dup_mask = id_view.duplicated(keep=False)
    if dup_mask.any():
        n_dup_rows = int(dup_mask.sum())
        dup_keys = id_view.loc[dup_mask].drop_duplicates()
        n_dup_keys = int(len(dup_keys))
        sample = [tuple(r) for r in dup_keys.head(3).itertuples(index=False, name=None)]
        raise ValueError(
            f"Duplicate composite identity detected on {COMPOSITE_IDENTITY_COLUMNS}: "
            f"{n_dup_rows} rows across {n_dup_keys} duplicate keys (sample={sample}). "
            "Rows must not be silently deduplicated."
        )


def validate_numerical_finiteness(
    df: pd.DataFrame,
    columns: Sequence[str],
    *,
    allow_nan: bool = True,
    context: str = "predictors",
) -> None:
    """Reject +inf/-inf values in numerical columns while preserving legitimate NaNs when allowed."""
    for col in columns:
        if col not in df.columns:
            raise ValueError(f"Cannot validate finiteness; missing {context} column {col!r}.")
        series = df[col]
        # Boolean columns are finite by construction; non-bool series parsed via numeric conversion
        if pd.api.types.is_bool_dtype(series):
            continue
        try:
            arr = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric values found in {context} column {col!r}: {exc}") from exc

        if not allow_nan and np.isnan(arr).any():
            n_nan = int(np.isnan(arr).sum())
            raise ValueError(f"Unexpected NaN values ({n_nan}) in {context} column {col!r}.")
        if np.isinf(arr).any():
            pos_cnt = int(np.isposinf(arr).sum())
            neg_cnt = int(np.isneginf(arr).sum())
            raise ValueError(
                f"Non-finite infinity values detected in {context} column {col!r}: "
                f"+inf={pos_cnt}, -inf={neg_cnt}. Infinity values are rejected."
            )


def validate_target_integrity(df: pd.DataFrame) -> None:
    """Enforce strict boolean target_observed and valid finite nonnegative/NaN target_value semantics."""
    for col in ("target_observed", "target_value"):
        if col not in df.columns:
            raise ValueError(f"Cannot validate target integrity; missing column {col!r}.")

    obs_col = df["target_observed"]
    if obs_col.isna().any():
        n_null = int(obs_col.isna().sum())
        raise ValueError(f"Column 'target_observed' contains {n_null} null/missing values; expected strict booleans.")

    if not pd.api.types.is_bool_dtype(obs_col):
        if obs_col.dtype == object and all(type(v) in (bool, np.bool_) for v in obs_col.tolist()):
            obs_mask = pd.Series([bool(v) for v in obs_col.tolist()], index=df.index, dtype=bool)
        else:
            raise ValueError(
                f"Column 'target_observed' must contain valid boolean values only; got dtype={obs_col.dtype!s}."
            )
    else:
        obs_mask = obs_col.astype(bool)

    try:
        y_vals = pd.to_numeric(df["target_value"], errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Column 'target_value' contains invalid non-numeric values: {exc}") from exc

    obs_arr = obs_mask.to_numpy(dtype=bool)
    y_obs = y_vals[obs_arr]
    y_unobs = y_vals[~obs_arr]

    if np.isnan(y_obs).any():
        n_miss_obs = int(np.isnan(y_obs).sum())
        raise ValueError(
            f"Target integrity violated: {n_miss_obs} rows have target_observed==True with NaN target_value."
        )
    if np.isinf(y_obs).any():
        pos_cnt = int(np.isposinf(y_obs).sum())
        neg_cnt = int(np.isneginf(y_obs).sum())
        raise ValueError(
            f"Target integrity violated: observed target_value contains non-finite infinity (+inf={pos_cnt}, -inf={neg_cnt})."
        )
    if (y_obs < 0.0).any():
        n_neg = int((y_obs < 0.0).sum())
        min_val = float(np.min(y_obs))
        raise ValueError(
            f"Target integrity violated: {n_neg} observed target_value rows are negative (min={min_val}); "
            "operational counts must be >= 0."
        )
    if not np.isnan(y_unobs).all():
        n_non_na = int((~np.isnan(y_unobs)).sum())
        raise ValueError(
            f"Target integrity violated: {n_non_na} unobserved rows (target_observed==False) contain non-NaN target_value."
        )


def validate_source_panel(
    df: pd.DataFrame,
    target_name: str,
    horizon: int,
    geography_level: str,
) -> None:
    """Validate input schema, uniqueness, finiteness, horizon alignment, and target integrity."""
    if target_name not in SUPPORTED_ML_TARGETS:
        raise ValueError(f"Unsupported target_name {target_name!r}; expected one of {SUPPORTED_ML_TARGETS}.")
    if int(horizon) not in SUPPORTED_ML_HORIZONS:
        raise ValueError(f"Unsupported forecast_horizon {horizon!r}; expected one of {SUPPORTED_ML_HORIZONS}.")
    if geography_level not in SUPPORTED_ML_GRAINS:
        raise ValueError(f"Unsupported geography_level {geography_level!r}; expected one of {SUPPORTED_ML_GRAINS}.")

    missing_cols = sorted(set(_REQUIRED_INPUT_COLUMNS) - set(df.columns))
    if missing_cols:
        raise ValueError(f"Input forecasting DataFrame missing required columns: {missing_cols}")

    validate_unique_identities(df)
    validate_target_integrity(df)

    sub = df[
        (df["target_name"] == target_name)
        & (df["forecast_horizon"] == int(horizon))
        & (df["geography_level"] == geography_level)
    ]
    if sub.empty:
        raise ValueError(
            f"No rows found for target={target_name!r}, horizon={horizon}, geography_level={geography_level!r}."
        )

    origins = pd.to_datetime(sub["forecast_origin_date"], errors="raise")
    targets = pd.to_datetime(sub["target_date"], errors="raise")
    expected_targets = origins + pd.to_timedelta(int(horizon), unit="D")
    if not (targets == expected_targets).all():
        raise ValueError(
            f"Horizon alignment check failed: target_date != forecast_origin_date + {int(horizon)} days."
        )

    validate_numerical_finiteness(
        sub,
        [*CORE_ORIGIN_NUMERIC_COLUMNS, *CORE_ORIGIN_CALENDAR_COLUMNS, *CORE_TARGET_CALENDAR_COLUMNS],
        allow_nan=True,
        context="source predictors",
    )


def validate_feature_origin_safety(feature_df: pd.DataFrame, predictor_columns: Sequence[str] = ML_ALL_PREDICTOR_COLUMNS) -> None:
    """Verify final ML predictor matrix obeys column ordering, uniqueness, finiteness, causality, and target integrity."""
    validate_no_forbidden_columns(predictor_columns)

    missing_preds = [c for c in predictor_columns if c not in feature_df.columns]
    if missing_preds:
        raise ValueError(f"Constructed feature DataFrame missing predictor columns: {missing_preds}")

    if set(predictor_columns) != set(ML_ALL_PREDICTOR_COLUMNS):
        raise ValueError("Predictor column set diverges from approved ML_ALL_PREDICTOR_COLUMNS.")

    if all(c in feature_df.columns for c in COMPOSITE_IDENTITY_COLUMNS):
        validate_unique_identities(feature_df)
    if {"target_observed", "target_value"}.issubset(feature_df.columns):
        validate_target_integrity(feature_df)

    numeric_preds = [c for c in predictor_columns if c in ML_NUMERIC_PREDICTOR_COLUMNS]
    validate_numerical_finiteness(feature_df, numeric_preds, allow_nan=True, context="ML predictors")

    # Check non-negative causal bounds without hiding NaNs
    for col, max_bound in (("trailing_7d_obs_count", 7.0), ("trailing_14d_obs_count", 14.0), ("trailing_30d_obs_count", 30.0)):
        vals = feature_df[col].dropna()
        if ((vals < 0.0) | (vals > max_bound)).any():
            raise ValueError(f"Feature {col} outside valid bounds [0, {max_bound}].")

    dsl = feature_df["days_since_last_obs"].dropna()
    if (dsl < 0.0).any():
        raise ValueError("Feature days_since_last_obs contains negative values (origin causality violation).")

    # Verify NaN vs observed zero integrity for origin observation flags
    na_t = feature_df["hist_at_t"].isna()
    obs_flag_t = feature_df["hist_at_t_is_observed"].astype(int)
    if not (obs_flag_t.loc[na_t] == 0).all():
        raise ValueError("Missingness invariant violated: NaN hist_at_t marked hist_at_t_is_observed == 1.")
    if not (obs_flag_t.loc[~na_t] == 1).all():
        raise ValueError("Missingness invariant violated: finite (including 0.0) hist_at_t marked hist_at_t_is_observed == 0.")


def build_ml_feature_dataframe(
    dataset_df: pd.DataFrame,
    target_name: str,
    horizon: int,
    geography_level: str,
    *,
    require_eligible_origin: bool = False,
    drop_unobserved_targets: bool = False,
) -> pd.DataFrame:
    """Construct a deterministic, leakage-safe ML modeling table for one (target, horizon, grain) slice.

    All rows of the slice are preserved by default (`require_eligible_origin=False`,
    `drop_unobserved_targets=False`) so callers retain full split visibility via `meta`.
    Numeric predictors are stored in `float32` / `int8` for 7.68 GB RAM efficiency, while
    unobserved historical values remain `NaN` (never coerced to zero).
    """
    validate_source_panel(
        dataset_df,
        target_name=target_name,
        horizon=int(horizon),
        geography_level=geography_level,
    )

    mask = (
        (dataset_df["target_name"] == target_name)
        & (dataset_df["forecast_horizon"] == int(horizon))
        & (dataset_df["geography_level"] == geography_level)
    )
    if require_eligible_origin:
        if "eligible_origin" not in dataset_df.columns:
            raise ValueError("require_eligible_origin=True requires `eligible_origin` column.")
        mask &= dataset_df["eligible_origin"].eq(True)
    if drop_unobserved_targets:
        mask &= dataset_df["target_observed"].eq(True)

    present_meta = [*ROW_IDENTIFIER_COLUMNS, *[c for c in OPTIONAL_META_COLUMNS if c in dataset_df.columns and c not in ROW_IDENTIFIER_COLUMNS]]
    needed_cols = list(dict.fromkeys([*present_meta, *CORE_ORIGIN_NUMERIC_COLUMNS, *CORE_ORIGIN_CALENDAR_COLUMNS, *CORE_TARGET_CALENDAR_COLUMNS]))

    work = dataset_df.loc[mask, needed_cols].copy()
    work["forecast_origin_date"] = pd.to_datetime(work["forecast_origin_date"])
    work["target_date"] = pd.to_datetime(work["target_date"])
    work["forecast_horizon"] = work["forecast_horizon"].astype(np.int16)

    # Deterministic ordering guarantees identical matrices regardless of upstream row order
    work = work.sort_values(
        ["geography_level", "geography_id", "target_name", "forecast_horizon", "forecast_origin_date"]
    ).reset_index(drop=True)

    # Cast approved core features to compact numeric dtypes while preserving NaN
    for col in CORE_ORIGIN_NUMERIC_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="raise").astype(np.float32)

    work["origin_day_of_week"] = pd.to_numeric(work["origin_day_of_week"], errors="raise").astype(np.int8)
    work["origin_is_weekend"] = work["origin_is_weekend"].astype(bool).astype(np.int8)
    work["target_day_of_week"] = pd.to_numeric(work["target_day_of_week"], errors="raise").astype(np.int8)
    work["target_is_weekend"] = work["target_is_weekend"].astype(bool).astype(np.int8)

    # Approved causal derived features (Phase 5.4.1 report Section 2 & Table 5.4.1)
    work["parent_state"] = extract_parent_state(work["geography_id"], work["geography_level"])
    work["hist_at_t_is_observed"] = work["hist_at_t"].notna().astype(np.int8)
    work["hist_at_t_minus_7_is_observed"] = work["hist_at_t_minus_7"].notna().astype(np.int8)

    # Preserve NaN when either 7d or 14d trailing mean is missing; never zero-fill missing windows
    m7 = work["trailing_7d_mean"].to_numpy(dtype=np.float32)
    m14 = work["trailing_14d_mean"].to_numpy(dtype=np.float32)
    ratio = np.full(len(work), np.nan, dtype=np.float32)
    valid_ratio = (~np.isnan(m7)) & (~np.isnan(m14)) & (m14 >= 0.0)
    ratio[valid_ratio] = m7[valid_ratio] / (m14[valid_ratio] + np.float32(1.0))
    work["trailing_7d_vs_14d_ratio"] = ratio

    td = pd.to_datetime(work["target_date"])
    work["target_day_of_month"] = td.dt.day.astype(np.int8)
    work["target_is_month_start"] = td.dt.is_month_start.astype(np.int8)
    work["target_is_month_end"] = td.dt.is_month_end.astype(np.int8)

    # Preserve genuine unobserved target as float32 NaN (not nullable Int64 which breaks numpy estimators)
    obs_target = work["target_observed"].eq(True)
    y_clean = pd.to_numeric(work["target_value"], errors="coerce").astype(np.float32)
    work["target_value"] = y_clean.where(obs_target, other=np.float32(np.nan))

    validate_feature_origin_safety(work, ML_ALL_PREDICTOR_COLUMNS)

    ordered_cols = list(dict.fromkeys([*present_meta, *ML_ALL_PREDICTOR_COLUMNS]))
    return work[ordered_cols]


def split_ml_features_target_meta(
    feature_df: pd.DataFrame,
    *,
    predictor_columns: Sequence[str] = ML_ALL_PREDICTOR_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Separate validated predictor matrix `X`, target vector `y`, and row/split metadata `meta`."""
    validate_no_forbidden_columns(predictor_columns)
    validate_feature_origin_safety(feature_df, predictor_columns)

    X = feature_df[list(predictor_columns)].copy()
    y = pd.Series(feature_df["target_value"].to_numpy(dtype=np.float32), index=feature_df.index, name="target_value")
    meta_cols = [c for c in (*ROW_IDENTIFIER_COLUMNS, *OPTIONAL_META_COLUMNS) if c in feature_df.columns]
    meta = feature_df[list(dict.fromkeys(meta_cols))].copy()
    return X, y, meta
