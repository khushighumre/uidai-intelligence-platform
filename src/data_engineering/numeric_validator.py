"""Numeric validation for operational Aadhaar count columns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_EXTREME_VALUE_THRESHOLD = 10_000


@dataclass
class NumericValidationResult:
    """Result of validating operational count columns on a chunk."""

    cleaned_columns: dict[str, pd.Series]
    valid_mask: pd.Series
    missing_mask: pd.Series
    non_numeric_mask: pd.Series
    fractional_mask: pd.Series
    negative_mask: pd.Series
    extreme_value_mask: pd.Series


def validate_operational_counts(
    df: pd.DataFrame,
    operational_columns: tuple[str, ...] | list[str],
    extreme_threshold: int = DEFAULT_EXTREME_VALUE_THRESHOLD,
) -> NumericValidationResult:
    """Validate non-negative integer operational counts without imputation or capping."""
    index = df.index
    missing_tokens = {"", "null", "none", "nan", "n/a", "na", "-", "?"}

    missing_any = pd.Series(False, index=index)
    non_numeric_any = pd.Series(False, index=index)
    fractional_any = pd.Series(False, index=index)
    negative_any = pd.Series(False, index=index)
    extreme_any = pd.Series(False, index=index)
    cleaned_cols: dict[str, pd.Series] = {}

    for col in operational_columns:
        raw = df[col].astype(str).str.strip()
        col_missing = raw.str.lower().isin(missing_tokens)
        missing_any |= col_missing

        numeric = pd.to_numeric(raw.where(~col_missing, other=pd.NA), errors="coerce")
        col_non_numeric = (~col_missing) & numeric.isna()
        non_numeric_any |= col_non_numeric

        finite_vals = numeric.fillna(0.0).to_numpy(dtype=np.float64)
        col_fractional = numeric.notna() & pd.Series(np.mod(finite_vals, 1.0) != 0.0, index=index)
        fractional_any |= col_fractional

        col_negative = numeric.notna() & (numeric < 0)
        negative_any |= col_negative

        col_extreme = numeric.notna() & (numeric >= extreme_threshold)
        extreme_any |= col_extreme

        # Cast valid rows to Int64 (nullable int) while preserving invalid as NA cleanly
        valid_col = (~col_missing) & (~col_non_numeric) & (~col_fractional) & (~col_negative)
        cleaned_series = pd.Series(pd.array([pd.NA] * len(df), dtype="Int64"), index=index)
        if valid_col.any():
            cleaned_series.loc[valid_col] = numeric.loc[valid_col].astype(np.int64)
        cleaned_cols[col] = cleaned_series

    valid_mask = (~missing_any) & (~non_numeric_any) & (~fractional_any) & (~negative_any)
    return NumericValidationResult(
        cleaned_columns=cleaned_cols,
        valid_mask=valid_mask,
        missing_mask=missing_any,
        non_numeric_mask=non_numeric_any,
        fractional_mask=fractional_any,
        negative_mask=negative_any,
        extreme_value_mask=extreme_any,
    )
