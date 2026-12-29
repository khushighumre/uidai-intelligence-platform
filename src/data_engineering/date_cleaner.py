"""Explicit date parsing and boundary validation for Aadhaar records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd

DEFAULT_DATE_FORMAT = "%d-%m-%Y"
MIN_VALID_DATE = pd.Timestamp("2009-01-01")


@dataclass
class DateValidationResult:
    """Result of vectorized date parsing and validation."""

    parsed_dates: pd.Series
    valid_mask: pd.Series
    missing_mask: pd.Series
    unparseable_mask: pd.Series
    out_of_range_mask: pd.Series


def validate_and_parse_dates(
    raw_dates: pd.Series,
    date_format: str = DEFAULT_DATE_FORMAT,
    min_date: pd.Timestamp = MIN_VALID_DATE,
    max_date: pd.Timestamp | None = None,
) -> DateValidationResult:
    """Parse raw date strings explicitly without fabricating missing dates."""
    if max_date is None:
        max_date = pd.Timestamp(datetime.now(timezone.utc).date() + timedelta(days=1))

    stripped = raw_dates.astype(str).str.strip()
    missing_tokens = {"", "null", "none", "nan", "n/a", "na", "-", "?"}
    missing_mask = stripped.str.lower().isin(missing_tokens)

    parsed = pd.to_datetime(
        stripped.where(~missing_mask, other=pd.NA),
        format=date_format,
        errors="coerce",
    )
    unparseable_mask = (~missing_mask) & parsed.isna()
    out_of_range_mask = parsed.notna() & ((parsed < min_date) | (parsed > max_date))
    valid_mask = (~missing_mask) & (~unparseable_mask) & (~out_of_range_mask)

    return DateValidationResult(
        parsed_dates=parsed,
        valid_mask=valid_mask,
        missing_mask=missing_mask,
        unparseable_mask=unparseable_mask,
        out_of_range_mask=out_of_range_mask,
    )
