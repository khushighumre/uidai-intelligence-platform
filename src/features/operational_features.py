"""Cross-category operational totals, ratios, and intensity features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    valid_mask: pd.Series,
) -> pd.Series:
    """Compute float64 ratio strictly where valid_mask & denominator > 0; else NaN."""
    num_f = pd.to_numeric(numerator, errors="coerce").astype(np.float64)
    den_f = pd.to_numeric(denominator, errors="coerce").astype(np.float64)
    ok = valid_mask.fillna(False) & num_f.notna() & den_f.notna() & (den_f > 0)
    out = pd.Series(np.nan, index=numerator.index, dtype=np.float64)
    out.loc[ok] = num_f.loc[ok] / den_f.loc[ok]
    return out


def add_operational_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add total_operations, ratios, and per-active-pincode intensities."""
    out = df.copy()

    any_obs = (
        out["biometric_observed"].astype(bool)
        | out["demographic_observed"].astype(bool)
        | out["enrolment_observed"].astype(bool)
    )
    all_obs = out["all_sources_observed"].astype(bool)

    ops_sum = (
        out["total_bio"].fillna(0).astype(np.int64)
        + out["total_demo"].fillna(0).astype(np.int64)
        + out["total_enroll"].fillna(0).astype(np.int64)
    )
    out["total_operations"] = pd.Series(ops_sum, index=out.index, dtype="Int64").where(any_obs, other=pd.NA)
    out["total_operations_all_sources"] = pd.Series(ops_sum, index=out.index, dtype="Int64").where(all_obs, other=pd.NA)

    out["bio_to_enroll_ratio"] = _safe_ratio(
        out["total_bio"],
        out["total_enroll"],
        out["biometric_observed"] & out["enrolment_observed"],
    )
    out["demo_to_enroll_ratio"] = _safe_ratio(
        out["total_demo"],
        out["total_enroll"],
        out["demographic_observed"] & out["enrolment_observed"],
    )

    if "active_pincodes" in out.columns:
        out["enroll_per_active_pincode"] = _safe_ratio(
            out["total_enroll"], out["active_pincodes"], out["enrolment_observed"]
        )
        out["bio_per_active_pincode"] = _safe_ratio(
            out["total_bio"], out["active_pincodes"], out["biometric_observed"]
        )
        out["demo_per_active_pincode"] = _safe_ratio(
            out["total_demo"], out["active_pincodes"], out["demographic_observed"]
        )

    return out
