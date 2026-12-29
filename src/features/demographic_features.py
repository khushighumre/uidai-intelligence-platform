"""Demographic age-share features computed independently within each source."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_share(numerator: pd.Series, denominator: pd.Series, observed_mask: pd.Series) -> pd.Series:
    num_f = pd.to_numeric(numerator, errors="coerce").astype(np.float64)
    den_f = pd.to_numeric(denominator, errors="coerce").astype(np.float64)
    ok = observed_mask.fillna(False) & num_f.notna() & den_f.notna() & (den_f > 0)
    out = pd.Series(np.nan, index=numerator.index, dtype=np.float64)
    out.loc[ok] = num_f.loc[ok] / den_f.loc[ok]
    return out


def add_demographic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute enrolment, biometric, and demographic age-group shares."""
    out = df.copy()
    enrol_obs = out["enrolment_observed"].astype(bool)
    bio_obs = out["biometric_observed"].astype(bool)
    demo_obs = out["demographic_observed"].astype(bool)

    out["child_enrollment_share"] = _safe_share(out["age_0_5"], out["total_enroll"], enrol_obs)
    out["school_age_enrollment_share"] = _safe_share(out["age_5_17"], out["total_enroll"], enrol_obs)
    out["adult_enrollment_share"] = _safe_share(out["age_18_greater"], out["total_enroll"], enrol_obs)

    out["bio_child_share"] = _safe_share(out["bio_age_5_17"], out["total_bio"], bio_obs)
    out["bio_adult_share"] = _safe_share(out["bio_age_17_"], out["total_bio"], bio_obs)

    out["demo_child_share"] = _safe_share(out["demo_age_5_17"], out["total_demo"], demo_obs)
    out["demo_adult_share"] = _safe_share(out["demo_age_17_"], out["total_demo"], demo_obs)
    return out
