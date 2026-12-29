"""Shared statistical, validation, and audit utilities for Phase 4."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


EXPECTED_PHASE3_FILES: dict[str, tuple[str, ...]] = {
    "district_daily_features.parquet": ("date", "state", "district"),
    "state_daily_features.parquet": ("date", "state"),
    "national_daily_features.parquet": ("date",),
    "district_summary_features.parquet": ("state", "district"),
    "district_calendar_features.parquet": ("date", "state", "district"),
}


def compute_sha256(path: Path, buf_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(buf_size):
            h.update(chunk)
    return h.hexdigest()


def verify_phase3_inputs(
    feature_store_dir: Path,
    processed_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Verify existence, key uniqueness, and hashes of Phase 3 feature store outputs."""
    if not feature_store_dir.is_dir():
        raise FileNotFoundError(f"Phase 3 feature_store directory missing: {feature_store_dir}")

    audit: dict[str, dict[str, Any]] = {}
    for fname, keys in EXPECTED_PHASE3_FILES.items():
        path = feature_store_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 3 file missing: {path}")

        df_keys = pd.read_parquet(path, columns=list(keys))
        if df_keys.duplicated(subset=list(keys)).any():
            raise ValueError(f"Duplicate keys found in {fname} on {keys}")

        audit[fname] = {
            "path": str(path),
            "size_bytes": int(path.stat().st_size),
            "sha256": compute_sha256(path),
            "rows": int(len(df_keys)),
            "keys": list(keys),
        }

    if processed_dir is not None:
        for clean_name in ("biometric_clean.parquet", "demographic_clean.parquet", "enrolment_clean.parquet"):
            cp = processed_dir / clean_name
            if cp.is_file():
                audit[clean_name] = {
                    "path": str(cp),
                    "size_bytes": int(cp.stat().st_size),
                    "sha256": compute_sha256(cp),
                }
    return audit


def compute_descriptive_stats(series: pd.Series) -> dict[str, Any]:
    """Compute parametric and robust descriptive statistics ignoring missing values."""
    total_len = int(len(series))
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    n = int(vals.size)
    missing = total_len - n
    if n == 0:
        return {
            "count": 0,
            "missing_count": missing,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": np.nan,
            "p25": np.nan,
            "p75": np.nan,
            "iqr": np.nan,
            "max": np.nan,
            "mad": np.nan,
            "skewness": np.nan,
            "kurtosis": np.nan,
            "zero_count": 0,
            "zero_pct": np.nan,
        }

    p25, median, p75 = np.percentile(vals, [25, 50, 75])
    iqr = float(p75 - p25)
    mad = float(np.median(np.abs(vals - median)))
    std = float(np.std(vals, ddof=1)) if n > 1 else np.nan
    zero_count = int(np.sum(vals == 0.0))

    if n >= 3 and std is not None and not np.isnan(std) and std > 0.0:
        skew = float(stats.skew(vals, bias=False))
        kurt = float(stats.kurtosis(vals, fisher=True, bias=False)) if n >= 4 else np.nan
    else:
        skew = np.nan
        kurt = np.nan

    return {
        "count": n,
        "missing_count": missing,
        "mean": float(np.mean(vals)),
        "median": float(median),
        "std": std,
        "min": float(np.min(vals)),
        "p25": float(p25),
        "p75": float(p75),
        "iqr": iqr,
        "max": float(np.max(vals)),
        "mad": mad,
        "skewness": skew,
        "kurtosis": kurt,
        "zero_count": zero_count,
        "zero_pct": (zero_count / n) * 100.0,
    }


def benjamini_hochberg(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR adjustment while preserving NaN entries."""
    arr = np.asarray(p_values, dtype=np.float64)
    adjusted = np.full_like(arr, np.nan, dtype=np.float64)
    valid_idx = np.where(~np.isnan(arr))[0]
    m = len(valid_idx)
    if m == 0:
        return adjusted

    valid_p = arr[valid_idx]
    order = np.argsort(valid_p)
    sorted_p = valid_p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_adj = sorted_p * (m / ranks)
    # Enforce monotonicity from largest to smallest rank
    monotone = np.minimum.accumulate(raw_adj[::-1])[::-1]
    monotone = np.clip(monotone, 0.0, 1.0)

    out_valid = np.empty(m, dtype=np.float64)
    out_valid[order] = monotone
    adjusted[valid_idx] = out_valid
    return adjusted


def fisher_z_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute asymptotic 95% confidence interval via Fisher z-transformation."""
    if n <= 3 or np.isnan(r):
        return (np.nan, np.nan)
    if abs(r) >= 1.0 - 1e-12:
        return (float(r), float(r))
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3.0)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return (float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se)))


def safe_correlation(
    x: pd.Series,
    y: pd.Series,
    method: str = "spearman",
) -> dict[str, Any]:
    """Compute Pearson or Spearman correlation on valid paired observations safely."""
    df_pair = pd.DataFrame(
        {
            "x": pd.to_numeric(x, errors="coerce"),
            "y": pd.to_numeric(y, errors="coerce"),
        }
    ).dropna()
    n = int(len(df_pair))
    if n < 3:
        return {"n": n, "r": np.nan, "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan, "note": "insufficient_n"}

    xv = df_pair["x"].to_numpy(dtype=np.float64)
    yv = df_pair["y"].to_numpy(dtype=np.float64)
    if np.std(xv) == 0.0 or np.std(yv) == 0.0:
        return {"n": n, "r": np.nan, "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan, "note": "zero_variance"}

    if method == "pearson":
        r, p = stats.pearsonr(xv, yv)
    elif method == "spearman":
        r, p = stats.spearmanr(xv, yv)
    else:
        raise ValueError(f"Unsupported correlation method: {method}")

    ci_low, ci_high = fisher_z_ci(float(r), n)
    return {
        "n": n,
        "r": float(r),
        "p_value": float(p),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "note": "ok",
    }
