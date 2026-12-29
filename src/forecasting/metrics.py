"""Leakage-safe forecasting evaluation metrics with explicit coverage and zero-denominator guards."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    eligible_origins: int | None = None,
) -> dict[str, Any]:
    """Compute MAE, RMSE, WAPE, and coverage strictly over non-missing observed targets."""
    yt = pd.to_numeric(pd.Series(y_true), errors="coerce").to_numpy(dtype=np.float64)
    yp = pd.to_numeric(pd.Series(y_pred), errors="coerce").to_numpy(dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} does not match y_pred shape {yp.shape}")

    n_total = int(eligible_origins) if eligible_origins is not None else int(yt.size)
    obs_mask = ~np.isnan(yt)
    valid_mask = obs_mask & (~np.isnan(yp))

    n_scorable = int(obs_mask.sum())
    n_scored = int(valid_mask.sum())
    coverage_rate = (n_scored / n_total * 100.0) if n_total > 0 else np.nan
    scored_over_scorable = (n_scored / n_scorable * 100.0) if n_scorable > 0 else np.nan

    if n_scored == 0:
        return {
            "eligible_origins": n_total,
            "scorable_targets": n_scorable,
            "scored_forecasts": 0,
            "forecast_coverage_rate_pct": coverage_rate,
            "scored_of_observed_pct": scored_over_scorable,
            "mae": np.nan,
            "rmse": np.nan,
            "wape": np.nan,
            "wape_status": "no_scored_forecasts",
            "mean_bias": np.nan,
        }

    err = yp[valid_mask] - yt[valid_mask]
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mean_bias = float(np.mean(err))

    denom = float(np.sum(np.abs(yt[valid_mask])))
    if denom == 0.0:
        wape = np.nan
        wape_status = "zero_denominator"
    else:
        wape = float(np.sum(abs_err) / denom * 100.0)
        wape_status = "ok"

    return {
        "eligible_origins": n_total,
        "scorable_targets": n_scorable,
        "scored_forecasts": n_scored,
        "forecast_coverage_rate_pct": coverage_rate,
        "scored_of_observed_pct": scored_over_scorable,
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "wape_status": wape_status,
        "mean_bias": mean_bias,
    }


def evaluate_predictions_by_group(
    df: pd.DataFrame,
    y_true_col: str = "target_value",
    y_pred_col: str = "y_pred",
    group_cols: tuple[str, ...] = ("target_name", "forecast_horizon", "geography_level", "origin_split"),
    eligible_col: str = "eligible_origin",
) -> pd.DataFrame:
    """Compute grouped accuracy and coverage metrics separately per target, horizon, grain, and split."""
    if df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for keys, sub in df.groupby(list(group_cols), sort=True):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        n_elig = int(sub[eligible_col].sum()) if eligible_col in sub.columns else int(len(sub))
        sub_eval = sub[sub[eligible_col]] if eligible_col in sub.columns else sub
        m = compute_regression_metrics(sub_eval[y_true_col], sub_eval[y_pred_col], eligible_origins=n_elig)
        row = {col: val for col, val in zip(group_cols, key_tuple)}
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_per_geography_errors(
    df: pd.DataFrame,
    y_true_col: str = "target_value",
    y_pred_col: str = "y_pred",
    group_cols: tuple[str, ...] = ("target_name", "forecast_horizon", "geography_level", "geography_id", "origin_split"),
) -> pd.DataFrame:
    """Compute per-geography error summaries so pooled metrics never hide individual entity error spread."""
    if df.empty:
        return pd.DataFrame()
    work = df[df["eligible_origin"]] if "eligible_origin" in df.columns else df
    return evaluate_predictions_by_group(
        work,
        y_true_col=y_true_col,
        y_pred_col=y_pred_col,
        group_cols=group_cols,
        eligible_col="eligible_origin",
    )
