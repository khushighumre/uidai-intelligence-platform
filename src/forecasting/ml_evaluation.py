"""Validation-only ML evaluation metrics, baseline comparison, and model selection (Phase 5.4.2 Batch 2).

Uses the exact Phase 5.3.2 metric formulas (`compute_regression_metrics` and
`summarize_per_geography_errors` from `src.forecasting.metrics`), evaluates exclusively on
observed validation targets (`target_observed == True`, `target_date < 2025-12-01`),
and freezes model selection before any December 2025 evaluation.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.forecasting.metrics import compute_regression_metrics, summarize_per_geography_errors
from src.forecasting.split_generator import TEST_START


def evaluate_prediction_slice(
    preds_df: pd.DataFrame,
    *,
    eligible_eval_rows: int | None = None,
) -> dict[str, Any]:
    """Compute exact MAE, RMSE, WAPE, Bias, coverage, and macro geo MAE over observed targets."""
    if preds_df.empty:
        raise ValueError("Cannot evaluate empty prediction DataFrame.")

    if (pd.to_datetime(preds_df["target_date"]) >= pd.Timestamp(TEST_START)).any():
        raise AssertionError("Batch 2 evaluation refused: December test target detected in predictions.")

    # Calculate metrics strictly on observed targets (preserves missingness semantics)
    obs_mask = preds_df["target_observed"].eq(True)
    y_true = pd.to_numeric(preds_df["actual_value"], errors="coerce").where(obs_mask, other=np.nan)
    y_pred = pd.to_numeric(preds_df["predicted_value"], errors="coerce")

    n_elig = int(eligible_eval_rows) if eligible_eval_rows is not None else int(len(preds_df))
    m = compute_regression_metrics(y_true=y_true, y_pred=y_pred, eligible_origins=n_elig)

    scored_sub = preds_df.loc[obs_mask & y_pred.notna()].copy()
    if not scored_sub.empty:
        scored_sub["eligible_origin"] = True
        per_geo = summarize_per_geography_errors(
            scored_sub.assign(origin_split="validation"),
            y_true_col="actual_value",
            y_pred_col="predicted_value",
            group_cols=("geography_id",),
        )
        macro_geo_mae = float(per_geo["mae"].mean())
        macro_geo_median_mae = float(per_geo["mae"].median())
        macro_geo_rmse = float(per_geo["rmse"].mean())
        n_geos = int((per_geo["scored_forecasts"] > 0).sum())
    else:
        macro_geo_mae = macro_geo_median_mae = macro_geo_rmse = np.nan
        n_geos = 0

    return {
        "eligible_eval_rows": n_elig,
        "observed_targets": int(m["scorable_targets"]),
        "scored_rows": int(m["scored_forecasts"]),
        "prediction_coverage_pct": float(m["forecast_coverage_rate_pct"]) if pd.notna(m["forecast_coverage_rate_pct"]) else np.nan,
        "n_geographies_evaluated": n_geos,
        "mae": float(m["mae"]) if pd.notna(m["mae"]) else np.nan,
        "rmse": float(m["rmse"]) if pd.notna(m["rmse"]) else np.nan,
        "wape": float(m["wape"]) if pd.notna(m["wape"]) else np.nan,
        "wape_status": str(m["wape_status"]),
        "bias": float(m["mean_bias"]) if pd.notna(m["mean_bias"]) else np.nan,
        "macro_geo_mae": macro_geo_mae,
        "macro_geo_median_mae": macro_geo_median_mae,
        "macro_geo_rmse": macro_geo_rmse,
    }


def summarize_pooled_validation_results(cutoff_results_df: pd.DataFrame, pooled_preds_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-cutoff predictions into pooled validation performance per candidate config."""
    if pooled_preds_df.empty or cutoff_results_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    grp_cols = ["target_name", "forecast_horizon", "geography_level", "config_id", "model_family"]
    for (t_name, h, g_lvl, cfg_id, m_fam), sub_pred in pooled_preds_df.groupby(grp_cols, sort=True):
        m = evaluate_prediction_slice(sub_pred, eligible_eval_rows=int(len(sub_pred)))
        c_sub = cutoff_results_df[
            (cutoff_results_df["target_name"] == t_name)
            & (cutoff_results_df["forecast_horizon"] == h)
            & (cutoff_results_df["geography_level"] == g_lvl)
            & (cutoff_results_df["config_id"] == cfg_id)
        ]
        rows.append(
            {
                "target_name": t_name,
                "forecast_horizon": int(h),
                "geography_level": g_lvl,
                "config_id": cfg_id,
                "model_family": m_fam,
                "n_cutoffs": int(len(c_sub)),
                "cutoffs_evaluated": ";".join(c_sub["validation_cutoff"].astype(str).tolist()),
                "min_train_rows": int(c_sub["train_rows"].min()),
                "max_train_rows": int(c_sub["train_rows"].max()),
                "val_rows": int(m["scored_rows"]),
                "observed_targets": int(m["observed_targets"]),
                "prediction_coverage_pct": m["prediction_coverage_pct"],
                "n_geographies_evaluated": m["n_geographies_evaluated"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "wape": m["wape"],
                "wape_status": m["wape_status"],
                "bias": m["bias"],
                "macro_geo_mae": m["macro_geo_mae"],
                "macro_geo_median_mae": m["macro_geo_median_mae"],
                "macro_geo_rmse": m["macro_geo_rmse"],
                "total_fit_seconds": float(c_sub["fit_seconds"].sum()),
                "max_peak_traced_mb": float(c_sub["peak_traced_mb"].max()),
                "max_process_rss_mb": float(c_sub["process_rss_mb"].max()),
                "params_json": str(c_sub["params_json"].iloc[0]),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["target_name", "forecast_horizon", "geography_level", "wape", "mae", "config_id"]).reset_index(drop=True)
    return out


def compare_and_select_validation_models(
    pooled_val_df: pd.DataFrame,
    *,
    baseline_val_selection_df: pd.DataFrame | None = None,
    baseline_val_metrics_df: pd.DataFrame | None = None,
    min_coverage_pct: float = 90.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare all candidate ML configs against Phase 5.3.2 validation benchmarks and freeze selections.

    Selection uses validation metrics only: lowest valid `wape` (tie-breaks: `mae`, `rmse`, `config_id`)
    with `prediction_coverage_pct >= min_coverage_pct`. Never reads December test files.
    """
    if pooled_val_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Build Phase 5.3.2 validation benchmark lookup if provided (read-only)
    base_lookup: dict[tuple[str, int, str], dict[str, Any]] = {}
    if baseline_val_selection_df is not None and not baseline_val_selection_df.empty:
        for r in baseline_val_selection_df.itertuples(index=False):
            key = (str(r.target_name), int(r.forecast_horizon), str(r.geography_level))
            # Match pooled full-validation-row individual metrics when available for strict apples-to-apples comparison
            indiv_wape = float(r.val_common_wape)
            indiv_mae = float(r.val_common_mae)
            indiv_rmse = float(r.val_common_rmse)
            if baseline_val_metrics_df is not None and not baseline_val_metrics_df.empty:
                m_row = baseline_val_metrics_df[
                    (baseline_val_metrics_df["target_name"] == r.target_name)
                    & (baseline_val_metrics_df["forecast_horizon"] == int(r.forecast_horizon))
                    & (baseline_val_metrics_df["geography_level"] == r.geography_level)
                    & (baseline_val_metrics_df["baseline_name"] == r.selected_baseline)
                ]
                if not m_row.empty:
                    indiv_wape = float(m_row["micro_wape"].iloc[0])
                    indiv_mae = float(m_row["micro_mae"].iloc[0])
                    indiv_rmse = float(m_row["micro_rmse"].iloc[0])
            base_lookup[key] = {
                "baseline_selected_model": str(r.selected_baseline),
                "baseline_val_wape": indiv_wape,
                "baseline_val_mae": indiv_mae,
                "baseline_val_rmse": indiv_rmse,
            }

    comp_rows: list[dict[str, Any]] = []
    sel_rows: list[dict[str, Any]] = []

    for (t_name, h, g_lvl), grp in pooled_val_df.groupby(
        ["target_name", "forecast_horizon", "geography_level"], sort=True
    ):
        valid = grp[(grp["wape"].notna()) & (grp["prediction_coverage_pct"] >= float(min_coverage_pct))].copy()
        if valid.empty:
            valid = grp[grp["wape"].notna()].copy()
        if valid.empty:
            valid = grp.copy()

        ranked = valid.sort_values(["wape", "mae", "rmse", "config_id"]).reset_index(drop=True)
        winner_id = str(ranked.iloc[0]["config_id"])
        rank_map = {str(r.config_id): idx + 1 for idx, r in enumerate(ranked.itertuples(index=False))}
        b_info = base_lookup.get((str(t_name), int(h), str(g_lvl)), {})

        for r in grp.itertuples(index=False):
            b_wape = b_info.get("baseline_val_wape", np.nan)
            b_mae = b_info.get("baseline_val_mae", np.nan)
            wape_delta = float(r.wape - b_wape) if pd.notna(r.wape) and pd.notna(b_wape) else np.nan
            mae_delta = float(r.mae - b_mae) if pd.notna(r.mae) and pd.notna(b_mae) else np.nan
            is_winner = str(r.config_id) == winner_id
            row = {
                "target_name": t_name,
                "forecast_horizon": int(h),
                "geography_level": g_lvl,
                "ml_rank_in_combo": rank_map.get(str(r.config_id), 999),
                "is_selected_ml_model": is_winner,
                "config_id": r.config_id,
                "model_family": r.model_family,
                "val_rows": int(r.val_rows),
                "prediction_coverage_pct": float(r.prediction_coverage_pct),
                "ml_val_wape": float(r.wape) if pd.notna(r.wape) else np.nan,
                "ml_val_mae": float(r.mae) if pd.notna(r.mae) else np.nan,
                "ml_val_rmse": float(r.rmse) if pd.notna(r.rmse) else np.nan,
                "ml_val_bias": float(r.bias) if pd.notna(r.bias) else np.nan,
                "ml_macro_geo_mae": float(r.macro_geo_mae) if pd.notna(r.macro_geo_mae) else np.nan,
                "baseline_selected_model": b_info.get("baseline_selected_model", "none"),
                "baseline_val_wape": b_wape,
                "baseline_val_mae": b_mae,
                "ml_vs_baseline_wape_delta_pp": wape_delta,
                "ml_vs_baseline_mae_delta": mae_delta,
                "beats_baseline_on_val_wape": bool(pd.notna(wape_delta) and wape_delta < 0.0),
                "total_fit_seconds": float(r.total_fit_seconds),
                "max_peak_traced_mb": float(r.max_peak_traced_mb),
                "params_json": r.params_json,
            }
            comp_rows.append(row)
            if is_winner:
                sel_rows.append(row)

    comp_df = pd.DataFrame(comp_rows).sort_values(
        ["target_name", "forecast_horizon", "geography_level", "ml_rank_in_combo", "config_id"]
    ).reset_index(drop=True)
    sel_df = pd.DataFrame(sel_rows).sort_values(
        ["target_name", "forecast_horizon", "geography_level"]
    ).reset_index(drop=True)
    return comp_df, sel_df


__all__ = [
    "compare_and_select_validation_models",
    "evaluate_prediction_slice",
    "summarize_pooled_validation_results",
]
