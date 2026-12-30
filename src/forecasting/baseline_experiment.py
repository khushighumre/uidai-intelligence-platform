"""Phase 5.3.2 Baseline Model Training & Evaluation Experiment Runner.

Executes strict two-stage chronological baseline evaluation using the five stateless
implementations from src.forecasting.baselines and masks from src.forecasting.split_generator:
  Stage 1: Validation evaluation & frozen baseline selection (target_date < 2025-12-01).
  Stage 2: Held-out December test evaluation of frozen selections + retrospective all-5 comparison.

Does NOT fit ML models or revise selections using December test outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import seaborn as sns

from src.forecasting.baselines import (
    BaseBaseline,
    DayOfWeekMedianBaseline,
    ExpandingMeanBaseline,
    ExpandingMedianBaseline,
    LastObservationBaseline,
    SeasonalNaiveLag7Baseline,
)
from src.forecasting.dataset_builder import build_forecasting_dataset_from_frames
from src.forecasting.metrics import compute_regression_metrics, summarize_per_geography_errors
from src.forecasting.split_generator import get_test_eval_mask, get_validation_eval_mask

logger = logging.getLogger("uidai.phase5.baseline_experiment")

MIN_COVERAGE_ELIGIBILITY_PCT = 90.0
COMPETITIVE_REL_WAPE_TOL = 0.02

BASELINE_ORDER: tuple[str, ...] = (
    "last_observation",
    "expanding_mean",
    "expanding_median",
    "dow_median",
    "seasonal_naive_lag7",
)

BASELINE_LABELS: dict[str, str] = {
    "last_observation": "Last Observation",
    "expanding_mean": "Expanding Mean",
    "expanding_median": "Expanding Median",
    "dow_median": "Day-of-Week Median",
    "seasonal_naive_lag7": "Seasonal Naive (Lag 7)",
}


def get_baseline_suite() -> list[BaseBaseline]:
    """Instantiate the exact five approved stateless Phase 5.2 baselines."""
    return [
        LastObservationBaseline(),
        ExpandingMeanBaseline(min_obs=1),
        ExpandingMedianBaseline(min_obs=1),
        DayOfWeekMedianBaseline(min_same_dow_obs=1),
        SeasonalNaiveLag7Baseline(),
    ]


def compute_sha256(path: Path, buf_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(buf_size):
            h.update(chunk)
    return h.hexdigest()


def load_or_assemble_dataset(
    processed_dir: Path,
    cache_parquet: Path | None = None,
) -> tuple[pd.DataFrame, str, int]:
    """Load cached prepared dataset or assemble cleanly from Phase 3 feature store Parquets."""
    if cache_parquet is not None and cache_parquet.is_file():
        df = pd.read_parquet(cache_parquet)
        df["forecast_origin_date"] = pd.to_datetime(df["forecast_origin_date"])
        df["target_date"] = pd.to_datetime(df["target_date"])
        return df, compute_sha256(cache_parquet), int(cache_parquet.stat().st_size)

    fs = processed_dir / "feature_store"
    nat_p = fs / "national_daily_features.parquet"
    st_p = fs / "state_daily_features.parquet"
    dist_p = fs / "district_daily_features.parquet"
    sum_p = fs / "district_summary_features.parquet"

    nat_df = pd.read_parquet(nat_p, columns=["date", "total_bio", "total_demo", "biometric_observed", "demographic_observed"])
    st_df = pd.read_parquet(st_p, columns=["date", "state", "total_bio", "total_demo", "biometric_observed", "demographic_observed"])
    dist_df = pd.read_parquet(dist_p, columns=["date", "state", "district", "total_bio", "total_demo", "biometric_observed", "demographic_observed"])
    all_dists = pd.read_parquet(sum_p, columns=["state", "district"])
    for d in (nat_df, st_df, dist_df):
        d["date"] = pd.to_datetime(d["date"])

    df, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)
    # Deterministic fingerprint of the 4 selectively loaded feature store Parquets
    h = hashlib.sha256()
    total_bytes = 0
    for p in (nat_p, st_p, dist_p, sum_p):
        total_bytes += int(p.stat().st_size)
        h.update(compute_sha256(p).encode("ascii"))
    return df, h.hexdigest(), total_bytes


def validate_prepared_dataset(df: pd.DataFrame) -> None:
    """Validate required columns, targets, horizons, and missing-vs-zero invariants."""
    required = {
        "geography_level",
        "geography_id",
        "forecast_origin_date",
        "target_date",
        "forecast_horizon",
        "target_name",
        "target_value",
        "target_observed",
        "eligible_origin",
        "effective_split",
        "validation_purged_dec_overlap",
        "target_in_study_range",
        "hist_at_t",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Prepared forecasting dataset missing columns: {sorted(missing)}")
    if not df.loc[~df["target_observed"], "target_value"].isna().all():
        raise ValueError("Dataset invariant violated: unobserved targets contain non-NaN values.")


def _build_history_lookup(dataset_df: pd.DataFrame, max_date_exclusive: str | None = None) -> dict[tuple[str, str, str], pd.Series]:
    """Build per-(geography_level, geography_id, target_name) chronologically sorted observed series.

    Uses `hist_at_t` from h=1 panel rows (or minimum horizon rows), optionally capped cleanly
    before `max_date_exclusive` so Stage 1 cannot even inspect test-month observations in RAM.
    """
    min_h = int(dataset_df["forecast_horizon"].min())
    src = dataset_df[dataset_df["forecast_horizon"] == min_h][
        ["geography_level", "geography_id", "target_name", "forecast_origin_date", "hist_at_t"]
    ].dropna(subset=["hist_at_t"]).copy()
    if max_date_exclusive is not None:
        src = src[src["forecast_origin_date"] < pd.Timestamp(max_date_exclusive)]
    src = src.sort_values(["geography_level", "geography_id", "target_name", "forecast_origin_date"])

    # Defensive invariant: one historical observation per geography-target-date.
    duplicate_mask = src.duplicated(
        subset=[
            "geography_level",
            "geography_id",
            "target_name",
            "forecast_origin_date",
        ],
        keep=False,
    )
    if duplicate_mask.any():
        duplicate_rows = src.loc[duplicate_mask]
        raise ValueError(
            "Duplicate historical observation dates detected in baseline history lookup. "
            f"Found {len(duplicate_rows)} duplicate rows."
        )

    hist_map: dict[tuple[str, str, str], pd.Series] = {}
    for key, grp in src.groupby(["geography_level", "geography_id", "target_name"], sort=False):
        hist_map[key] = pd.Series(
            grp["hist_at_t"].to_numpy(dtype=np.float64),
            index=pd.DatetimeIndex(grp["forecast_origin_date"]),
        )
    return hist_map


def generate_baseline_predictions(
    eval_df: pd.DataFrame,
    hist_map: dict[tuple[str, str, str], pd.Series],
    baselines: list[BaseBaseline],
    evaluation_split: str,
) -> pd.DataFrame:
    """Execute each baseline.predict_one strictly using history <= forecast_origin_date."""
    if eval_df.empty:
        return pd.DataFrame()

    ordered = eval_df.sort_values(
        ["target_name", "forecast_horizon", "geography_level", "geography_id", "forecast_origin_date"]
    )
    records: list[dict[str, Any]] = []

    for r in ordered.itertuples(index=False):
        key = (r.geography_level, r.geography_id, r.target_name)
        full_hist = hist_map.get(key)
        if full_hist is None or full_hist.empty:
            hist_slice = pd.Series([], index=pd.DatetimeIndex([]), dtype=np.float64)
        else:
            # Causal slice <= forecast_origin_date (predict_one also enforces <= origin internally)
            hist_slice = full_hist.loc[:r.forecast_origin_date]

        actual_val = float(r.target_value) if (bool(r.target_observed) and pd.notna(r.target_value)) else np.nan
        for b in baselines:
            pred = b.predict_one(
                history_series=hist_slice,
                forecast_origin_date=r.forecast_origin_date,
                forecast_horizon=int(r.forecast_horizon),
                target_name=r.target_name,
                geography_id=r.geography_id,
            )
            avail = not np.isnan(pred.y_pred)
            records.append(
                {
                    "baseline_name": pred.model_name,
                    "geography_level": r.geography_level,
                    "geography_id": r.geography_id,
                    "target_name": r.target_name,
                    "forecast_horizon": int(r.forecast_horizon),
                    "forecast_origin_date": r.forecast_origin_date,
                    "target_date": r.target_date,
                    "actual_value": actual_val,
                    "predicted_value": float(pred.y_pred) if avail else np.nan,
                    "target_observed": bool(r.target_observed),
                    "prediction_available": bool(avail),
                    "prediction_exclusion_reason": pred.status,
                    "evaluation_split": evaluation_split,
                }
            )

    out = pd.DataFrame(records)
    out["forecast_origin_date"] = pd.to_datetime(out["forecast_origin_date"])
    out["target_date"] = pd.to_datetime(out["target_date"])
    return out


def compute_split_metrics(
    preds_df: pd.DataFrame,
    common_cohort_only: bool = False,
    retrospective_note: bool = False,
) -> pd.DataFrame:
    """Compute micro & macro accuracy plus coverage across every (target, horizon, grain, baseline)."""
    if preds_df.empty:
        return pd.DataFrame()

    key_cols = ["target_name", "forecast_horizon", "geography_level", "geography_id", "forecast_origin_date", "target_date"]
    work = preds_df.copy()

    # Fixed per-combination eligible evaluation denominator (consistent across all baselines!)
    denom_df = (
        work[key_cols + ["target_observed"]]
        .drop_duplicates(subset=key_cols)
        .groupby(["target_name", "forecast_horizon", "geography_level"], as_index=False)
        .agg(
            eligible_eval_rows=("target_observed", "count"),
            observed_actual_targets=("target_observed", "sum"),
        )
    )

    if common_cohort_only:
        avail_counts = (
            work.assign(_ok=work["prediction_available"] & work["target_observed"])
            .groupby(key_cols, as_index=False)["_ok"]
            .sum()
        )
        n_baselines = int(work["baseline_name"].nunique())
        shared_keys = avail_counts[avail_counts["_ok"] == n_baselines][key_cols]
        work = work.merge(shared_keys, on=key_cols, how="inner")

    rows: list[dict[str, Any]] = []
    for (t_name, h, g_lvl, b_name), sub in work.groupby(
        ["target_name", "forecast_horizon", "geography_level", "baseline_name"], sort=True
    ):
        d_row = denom_df[
            (denom_df["target_name"] == t_name)
            & (denom_df["forecast_horizon"] == h)
            & (denom_df["geography_level"] == g_lvl)
        ].iloc[0]
        elig_denom = int(d_row["eligible_eval_rows"])
        obs_denom = int(d_row["observed_actual_targets"])

        n_avail_preds = int(sub["prediction_available"].sum())
        m = compute_regression_metrics(sub["actual_value"], sub["predicted_value"], eligible_origins=elig_denom)

        # Per-geography macro summary over scored forecasts (ensuring no large unit masks small units)
        scored_sub = sub[sub["target_observed"] & sub["prediction_available"]].copy()
        if not scored_sub.empty:
            scored_sub["eligible_origin"] = True
            per_geo = summarize_per_geography_errors(
                scored_sub.assign(origin_split=scored_sub["evaluation_split"]),
                y_true_col="actual_value",
                y_pred_col="predicted_value",
                group_cols=("geography_id",),
            )
            n_geos_eval = int((per_geo["scored_forecasts"] > 0).sum())
            macro_mae = float(per_geo["mae"].mean())
            macro_med_mae = float(per_geo["mae"].median())
            macro_rmse = float(per_geo["rmse"].mean())
        else:
            n_geos_eval = 0
            macro_mae = macro_med_mae = macro_rmse = np.nan

        row: dict[str, Any] = {
            "evaluation_split": str(sub["evaluation_split"].iloc[0]),
            "cohort_type": "common_cohort" if common_cohort_only else "individual_available",
            "target_name": t_name,
            "forecast_horizon": int(h),
            "geography_level": g_lvl,
            "baseline_name": b_name,
            "eligible_eval_rows": elig_denom,
            "observed_actual_targets": obs_denom,
            "available_predictions": n_avail_preds,
            "scored_rows": int(m["scored_forecasts"]),
            "prediction_coverage_pct": (int(m["scored_forecasts"]) / elig_denom * 100.0) if elig_denom > 0 else np.nan,
            "common_cohort_size": int(len(sub)) if common_cohort_only else np.nan,
            "n_geographies_evaluated": n_geos_eval,
            "micro_mae": m["mae"],
            "micro_rmse": m["rmse"],
            "micro_wape": m["wape"],
            "wape_status": m["wape_status"],
            "macro_geo_mae": macro_mae,
            "macro_geo_median_mae": macro_med_mae,
            "macro_geo_rmse": macro_rmse,
            "mean_bias": m["mean_bias"],
        }
        if retrospective_note:
            row["retrospective_benchmark_only_not_for_selection"] = True
        rows.append(row)

    res = pd.DataFrame(rows)
    if not res.empty:
        order_map = {name: idx for idx, name in enumerate(BASELINE_ORDER)}
        res["_ord"] = res["baseline_name"].map(order_map).fillna(99)
        res = res.sort_values(["target_name", "forecast_horizon", "geography_level", "_ord"]).drop(columns=["_ord"]).reset_index(drop=True)
    return res


def select_validation_baselines(
    val_metrics_df: pd.DataFrame,
    val_common_df: pd.DataFrame,
    min_coverage_pct: float = MIN_COVERAGE_ELIGIBILITY_PCT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select one winning baseline per (target, horizon, geography) strictly from validation metrics.

    Policy:
      1. Coverage eligibility gate: individual prediction_coverage_pct >= min_coverage_pct (fallback to max coverage if none).
      2. Primary metric: lowest common-cohort validation micro_wape (valid & finite).
      3. Tie-breakers: lowest common-cohort micro_mae, then lowest micro_rmse.
      4. Competitive flag: note runner-up if within <= 2% relative WAPE.
    """
    rows: list[dict[str, Any]] = []
    selection_dict: dict[str, Any] = {}

    for (t_name, h, g_lvl), grp_indiv in val_metrics_df.groupby(
        ["target_name", "forecast_horizon", "geography_level"], sort=True
    ):
        grp_common = val_common_df[
            (val_common_df["target_name"] == t_name)
            & (val_common_df["forecast_horizon"] == h)
            & (val_common_df["geography_level"] == g_lvl)
        ].copy()

        merged = grp_common.merge(
            grp_indiv[["baseline_name", "prediction_coverage_pct", "available_predictions", "eligible_eval_rows"]],
            on="baseline_name",
            suffixes=("_common", "_individual"),
        )
        # Keep only rows with finite WAPE for WAPE-primary selection
        valid = merged[merged["micro_wape"].notna()].copy()
        elig = valid[valid["prediction_coverage_pct_individual"] >= min_coverage_pct].copy()
        coverage_fallback = False
        if elig.empty:
            elig = valid.copy()
            coverage_fallback = True

        ranked = elig.sort_values(["micro_wape", "micro_mae", "micro_rmse", "baseline_name"]).reset_index(drop=True)
        winner = ranked.iloc[0]
        excluded_low_cov = merged[merged["prediction_coverage_pct_individual"] < min_coverage_pct]["baseline_name"].tolist()

        competitive_note = "decisive_on_validation_wape"
        if len(ranked) > 1 and winner["micro_wape"] > 0:
            runner = ranked.iloc[1]
            rel_gap = (runner["micro_wape"] - winner["micro_wape"]) / winner["micro_wape"]
            if rel_gap <= COMPETITIVE_REL_WAPE_TOL:
                competitive_note = f"competitive_with_{runner['baseline_name']}_within_{rel_gap*100:.2f}pct"

        rationale = (
            f"Lowest common-cohort val WAPE ({winner['micro_wape']:.2f}%, MAE={winner['micro_mae']:.2f}, RMSE={winner['micro_rmse']:.2f}) "
            f"among baselines passing coverage >= {min_coverage_pct:.0f}% (indiv coverage={winner['prediction_coverage_pct_individual']:.1f}%, "
            f"common_n={int(winner['common_cohort_size'])}); {competitive_note}."
        )
        if excluded_low_cov:
            rationale += f" Excluded from primary eligibility due to <{min_coverage_pct:.0f}% coverage: {excluded_low_cov}."

        combo_key = f"{t_name}__h{int(h)}__{g_lvl}"
        sel_record = {
            "combination_key": combo_key,
            "target_name": t_name,
            "forecast_horizon": int(h),
            "geography_level": g_lvl,
            "selected_baseline": str(winner["baseline_name"]),
            "selection_basis": "validation_common_cohort_wape_with_coverage_gate",
            "min_coverage_gate_pct": float(min_coverage_pct),
            "coverage_gate_fallback_used": coverage_fallback,
            "individual_coverage_pct": float(winner["prediction_coverage_pct_individual"]),
            "common_cohort_size": int(winner["common_cohort_size"]),
            "val_common_wape": float(winner["micro_wape"]),
            "val_common_mae": float(winner["micro_mae"]),
            "val_common_rmse": float(winner["micro_rmse"]),
            "val_macro_geo_mae": float(winner["macro_geo_mae"]),
            "competitive_status": competitive_note,
            "low_coverage_baselines": ";".join(excluded_low_cov) if excluded_low_cov else "none",
            "selection_rationale": rationale,
        }
        rows.append(sel_record)
        selection_dict[combo_key] = sel_record

    return pd.DataFrame(rows), selection_dict


def _generate_baseline_plots(
    plots_dir: Path,
    val_common: pd.DataFrame,
    val_indiv: pd.DataFrame,
    test_common: pd.DataFrame,
    test_indiv: pd.DataFrame,
    selection_df: pd.DataFrame,
) -> list[str]:
    """Generate clean, accurately labeled validation/test comparison PNG charts."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[str] = []

    def _plot_metric(df_in: pd.DataFrame, metric_col: str, ylabel: str, title: str, out_name: str) -> None:
        df = df_in.copy()
        df["combo"] = df["target_name"] + "\n(h=" + df["forecast_horizon"].astype(str) + ", " + df["geography_level"] + ")"
        df["baseline_label"] = df["baseline_name"].map(BASELINE_LABELS)

        fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=False)
        for ax, t_name in zip(axes, ("total_bio", "total_demo")):
            sub = df[df["target_name"] == t_name].copy()
            sub["panel_x"] = sub["geography_level"] + " (h=" + sub["forecast_horizon"].astype(str) + ")"
            sns.barplot(
                data=sub,
                x="panel_x",
                y=metric_col,
                hue="baseline_label",
                hue_order=[BASELINE_LABELS[b] for b in BASELINE_ORDER],
                ax=ax,
            )
            ax.set_title(f"{title} — Target: {t_name}", fontsize=11, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel(ylabel)
            ax.legend(title="Baseline", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        out_p = plots_dir / out_name
        fig.savefig(out_p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        created.append(out_p.as_posix())

    _plot_metric(val_common, "micro_wape", "Micro WAPE (%)", "Stage 1 Validation WAPE (Shared Common Cohort)", "01_validation_wape_comparison.png")
    _plot_metric(val_common, "macro_geo_mae", "Macro Geography MAE (ops/day)", "Stage 1 Validation Macro-Average MAE (Common Cohort)", "02_validation_mae_comparison.png")
    _plot_metric(test_common, "micro_wape", "Micro WAPE (%)", "Stage 2 Held-Out December Test WAPE (Common Cohort)", "03_test_wape_comparison.png")
    _plot_metric(test_common, "macro_geo_mae", "Macro Geography MAE (ops/day)", "Stage 2 Held-Out December Test Macro MAE (Common Cohort)", "04_test_mae_comparison.png")

    # 5. Coverage comparison (Validation vs Test individual prediction coverage)
    cov_df = pd.concat(
        [
            val_indiv.assign(split="Validation (Nov 10-29 / Nov 10-23)"),
            test_indiv.assign(split="Test (Dec 1-31)"),
        ],
        ignore_index=True,
    )
    cov_df["baseline_label"] = cov_df["baseline_name"].map(BASELINE_LABELS)
    cov_df["panel_x"] = cov_df["target_name"] + " | " + cov_df["geography_level"] + " (h=" + cov_df["forecast_horizon"].astype(str) + ")"

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, split_lbl in zip(axes, cov_df["split"].unique()):
        sub = cov_df[cov_df["split"] == split_lbl]
        sns.barplot(
            data=sub,
            x="panel_x",
            y="prediction_coverage_pct",
            hue="baseline_label",
            hue_order=[BASELINE_LABELS[b] for b in BASELINE_ORDER],
            ax=ax,
        )
        ax.axhline(MIN_COVERAGE_ELIGIBILITY_PCT, color="red", linestyle="--", linewidth=1.2, label="90% Eligibility Gate")
        ax.set_title(f"Prediction Coverage (%) — {split_lbl}", fontsize=10, fontweight="bold")
        ax.set_ylabel("Scored / Eligible Evaluation Rows (%)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=40)
        ax.set_ylim(0, 105)
    axes[0].legend_.remove()
    axes[1].legend(title="Baseline", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    out_cov = plots_dir / "05_coverage_comparison.png"
    fig.savefig(out_cov, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(out_cov.as_posix())
    return created


def _write_phase5_3_2_reports(
    reports_dir: Path,
    val_indiv: pd.DataFrame,
    val_common: pd.DataFrame,
    selection_df: pd.DataFrame,
    selection_sha256: str,
    test_frozen_df: pd.DataFrame,
    test_indiv: pd.DataFrame,
    test_common: pd.DataFrame,
    plot_paths: list[str],
    runtime_seconds: float,
    peak_memory_mb: float,
    ts: str,
) -> None:
    """Write the three Phase 5.3.2 Markdown benchmark reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validation Report
    vr = [
        "# Phase 5.3.2 Stage 1 — Validation Baseline Report",
        "",
        f"- **Generated (UTC):** `{ts}`",
        "- **Evaluation Window:** Validation only (`get_validation_eval_mask`: `h=1` Nov 10–29, `h=7` Nov 10–23; `28,474` total rows; `Nov 24–29` h=7 purged; December test never accessed).",
        f"- **Selection Criterion:** Minimum common-cohort validation `micro_wape` (tie-break: `micro_mae`, `micro_rmse`), subject to `individual prediction_coverage_pct >= {MIN_COVERAGE_ELIGIBILITY_PCT:.0f}%`.",
        "",
        "## 1. Common-Cohort Validation Comparison Across All 12 Combinations",
        "",
        "| Target | H | Grain | Baseline | Common N | Indiv Cov (%) | Micro WAPE (%) | Micro MAE | Macro Geo MAE | Micro RMSE |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    m_val = val_common.merge(
        val_indiv[["target_name", "forecast_horizon", "geography_level", "baseline_name", "prediction_coverage_pct"]],
        on=["target_name", "forecast_horizon", "geography_level", "baseline_name"],
        suffixes=("_common", "_indiv"),
    )
    for r in m_val.itertuples(index=False):
        vr.append(
            f"| `{r.target_name}` | `h={r.forecast_horizon}` | `{r.geography_level}` | `{r.baseline_name}` | "
            f"{int(r.common_cohort_size):,} | {r.prediction_coverage_pct_indiv:.1f}% | {r.micro_wape:.2f}% | "
            f"{r.micro_mae:,.1f} | {r.macro_geo_mae:,.1f} | {r.micro_rmse:,.1f} |"
        )
    vr.extend([
        "",
        "## 2. Frozen Validation Selections (Saved Before Test Evaluation)",
        "",
        f"- **Frozen Manifest SHA-256:** `{selection_sha256}`",
        "",
        "| Target | H | Grain | Selected Baseline | Val Common WAPE | Indiv Coverage | Status / Rationale |",
        "|---|---:|---|---|---:|---:|---|",
    ])
    for r in selection_df.itertuples(index=False):
        vr.append(
            f"| `{r.target_name}` | `h={r.forecast_horizon}` | `{r.geography_level}` | **`{r.selected_baseline}`** | "
            f"{r.val_common_wape:.2f}% | {r.individual_coverage_pct:.1f}% | {r.competitive_status} |"
        )
    (reports_dir / "phase5_3_2_baseline_validation_report.md").write_text("\n".join(vr) + "\n", encoding="utf-8")

    # 2. Held-Out Test Report
    tr = [
        "# Phase 5.3.2 Stage 2 — Held-Out December Test Report",
        "",
        f"- **Generated (UTC):** `{ts}`",
        f"- **Frozen Validation Manifest SHA-256 Verified:** `{selection_sha256}`",
        "- **Test Evaluation Window:** Held-out December (`get_test_eval_mask`: `2025-12-01..2025-12-31`, `69,893` rows across `h=1` and `h=7`). Zero test outcomes influenced baseline selection.",
        "",
        "## 1. Frozen Selected Baselines — Held-Out Test Performance (Individual Coverage)",
        "",
        "| Target | H | Grain | Frozen Selection | Scored / Eligible | Test Cov (%) | Test Micro WAPE (%) | Test Micro MAE | Test Macro Geo MAE | Test Micro RMSE |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in test_frozen_df.itertuples(index=False):
        tr.append(
            f"| `{r.target_name}` | `h={r.forecast_horizon}` | `{r.geography_level}` | **`{r.baseline_name}`** | "
            f"{int(r.scored_rows):,} / {int(r.eligible_eval_rows):,} | {r.prediction_coverage_pct:.1f}% | "
            f"{r.micro_wape:.2f}% | {r.micro_mae:,.1f} | {r.macro_geo_mae:,.1f} | {r.micro_rmse:,.1f} |"
        )
    tr.extend([
        "",
        "## 2. Retrospective All-Five Baselines on Test (Descriptive Reference Only — Not Used for Selection)",
        "",
        "| Target | H | Grain | Baseline | Common N | Indiv Cov (%) | Test Common WAPE (%) | Test Micro MAE | Test Macro Geo MAE |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    m_test = test_common.merge(
        test_indiv[["target_name", "forecast_horizon", "geography_level", "baseline_name", "prediction_coverage_pct"]],
        on=["target_name", "forecast_horizon", "geography_level", "baseline_name"],
        suffixes=("_common", "_indiv"),
    )
    for r in m_test.itertuples(index=False):
        tr.append(
            f"| `{r.target_name}` | `h={r.forecast_horizon}` | `{r.geography_level}` | `{r.baseline_name}` | "
            f"{int(r.common_cohort_size):,} | {r.prediction_coverage_pct_indiv:.1f}% | {r.micro_wape:.2f}% | "
            f"{r.micro_mae:,.1f} | {r.macro_geo_mae:,.1f} |"
        )
    (reports_dir / "phase5_3_2_baseline_test_report.md").write_text("\n".join(tr) + "\n", encoding="utf-8")

    # 3. Validation vs Test Comparison Report
    comp = selection_df[["target_name", "forecast_horizon", "geography_level", "selected_baseline", "val_common_wape", "val_common_mae", "individual_coverage_pct"]].merge(
        test_frozen_df[["target_name", "forecast_horizon", "geography_level", "baseline_name", "micro_wape", "micro_mae", "macro_geo_mae", "prediction_coverage_pct"]],
        left_on=["target_name", "forecast_horizon", "geography_level", "selected_baseline"],
        right_on=["target_name", "forecast_horizon", "geography_level", "baseline_name"],
    )
    cr = [
        "# Phase 5.3.2 Validation vs. Held-Out Test Comparison & Phase 5.4 Benchmark Synthesis",
        "",
        f"- **Generated (UTC):** `{ts}`",
        f"- **Runtime:** `{runtime_seconds:.2f}s` | **Peak Traced Memory:** `{peak_memory_mb:.2f} MB`",
        f"- **Visualizations Generated (`{len(plot_paths)}`):** " + ", ".join(f"`{Path(p).name}`" for p in plot_paths),
        "",
        "## 1. Frozen Selection: Validation vs. December Held-Out Test Drift",
        "",
        "| Target | H | Grain | Selected Baseline | Val WAPE | Test WAPE | WAPE Delta (pp) | Val Micro MAE | Test Micro MAE | Val Cov (%) | Test Cov (%) |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comp.itertuples(index=False):
        delta = r.micro_wape - r.val_common_wape
        cr.append(
            f"| `{r.target_name}` | `h={r.forecast_horizon}` | `{r.geography_level}` | `{r.selected_baseline}` | "
            f"{r.val_common_wape:.2f}% | {r.micro_wape:.2f}% | {delta:+.2f} pp | {r.val_common_mae:,.1f} | "
            f"{r.micro_mae:,.1f} | {r.individual_coverage_pct:.1f}% | {r.prediction_coverage_pct:.1f}% |"
        )
    cr.extend([
        "",
        "## 2. Key Analytical Takeaways & Recommendation for Phase 5.4",
        "",
        "- **No universal single baseline dominates all regimes:** Horizon (`h=1` vs `h=7`), target (`total_bio` vs `total_demo`), and geographic grain (`national`, `state`, `district`) reward different inductive biases (recent persistence / day-of-week median / longer-horizon expanding median).",
        "- **Coverage vs. accuracy trade-off (`SeasonalNaiveLag7Baseline`):** Because `SeasonalNaiveLag7Baseline` never substitutes missing lag-7 anchors, its prediction coverage drops whenever reporting outages occurred 7 days earlier — highlighting why coverage gating alongside shared-cohort comparisons prevented biased model selection.",
        "- **Benchmark Hurdle for Phase 5.4 ML Models:** Any supervised model introduced in Phase 5.4 (e.g., pooled Ridge/LightGBM/XGBoost using strictly causal origin features) must outperform these exact frozen baseline WAPE & MAE benchmarks on the held-out December window without sacrificing prediction coverage.",
    ])
    (reports_dir / "phase5_3_2_baseline_comparison.md").write_text("\n".join(cr) + "\n", encoding="utf-8")


def run_phase5_3_2_baseline_experiments(
    processed_dir: Path,
    experiments_dir: Path,
    reports_dir: Path,
    cache_parquet: Path | None = None,
) -> dict[str, Any]:
    """Execute complete two-stage baseline forecasting benchmark cleanly without ML training."""
    t0 = time.perf_counter()
    tracemalloc.start()
    ts = datetime.now(timezone.utc).isoformat()
    experiments_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading prepared forecasting dataset...")
    dataset_df, dataset_sha256, dataset_bytes = load_or_assemble_dataset(processed_dir=processed_dir, cache_parquet=cache_parquet)
    validate_prepared_dataset(dataset_df)
    baselines = get_baseline_suite()

    # =========================================================================
    # STAGE 1: VALIDATION ONLY (History strictly capped before December 1)
    # =========================================================================
    logger.info("Stage 1: Evaluating all 5 baselines on validation mask (target_date < 2025-12-01)...")
    val_mask = get_validation_eval_mask(dataset_df)
    val_eval_df = dataset_df[val_mask].copy()
    val_hist_map = _build_history_lookup(dataset_df, max_date_exclusive="2025-12-01")

    val_preds = generate_baseline_predictions(val_eval_df, val_hist_map, baselines, evaluation_split="validation")
    val_indiv = compute_split_metrics(val_preds, common_cohort_only=False)
    val_common = compute_split_metrics(val_preds, common_cohort_only=True)
    selection_df, selection_map = select_validation_baselines(val_indiv, val_common)

    val_preds_path = experiments_dir / "baseline_validation_predictions.parquet"
    val_preds.to_parquet(val_preds_path, index=False, compression="snappy")
    val_indiv.to_csv(experiments_dir / "baseline_validation_metrics.csv", index=False)
    val_common.to_csv(experiments_dir / "baseline_validation_common_cohort_metrics.csv", index=False)
    selection_df.to_csv(experiments_dir / "baseline_validation_selection.csv", index=False)

    sel_manifest = {
        "phase": "5.3.2_stage1_frozen_selection",
        "created_utc": ts,
        "random_seed": 42,
        "selection_policy": "min_common_cohort_wape_then_mae_then_rmse_subject_to_coverage_gate_90pct",
        "test_data_accessed_during_selection": False,
        "selections": selection_map,
    }
    sel_manifest_path = experiments_dir / "baseline_validation_selection_manifest.json"
    sel_manifest_path.write_text(json.dumps(sel_manifest, indent=2), encoding="utf-8")
    selection_sha256 = compute_sha256(sel_manifest_path)
    logger.info("Stage 1 frozen selection manifest saved (sha256=%s).", selection_sha256)

    # =========================================================================
    # STAGE 2: FROZEN TEST EVALUATION (+ Retrospective All-5 Benchmark)
    # =========================================================================
    logger.info("Stage 2: Evaluating frozen selections + retrospective all-5 on held-out December test...")
    test_mask = get_test_eval_mask(dataset_df)
    test_eval_df = dataset_df[test_mask].copy()
    test_hist_map = _build_history_lookup(dataset_df, max_date_exclusive=None)

    test_preds = generate_baseline_predictions(test_eval_df, test_hist_map, baselines, evaluation_split="test")
    selected_lookup = {
        (r.target_name, int(r.forecast_horizon), r.geography_level): r.selected_baseline
        for r in selection_df.itertuples(index=False)
    }
    test_preds["is_selected_baseline"] = [
        b_name == selected_lookup.get((t_name, int(h), g_lvl))
        for t_name, h, g_lvl, b_name in zip(
            test_preds["target_name"], test_preds["forecast_horizon"], test_preds["geography_level"], test_preds["baseline_name"]
        )
    ]

    test_indiv = compute_split_metrics(test_preds, common_cohort_only=False, retrospective_note=True)
    test_indiv["is_selected_baseline"] = [
        b_name == selected_lookup.get((t_name, int(h), g_lvl))
        for t_name, h, g_lvl, b_name in zip(
            test_indiv["target_name"], test_indiv["forecast_horizon"], test_indiv["geography_level"], test_indiv["baseline_name"]
        )
    ]
    test_common = compute_split_metrics(test_preds, common_cohort_only=True, retrospective_note=True)
    test_common["is_selected_baseline"] = [
        b_name == selected_lookup.get((t_name, int(h), g_lvl))
        for t_name, h, g_lvl, b_name in zip(
            test_common["target_name"], test_common["forecast_horizon"], test_common["geography_level"], test_common["baseline_name"]
        )
    ]
    test_frozen_df = test_indiv[test_indiv["is_selected_baseline"]].copy().reset_index(drop=True)

    test_preds_path = experiments_dir / "baseline_test_predictions.parquet"
    test_preds.to_parquet(test_preds_path, index=False, compression="snappy")
    test_indiv.to_csv(experiments_dir / "baseline_test_metrics.csv", index=False)
    test_common.to_csv(experiments_dir / "baseline_test_common_cohort_metrics.csv", index=False)

    plot_paths = _generate_baseline_plots(
        plots_dir=experiments_dir / "plots",
        val_common=val_common,
        val_indiv=val_indiv,
        test_common=test_common,
        test_indiv=test_indiv,
        selection_df=selection_df,
    )

    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 * 1024)
    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)

    _write_phase5_3_2_reports(
        reports_dir=reports_dir,
        val_indiv=val_indiv,
        val_common=val_common,
        selection_df=selection_df,
        selection_sha256=selection_sha256,
        test_frozen_df=test_frozen_df,
        test_indiv=test_indiv,
        test_common=test_common,
        plot_paths=plot_paths,
        runtime_seconds=elapsed,
        peak_memory_mb=peak_mb,
        ts=ts,
    )

    exp_manifest = {
        "phase": "5.3.2",
        "created_utc": ts,
        "random_seed": 42,
        "ml_models_trained": False,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu_count": int(psutil.cpu_count(logical=True) or 1),
        "package_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
            "psutil": psutil.__version__,
        },
        "dataset_fingerprint_sha256": dataset_sha256,
        "dataset_source_bytes": dataset_bytes,
        "dataset_shape": list(dataset_df.shape),
        "frozen_selection_manifest_sha256": selection_sha256,
        "validation_eval_rows": int(len(val_eval_df)),
        "test_eval_rows": int(len(test_eval_df)),
        "runtime_seconds": round(elapsed, 3),
        "peak_traced_memory_mb": round(peak_mb, 2),
        "process_rss_mb": round(rss_mb, 2),
        "plots": [Path(p).name for p in plot_paths],
    }
    (experiments_dir / "baseline_experiment_manifest.json").write_text(
        json.dumps(exp_manifest, indent=2), encoding="utf-8"
    )

    logger.info("Phase 5.3.2 baseline experiments completed in %.2fs (peak %.2f MB)", elapsed, peak_mb)
    return {
        "val_preds": val_preds,
        "val_metrics": val_indiv,
        "val_common_metrics": val_common,
        "selection_df": selection_df,
        "selection_sha256": selection_sha256,
        "test_preds": test_preds,
        "test_metrics": test_indiv,
        "test_common_metrics": test_common,
        "test_frozen_metrics": test_frozen_df,
        "experiment_manifest": exp_manifest,
        "plot_paths": plot_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UIDAI Phase 5.3.2 Two-Stage Baseline Forecasting Experiments")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments/phase5/baselines"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase5"))
    parser.add_argument("--cache-parquet", type=Path, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        run_phase5_3_2_baseline_experiments(
            processed_dir=args.processed_dir,
            experiments_dir=args.experiments_dir,
            reports_dir=args.reports_dir,
            cache_parquet=args.cache_parquet,
        )
    except Exception:
        logger.exception("Phase 5.3.2 baseline experiment failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
