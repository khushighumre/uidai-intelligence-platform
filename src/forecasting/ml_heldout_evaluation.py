"""Phase 5.4.2 Batch 3 — Held-Out December 2025 Evaluation & Final Baseline Comparison.

Evaluates the frozen Batch 2 ML validation selections (persisted in
`experiments/phase5/ml/ml_validation_selection_manifest.json` and `artifacts/`)
strictly out-of-sample on the untouched December 2025 held-out test window
without retraining, tuning, modifying Batch 2 artifacts, or modifying Phase 5.3.2 baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn

from src.forecasting.metrics import compute_regression_metrics, summarize_per_geography_errors
from src.forecasting.ml_features import (
    ML_ALL_PREDICTOR_COLUMNS,
    build_ml_feature_dataframe,
    split_ml_features_target_meta,
)
from src.forecasting.ml_preprocessing import validate_predictor_matrix_schema
from src.forecasting.run_ml_experiments import APPROVED_COMBINATIONS, load_prepared_forecasting_source
from src.forecasting.split_generator import TEST_END, TEST_START, get_test_eval_mask

logger = logging.getLogger("uidai.phase5.ml_heldout")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_frozen_artifact(
    selection_entry: dict[str, Any],
    *,
    artifacts_dir: Path,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Select the latest frozen validation cutoff artifact, verify SHA-256 & metadata, and load pipeline."""
    cutoff_list = selection_entry.get("cutoff_artifacts", [])
    if not cutoff_list:
        raise ValueError(f"No cutoff_artifacts listed for selection entry: {selection_entry}")

    # Deterministic latest frozen pre-December cutoff (2025-11-23 for h=1, 2025-11-16 for h=7)
    latest_ref = max(cutoff_list, key=lambda x: str(x["validation_cutoff"]))
    art_name = str(latest_ref["artifact_filename"])
    model_path = artifacts_dir / art_name
    meta_path = artifacts_dir / f"{model_path.stem}.metadata.json"

    if not model_path.is_file():
        raise FileNotFoundError(f"Frozen ML artifact missing: {model_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Frozen ML metadata missing: {meta_path}")

    actual_sha = _sha256_file(model_path)
    expected_sha = str(latest_ref["artifact_sha256"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for frozen artifact {art_name}: expected={expected_sha}, actual={actual_sha}"
        )
    if actual_sha != str(meta.get("artifact_sha256")):
        raise ValueError(
            f"SHA-256 mismatch between {art_name} and its metadata file {meta_path.name}."
        )
    if meta.get("december_test_accessed") is not False:
        raise ValueError(f"Artifact metadata {meta_path.name} does not guarantee december_test_accessed == False.")
    if tuple(meta.get("predictor_columns", ())) != tuple(ML_ALL_PREDICTOR_COLUMNS):
        raise ValueError(f"Predictor schema mismatch inside {meta_path.name}.")

    pipeline = joblib.load(model_path)
    return pipeline, latest_ref, meta


def compute_heldout_metrics(
    actual_values: pd.Series | np.ndarray,
    predicted_values: pd.Series | np.ndarray,
    target_observed: pd.Series | np.ndarray,
    *,
    eligible_eval_rows: int | None = None,
) -> dict[str, Any]:
    """Compute MAE, RMSE, WAPE, Bias, and coverage strictly on observed targets (zero-denom guarded)."""
    obs_mask = pd.Series(target_observed).eq(True).to_numpy(dtype=bool)
    y_true = pd.to_numeric(pd.Series(actual_values), errors="coerce").where(obs_mask, other=np.nan)
    y_pred = pd.to_numeric(pd.Series(predicted_values), errors="coerce")

    n_elig = int(eligible_eval_rows) if eligible_eval_rows is not None else int(len(y_true))
    m = compute_regression_metrics(y_true=y_true, y_pred=y_pred, eligible_origins=n_elig)
    return {
        "eligible_eval_rows": n_elig,
        "observed_targets": int(m["scorable_targets"]),
        "scored_rows": int(m["scored_forecasts"]),
        "prediction_coverage_pct": float(m["forecast_coverage_rate_pct"]) if pd.notna(m["forecast_coverage_rate_pct"]) else np.nan,
        "mae": float(m["mae"]) if pd.notna(m["mae"]) else np.nan,
        "rmse": float(m["rmse"]) if pd.notna(m["rmse"]) else np.nan,
        "wape": float(m["wape"]) if pd.notna(m["wape"]) else np.nan,
        "wape_status": str(m["wape_status"]),
        "bias": float(m["mean_bias"]) if pd.notna(m["mean_bias"]) else np.nan,
    }


def build_geography_error_analysis(
    aligned_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-geography error metrics, error shares, and state concentration diagnostics."""
    if aligned_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    grp_cols = ["geography_level", "target_name", "forecast_horizon"]
    for (g_lvl, t_name, h), sub in aligned_df.groupby(grp_cols, sort=True):
        work = sub[sub["target_observed"].eq(True)].copy()
        work["ml_abs_err"] = np.abs(work["ml_predicted"] - work["actual_value"])
        work["ml_err"] = work["ml_predicted"] - work["actual_value"]
        work["ml_sq_err"] = work["ml_err"] ** 2
        work["base_abs_err"] = np.abs(work["baseline_predicted"] - work["actual_value"])
        work["base_sq_err"] = (work["baseline_predicted"] - work["actual_value"]) ** 2

        total_combo_abs_err = float(work["ml_abs_err"].sum())
        total_combo_actual = float(work["actual_value"].sum())

        if g_lvl == "district":
            work["parent_state"] = work["geography_id"].astype(str).str.split(" | ", n=1, regex=False).str[0]
        else:
            work["parent_state"] = work["geography_id"].astype(str)

        geo_agg = (
            work.groupby(["geography_id", "parent_state"], as_index=False)
            .agg(
                scored_rows=("actual_value", "count"),
                actual_sum=("actual_value", "sum"),
                ml_pred_sum=("ml_predicted", "sum"),
                baseline_pred_sum=("baseline_predicted", "sum"),
                ml_abs_err_sum=("ml_abs_err", "sum"),
                ml_sq_err_sum=("ml_sq_err", "sum"),
                ml_err_sum=("ml_err", "sum"),
                base_abs_err_sum=("base_abs_err", "sum"),
                base_sq_err_sum=("base_sq_err", "sum"),
            )
        )
        geo_agg["ml_mae"] = geo_agg["ml_abs_err_sum"] / geo_agg["scored_rows"]
        geo_agg["ml_rmse"] = np.sqrt(geo_agg["ml_sq_err_sum"] / geo_agg["scored_rows"])
        geo_agg["ml_bias"] = geo_agg["ml_err_sum"] / geo_agg["scored_rows"]
        geo_agg["ml_wape"] = np.where(
            geo_agg["actual_sum"] > 0.0,
            geo_agg["ml_abs_err_sum"] / geo_agg["actual_sum"] * 100.0,
            np.nan,
        )
        geo_agg["baseline_mae"] = geo_agg["base_abs_err_sum"] / geo_agg["scored_rows"]
        geo_agg["baseline_wape"] = np.where(
            geo_agg["actual_sum"] > 0.0,
            geo_agg["base_abs_err_sum"] / geo_agg["actual_sum"] * 100.0,
            np.nan,
        )
        geo_agg["ml_vs_baseline_wape_delta_pp"] = geo_agg["ml_wape"] - geo_agg["baseline_wape"]
        geo_agg["share_of_combo_actual_pct"] = (
            geo_agg["actual_sum"] / total_combo_actual * 100.0 if total_combo_actual > 0.0 else np.nan
        )
        geo_agg["share_of_combo_ml_abs_error_pct"] = (
            geo_agg["ml_abs_err_sum"] / total_combo_abs_err * 100.0 if total_combo_abs_err > 0.0 else np.nan
        )
        geo_agg["geography_level"] = g_lvl
        geo_agg["target_name"] = t_name
        geo_agg["forecast_horizon"] = int(h)
        geo_agg["ml_config_id"] = str(sub["ml_config_id"].iloc[0])
        geo_agg["baseline_name"] = str(sub["baseline_name"].iloc[0])
        geo_agg = geo_agg.sort_values(["ml_abs_err_sum", "geography_id"], ascending=[False, True])
        geo_agg["error_volume_rank"] = np.arange(1, len(geo_agg) + 1)

        rows.append(geo_agg)

    out = pd.concat(rows, ignore_index=True)
    col_order = [
        "geography_level",
        "target_name",
        "forecast_horizon",
        "ml_config_id",
        "baseline_name",
        "error_volume_rank",
        "geography_id",
        "parent_state",
        "scored_rows",
        "actual_sum",
        "ml_pred_sum",
        "baseline_pred_sum",
        "ml_mae",
        "ml_rmse",
        "ml_wape",
        "ml_bias",
        "baseline_mae",
        "baseline_wape",
        "ml_vs_baseline_wape_delta_pp",
        "share_of_combo_actual_pct",
        "share_of_combo_ml_abs_error_pct",
    ]
    return out[col_order]


def _write_batch3_implementation_report(
    reports_dir: Path,
    *,
    ts: str,
    selection_manifest_sha: str,
    comp_df: pd.DataFrame,
    geo_err_df: pd.DataFrame,
    runtime_seconds: float,
    max_rss_mb: float,
) -> None:
    lines = [
        "# Phase 5.4.2 Batch 3 — Held-Out December 2025 Evaluation & Final Comparison Report",
        "",
        f"- **Generated (UTC):** `{ts}`",
        "- **Scope:** Out-of-sample evaluation of frozen Batch 2 validation-selected ML models against frozen Phase 5.3.2 baselines on the held-out December 2025 test window (`forecast_origin_date` in `2025-12-01..2025-12-28`, `target_date` in `2025-12-02..2025-12-29`).",
        f"- **Frozen Batch 2 Selection Manifest SHA-256 Verified:** `{selection_manifest_sha}`",
        f"- **Runtime:** `{runtime_seconds:.2f}s` | **Max Process RSS:** `{max_rss_mb:.2f} MB`",
        "- **Strict Protocol Confirmation:** Zero refitting, zero hyperparameter tuning, and zero selection changes were performed using December outcomes.",
        "",
        "## 1. Held-Out December Performance: Frozen ML vs. Frozen Phase 5.3.2 Baselines",
        "",
        "| Grain | Target | H | Frozen ML Config | Frozen Cutoff | Scored Rows (Cov) | ML Test WAPE | Baseline Winner | Baseline Test WAPE | WAPE Delta (pp) | ML Test MAE | Baseline MAE | ML Bias | ML beats Baseline (Dec)? |",
        "|---|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in comp_df.itertuples(index=False):
        lines.append(
            f"| `{r.geography_level}` | `{r.target_name}` | `h={r.forecast_horizon}` | `{r.ml_config_id}` | "
            f"`{r.loaded_cutoff}` | {int(r.scored_rows):,} ({r.prediction_coverage_pct:.1f}%) | "
            f"{r.ml_test_wape:.2f}% | `{r.baseline_name}` | {r.baseline_test_wape:.2f}% | "
            f"**{r.wape_delta_pp:+.2f} pp** | {r.ml_test_mae:,.2f} | {r.baseline_test_mae:,.2f} | "
            f"{r.ml_test_bias:+.2f} | `{r.ml_beats_baseline_on_test_wape}` |"
        )

    lines.extend([
        "",
        "## 2. Batch 2 Validation vs. Batch 3 Held-Out December Generalization",
        "",
        "| Grain | Target | H | Frozen ML | ML Val WAPE | ML Dec WAPE | ML Val->Dec Drift | Baseline Val WAPE | Baseline Dec WAPE | Outcome Note |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    for r in comp_df.itertuples(index=False):
        ml_drift = r.ml_test_wape - r.ml_val_wape if pd.notna(r.ml_val_wape) else np.nan
        lines.append(
            f"| `{r.geography_level}` | `{r.target_name}` | `h={r.forecast_horizon}` | `{r.ml_config_id}` | "
            f"{r.ml_val_wape:.2f}% | {r.ml_test_wape:.2f}% | {ml_drift:+.2f} pp | "
            f"{r.baseline_val_wape:.2f}% | {r.baseline_test_wape:.2f}% | "
            f"{'ML outperformed baseline' if r.ml_beats_baseline_on_test_wape else 'Baseline outperformed ML'} |"
        )

    lines.extend([
        "",
        "## 3. Geographical Error Concentration & Extremes (December Held-Out Test)",
        "",
    ])
    for (g_lvl, t_name, h), g_sub in geo_err_df.groupby(["geography_level", "target_name", "forecast_horizon"], sort=True):
        top3_err_share = float(g_sub.nlargest(3, "share_of_combo_ml_abs_error_pct")["share_of_combo_ml_abs_error_pct"].sum())
        top3_act_share = float(g_sub.nlargest(3, "share_of_combo_actual_pct")["share_of_combo_actual_pct"].sum())
        worst = g_sub.sort_values("ml_wape", ascending=False).iloc[0]
        best = g_sub.sort_values("ml_wape", ascending=True).iloc[0]

        lines.append(f"### `{g_lvl}` | `{t_name}` | `h={int(h)}` (`{g_sub['ml_config_id'].iloc[0]}`)")
        lines.append(
            f"- **Top-3 Volume/Error Concentration:** Top 3 units account for `{top3_act_share:.1f}%` of actual volume and `{top3_err_share:.1f}%` of total ML absolute error."
        )
        lines.append(
            f"- **Highest WAPE unit:** `{worst['geography_id']}` (ML WAPE=`{worst['ml_wape']:.2f}%`, MAE=`{worst['ml_mae']:,.1f}`, Bias=`{worst['ml_bias']:+,.1f}`, Baseline WAPE=`{worst['baseline_wape']:.2f}%`)."
        )
        lines.append(
            f"- **Lowest WAPE unit:** `{best['geography_id']}` (ML WAPE=`{best['ml_wape']:.2f}%`, MAE=`{best['ml_mae']:,.1f}`, Bias=`{best['ml_bias']:+,.1f}`, Baseline WAPE=`{best['baseline_wape']:.2f}%`)."
        )
        if g_lvl == "district":
            st_conc = (
                g_sub.groupby("parent_state", as_index=False)[["share_of_combo_ml_abs_error_pct", "share_of_combo_actual_pct"]]
                .sum()
                .sort_values("share_of_combo_ml_abs_error_pct", ascending=False)
                .head(3)
            )
            top_states_txt = ", ".join(
                f"{sr.parent_state} ({sr.share_of_combo_ml_abs_error_pct:.1f}% err / {sr.share_of_combo_actual_pct:.1f}% vol)"
                for sr in st_conc.itertuples(index=False)
            )
            lines.append(f"- **Top-3 States Contributing to District Error:** {top_states_txt}.")
        lines.append("")

    lines.extend([
        "## 4. Limitations of the December Held-Out Evaluation",
        "",
        "- **Short Test Window & Regime Shift:** Observed December test targets cover only `2025-12-02` through `2025-12-29` (`28` calendar days; `19–27` active days nationally; `2025-12-30` and `2025-12-31` unobserved). As established in Phase 5.3.2, biometric and demographic volumes shifted substantially in opposite directions between November validation and December test.",
        "- **Frozen Pre-December Cutoffs:** Because Batch 3 strictly evaluates frozen Batch 2 artifacts trained through `2025-11-23` (`h=1`) or `2025-11-16` (`h=7`) without December refitting, models cannot adapt to December-specific mean/trend shifts.",
        "- **Geographic Generalization:** District- and state-level aggregate WAPE weights high-volume jurisdictions heavily; macro-average (`macro_geo_mae`) and per-unit WAPE distributions must be inspected alongside pooled WAPE.",
    ])
    (reports_dir / "phase5_4_2_batch3_implementation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_batch3_heldout_evaluation(
    *,
    dataset_df: pd.DataFrame | None = None,
    dataset_sha256: str | None = None,
    processed_dir: Path = Path("data/processed"),
    ml_dir: Path = Path("experiments/phase5/ml"),
    baseline_preds_path: Path = Path("experiments/phase5/baselines/baseline_test_predictions.parquet"),
    reports_dir: Path = Path("reports"),
    combinations: tuple[tuple[str, str, int], ...] = APPROVED_COMBINATIONS,
) -> dict[str, Any]:
    """Run strictly read-only out-of-sample December evaluation of frozen Batch 2 ML artifacts."""
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()

    sel_manifest_path = ml_dir / "ml_validation_selection_manifest.json"
    artifacts_dir = ml_dir / "artifacts"
    heldout_dir = ml_dir / "heldout_december"
    heldout_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not sel_manifest_path.is_file():
        raise FileNotFoundError(f"Frozen Batch 2 selection manifest not found: {sel_manifest_path}")
    if not baseline_preds_path.is_file():
        raise FileNotFoundError(f"Frozen Phase 5.3.2 baseline test predictions not found: {baseline_preds_path}")

    sel_manifest_sha = _sha256_file(sel_manifest_path)
    sel_manifest = json.loads(sel_manifest_path.read_text(encoding="utf-8"))
    if sel_manifest.get("december_test_accessed") is not False:
        raise ValueError("Batch 2 selection manifest has unexpected december_test_accessed flag.")

    if dataset_df is None:
        dataset_df, dataset_sha256 = load_prepared_forecasting_source(processed_dir)
    dataset_sha256 = dataset_sha256 or "synthetic_in_memory"

    base_test_all = pd.read_parquet(baseline_preds_path)
    base_test_sel = base_test_all[base_test_all["is_selected_baseline"].eq(True)].copy()
    base_test_sel["forecast_origin_date"] = pd.to_datetime(base_test_sel["forecast_origin_date"])
    base_test_sel["target_date"] = pd.to_datetime(base_test_sel["target_date"])

    heldout_summary_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    loaded_artifacts_meta: list[dict[str, Any]] = []

    for grain, target_name, horizon in combinations:
        combo_key = f"{target_name}__h{int(horizon)}__{grain}"
        if combo_key not in sel_manifest["selections"]:
            raise KeyError(f"Missing frozen selection entry for {combo_key}")
        sel_entry = sel_manifest["selections"][combo_key]

        pipeline, art_ref, art_meta = load_and_verify_frozen_artifact(sel_entry, artifacts_dir=artifacts_dir)
        loaded_artifacts_meta.append(
            {
                "combination_key": combo_key,
                "ml_config_id": str(sel_entry["selected_config_id"]),
                "loaded_cutoff": str(art_ref["validation_cutoff"]),
                "artifact_filename": str(art_ref["artifact_filename"]),
                "artifact_sha256": str(art_ref["artifact_sha256"]),
                "train_rows": int(art_meta["train_rows"]),
            }
        )

        # Build causal origin-time feature table cleanly and isolate December test evaluation rows
        feat_df = build_ml_feature_dataframe(
            dataset_df,
            target_name=target_name,
            horizon=int(horizon),
            geography_level=grain,
        )
        test_mask = get_test_eval_mask(feat_df)
        in_range_test_candidates = feat_df[
            (feat_df["effective_split"] == "test")
            & feat_df["eligible_origin"].eq(True)
            & feat_df["target_in_study_range"].eq(True)
        ]

        X_all, y_all, meta_all = split_ml_features_target_meta(feat_df)
        validate_predictor_matrix_schema(X_all, ML_ALL_PREDICTOR_COLUMNS)

        X_test = X_all.loc[test_mask]
        meta_test = meta_all.loc[test_mask].copy()
        y_test = y_all.loc[test_mask].to_numpy(dtype=np.float64)

        origins = pd.to_datetime(meta_test["forecast_origin_date"])
        targets = pd.to_datetime(meta_test["target_date"])
        # Strict Batch 3 boundary verification
        if not ((origins >= pd.Timestamp(TEST_START)) & (origins <= pd.Timestamp(TEST_END))).all():
            raise AssertionError(f"Test origin out of December range for {combo_key}.")
        if not ((targets >= pd.Timestamp(TEST_START)) & (targets <= pd.Timestamp(TEST_END))).all():
            raise AssertionError(f"Test target out of December range for {combo_key}.")
        if not (targets == origins + pd.to_timedelta(int(horizon), unit="D")).all():
            raise AssertionError(f"Horizon date mismatch in December test slice for {combo_key}.")
        if not meta_test["target_observed"].eq(True).all():
            raise AssertionError("Unobserved targets leaked into get_test_eval_mask.")

        t_pred0 = time.perf_counter()
        raw_pred = np.asarray(pipeline.predict(X_test), dtype=np.float64)
        pred_sec = time.perf_counter() - t_pred0
        y_pred = np.clip(raw_pred, 0.0, None)
        if not np.isfinite(y_pred).all():
            raise ValueError(f"Non-finite December predictions generated for {combo_key}.")

        ml_pred_df = pd.DataFrame(
            {
                "geography_level": meta_test["geography_level"].to_numpy(),
                "geography_id": meta_test["geography_id"].to_numpy(),
                "target_name": meta_test["target_name"].to_numpy(),
                "forecast_horizon": meta_test["forecast_horizon"].to_numpy(dtype=np.int16),
                "forecast_origin_date": origins.to_numpy(),
                "target_date": targets.to_numpy(),
                "actual_value": y_test,
                "ml_predicted": y_pred,
                "target_observed": meta_test["target_observed"].to_numpy(dtype=bool),
                "ml_config_id": str(sel_entry["selected_config_id"]),
                "ml_model_family": str(sel_entry["model_family"]),
                "loaded_cutoff": str(art_ref["validation_cutoff"]),
                "source_artifact_sha256": str(art_ref["artifact_sha256"]),
            }
        )

        # Strict 1-to-1 row alignment with frozen Phase 5.3.2 selected baseline predictions
        base_sub = base_test_sel[
            (base_test_sel["geography_level"] == grain)
            & (base_test_sel["target_name"] == target_name)
            & (base_test_sel["forecast_horizon"] == int(horizon))
            & base_test_sel["target_observed"].eq(True)
            & base_test_sel["prediction_available"].eq(True)
        ][
            [
                "geography_level",
                "geography_id",
                "target_name",
                "forecast_horizon",
                "forecast_origin_date",
                "target_date",
                "actual_value",
                "predicted_value",
                "baseline_name",
            ]
        ].rename(columns={"actual_value": "baseline_actual_value", "predicted_value": "baseline_predicted"})

        join_keys = ["geography_level", "geography_id", "target_name", "forecast_horizon", "forecast_origin_date", "target_date"]
        aligned = ml_pred_df.merge(base_sub, on=join_keys, how="inner", validate="one_to_one")
        if len(aligned) != len(ml_pred_df) or len(aligned) != len(base_sub):
            raise AssertionError(
                f"Row alignment mismatch between ML ({len(ml_pred_df)}) and baseline ({len(base_sub)}) "
                f"for {combo_key}: inner matched {len(aligned)} rows."
            )
        if not np.allclose(aligned["actual_value"].to_numpy(), aligned["baseline_actual_value"].to_numpy(), rtol=0.0, atol=1e-4):
            raise AssertionError(f"Actual target values diverge between ML and baseline test tables for {combo_key}.")
        aligned.drop(columns=["baseline_actual_value"], inplace=True)
        pred_frames.append(aligned)

        ml_m = compute_heldout_metrics(
            aligned["actual_value"], aligned["ml_predicted"], aligned["target_observed"], eligible_eval_rows=len(aligned)
        )
        base_m = compute_heldout_metrics(
            aligned["actual_value"], aligned["baseline_predicted"], aligned["target_observed"], eligible_eval_rows=len(aligned)
        )

        # Macro geography metrics for both ML and baseline
        geo_ml = summarize_per_geography_errors(
            aligned.assign(eligible_origin=True, origin_split="test"),
            y_true_col="actual_value",
            y_pred_col="ml_predicted",
            group_cols=("geography_id",),
        )
        geo_base = summarize_per_geography_errors(
            aligned.assign(eligible_origin=True, origin_split="test"),
            y_true_col="actual_value",
            y_pred_col="baseline_predicted",
            group_cols=("geography_id",),
        )

        rss_mb = float(psutil.Process().memory_info().rss / (1024 * 1024))
        unobs_excluded = int((~in_range_test_candidates["target_observed"].eq(True)).sum())

        heldout_summary_rows.append(
            {
                "combination_key": combo_key,
                "geography_level": grain,
                "target_name": target_name,
                "forecast_horizon": int(horizon),
                "ml_config_id": str(sel_entry["selected_config_id"]),
                "ml_model_family": str(sel_entry["model_family"]),
                "loaded_cutoff": str(art_ref["validation_cutoff"]),
                "artifact_filename": str(art_ref["artifact_filename"]),
                "source_artifact_sha256": str(art_ref["artifact_sha256"]),
                "min_origin_date": origins.min().strftime("%Y-%m-%d"),
                "max_origin_date": origins.max().strftime("%Y-%m-%d"),
                "min_target_date": targets.min().strftime("%Y-%m-%d"),
                "max_target_date": targets.max().strftime("%Y-%m-%d"),
                "in_study_range_candidate_rows": int(len(in_range_test_candidates)),
                "unobserved_targets_excluded": unobs_excluded,
                "eligible_eval_rows": ml_m["eligible_eval_rows"],
                "observed_targets": ml_m["observed_targets"],
                "scored_rows": ml_m["scored_rows"],
                "prediction_coverage_pct": ml_m["prediction_coverage_pct"],
                "n_geographies_evaluated": int((geo_ml["scored_forecasts"] > 0).sum()),
                "mae": ml_m["mae"],
                "rmse": ml_m["rmse"],
                "wape": ml_m["wape"],
                "wape_status": ml_m["wape_status"],
                "bias": ml_m["bias"],
                "macro_geo_mae": float(geo_ml["mae"].mean()),
                "macro_geo_median_mae": float(geo_ml["mae"].median()),
                "macro_geo_rmse": float(geo_ml["rmse"].mean()),
                "predict_seconds": round(pred_sec, 4),
                "process_rss_mb": round(rss_mb, 2),
            }
        )

        wape_delta = float(ml_m["wape"] - base_m["wape"]) if (pd.notna(ml_m["wape"]) and pd.notna(base_m["wape"])) else np.nan
        mae_delta = float(ml_m["mae"] - base_m["mae"])
        comp_rows.append(
            {
                "combination_key": combo_key,
                "geography_level": grain,
                "target_name": target_name,
                "forecast_horizon": int(horizon),
                "ml_config_id": str(sel_entry["selected_config_id"]),
                "ml_model_family": str(sel_entry["model_family"]),
                "loaded_cutoff": str(art_ref["validation_cutoff"]),
                "baseline_name": str(aligned["baseline_name"].iloc[0]),
                "eligible_eval_rows": ml_m["eligible_eval_rows"],
                "observed_targets": ml_m["observed_targets"],
                "scored_rows": ml_m["scored_rows"],
                "prediction_coverage_pct": ml_m["prediction_coverage_pct"],
                "ml_val_wape": float(sel_entry["ml_val_wape"]),
                "baseline_val_wape": float(sel_entry["baseline_val_wape"]) if sel_entry.get("baseline_val_wape") is not None else np.nan,
                "ml_test_wape": ml_m["wape"],
                "baseline_test_wape": base_m["wape"],
                "wape_delta_pp": wape_delta,
                "wape_status": ml_m["wape_status"],
                "ml_test_mae": ml_m["mae"],
                "baseline_test_mae": base_m["mae"],
                "mae_delta": mae_delta,
                "ml_test_rmse": ml_m["rmse"],
                "baseline_test_rmse": base_m["rmse"],
                "ml_test_bias": ml_m["bias"],
                "baseline_test_bias": base_m["bias"],
                "ml_macro_geo_mae": float(geo_ml["mae"].mean()),
                "baseline_macro_geo_mae": float(geo_base["mae"].mean()),
                "ml_beats_baseline_on_test_wape": bool(pd.notna(wape_delta) and wape_delta < 0.0),
            }
        )

    aligned_all_df = pd.concat(pred_frames, ignore_index=True)
    heldout_results_df = pd.DataFrame(heldout_summary_rows).sort_values(
        ["target_name", "forecast_horizon", "geography_level"]
    ).reset_index(drop=True)
    comp_df = pd.DataFrame(comp_rows).sort_values(
        ["target_name", "forecast_horizon", "geography_level"]
    ).reset_index(drop=True)
    geo_err_df = build_geography_error_analysis(aligned_all_df)

    # Save held-out predictions separately from Batch 2 validation predictions
    aligned_all_df.to_parquet(heldout_dir / "ml_heldout_december_predictions.parquet", index=False, compression="snappy")

    heldout_results_df.to_csv(reports_dir / "phase5_4_2_batch3_heldout_test_results.csv", index=False)
    comp_df.to_csv(reports_dir / "phase5_4_2_batch3_ml_vs_baseline_comparison.csv", index=False)
    geo_err_df.to_csv(reports_dir / "phase5_4_2_batch3_geography_error_analysis.csv", index=False)

    elapsed = time.perf_counter() - t0
    max_rss_mb = float(heldout_results_df["process_rss_mb"].max())

    _write_batch3_implementation_report(
        reports_dir,
        ts=ts,
        selection_manifest_sha=sel_manifest_sha,
        comp_df=comp_df,
        geo_err_df=geo_err_df,
        runtime_seconds=elapsed,
        max_rss_mb=max_rss_mb,
    )

    test_manifest = {
        "phase": "5.4.2_batch3",
        "created_utc": ts,
        "random_seed": 42,
        "retrained_or_tuned_on_december": False,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "sklearn_version": sklearn.__version__,
        "predictor_columns": list(ML_ALL_PREDICTOR_COLUMNS),
        "observed_targets_only": True,
        "dataset_fingerprint_sha256": dataset_sha256,
        "frozen_selection_manifest_sha256": sel_manifest_sha,
        "baseline_test_predictions_sha256": _sha256_file(baseline_preds_path),
        "loaded_artifacts": loaded_artifacts_meta,
        "total_scored_rows": int(heldout_results_df["scored_rows"].sum()),
        "runtime_seconds": round(elapsed, 3),
        "max_process_rss_mb": round(max_rss_mb, 2),
        "outputs": {
            "heldout_predictions_parquet": str((heldout_dir / "ml_heldout_december_predictions.parquet").as_posix()),
            "heldout_test_results_csv": str((reports_dir / "phase5_4_2_batch3_heldout_test_results.csv").as_posix()),
            "ml_vs_baseline_comparison_csv": str((reports_dir / "phase5_4_2_batch3_ml_vs_baseline_comparison.csv").as_posix()),
            "geography_error_analysis_csv": str((reports_dir / "phase5_4_2_batch3_geography_error_analysis.csv").as_posix()),
            "implementation_report_md": str((reports_dir / "phase5_4_2_batch3_implementation_report.md").as_posix()),
        },
    }
    (reports_dir / "phase5_4_2_batch3_test_manifest.json").write_text(
        json.dumps(test_manifest, indent=2), encoding="utf-8"
    )

    logger.info("Phase 5.4.2 Batch 3 completed cleanly in %.2fs (max RSS %.2f MB).", elapsed, max_rss_mb)
    return {
        "heldout_results_df": heldout_results_df,
        "comparison_df": comp_df,
        "geography_error_df": geo_err_df,
        "aligned_predictions_df": aligned_all_df,
        "test_manifest": test_manifest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UIDAI Phase 5.4.2 Batch 3 Held-Out December Evaluation")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--ml-dir", type=Path, default=Path("experiments/phase5/ml"))
    parser.add_argument("--baseline-preds", type=Path, default=Path("experiments/phase5/baselines/baseline_test_predictions.parquet"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    try:
        run_batch3_heldout_evaluation(
            processed_dir=args.processed_dir,
            ml_dir=args.ml_dir,
            baseline_preds_path=args.baseline_preds,
            reports_dir=args.reports_dir,
        )
    except Exception:
        logger.exception("Phase 5.4.2 Batch 3 held-out evaluation failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
