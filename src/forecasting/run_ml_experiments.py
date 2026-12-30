"""Controlled Phase 5.4.2 Batch 2 ML Validation Experiment Runner.

Executes expanding-window chronological validation strictly on `2025-11-10..2025-11-29`
(excluding purged `h=7` `Nov 24-29` and completely isolating held-out December 2025),
benchmarks approved models against Phase 5.3.2 validation baselines, freezes selected
models and artifacts under `experiments/phase5/ml/`, and writes Batch 2 reports.

NEVER trains on or evaluates December 2025 data.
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

# Prevent loky physical-core subprocess probe warning on Windows while capping CPU usage
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import numpy as np
import pandas as pd
import psutil
import sklearn

from src.forecasting.dataset_builder import build_forecasting_dataset_from_frames
from src.forecasting.ml_evaluation import (
    compare_and_select_validation_models,
    evaluate_prediction_slice,
    summarize_pooled_validation_results,
)
from src.forecasting.ml_features import (
    ML_ALL_PREDICTOR_COLUMNS,
    build_ml_feature_dataframe,
    load_ml_config,
)
from src.forecasting.ml_models import (
    ModelCandidateConfig,
    get_controlled_candidate_configs,
    is_xgboost_available,
)
from src.forecasting.ml_training import (
    APPROVED_VALIDATION_CUTOFFS,
    FittedCutoffRun,
    build_validation_cutoff_slices,
    save_model_artifact,
    train_and_predict_cutoff_slice,
)
from src.forecasting.split_generator import TEST_START

logger = logging.getLogger("uidai.phase5.ml_experiments")

APPROVED_COMBINATIONS: tuple[tuple[str, int, str], ...] = (
    ("district", "total_bio", 1),
    ("district", "total_bio", 7),
    ("district", "total_demo", 1),
    ("district", "total_demo", 7),
    ("state", "total_bio", 1),
    ("state", "total_bio", 7),
    ("state", "total_demo", 1),
    ("state", "total_demo", 7),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_prepared_forecasting_source(processed_dir: Path) -> tuple[pd.DataFrame, str]:
    """Selectively load Phase 3 feature store Parquets and build Phase 5.2 panel cleanly."""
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

    dataset_df, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)
    h = hashlib.sha256()
    for p in (nat_p, st_p, dist_p, sum_p):
        h.update(_sha256_file(p).encode("ascii"))
    return dataset_df, h.hexdigest()


def run_pilot_experiment(
    dataset_df: pd.DataFrame,
    *,
    random_seed: int = 42,
    n_jobs: int = 2,
) -> dict[str, Any]:
    """Run Stage E small real-data pilot (`state`, `total_bio`, `h=1`, `ridge_log1p` & `hist_gbr`)."""
    logger.info("Running Stage E pilot experiment: state | total_bio | h=1...")
    feat_df = build_ml_feature_dataframe(dataset_df, target_name="total_bio", horizon=1, geography_level="state")
    slices = build_validation_cutoff_slices(feat_df, target_name="total_bio", horizon=1, geography_level="state")
    pilot_cands = [
        c
        for c in get_controlled_candidate_configs(geography_level="state", include_xgb=False)
        if c.config_id in ("ridge_log1p__a10", "hist_gbr__l1_d4")
    ]
    rows: list[dict[str, Any]] = []
    for cand in pilot_cands:
        for sl in slices:
            res = train_and_predict_cutoff_slice(feat_df, sl, cand, random_seed=random_seed, n_jobs=n_jobs)
            m = evaluate_prediction_slice(res.predictions_df, eligible_eval_rows=res.val_rows)
            rows.append(
                {
                    "config_id": cand.config_id,
                    "validation_cutoff": sl.cutoff_date,
                    "train_rows": res.train_rows,
                    "val_rows": res.val_rows,
                    "wape": m["wape"],
                    "mae": m["mae"],
                    "fit_seconds": round(res.fit_seconds, 4),
                    "peak_traced_mb": round(res.peak_traced_mb, 2),
                    "process_rss_mb": round(res.process_rss_mb, 2),
                }
            )
    pilot_df = pd.DataFrame(rows)
    logger.info("Pilot completed cleanly across %d cutoff runs (max RSS %.2f MB).", len(pilot_df), pilot_df["process_rss_mb"].max())
    return {"pilot_results": pilot_df}


def _write_batch2_implementation_report(
    reports_dir: Path,
    *,
    ts: str,
    cutoff_results_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    sel_df: pd.DataFrame,
    selection_sha256: str,
    artifacts_meta: list[dict[str, Any]],
    runtime_seconds: float,
    max_rss_mb: float,
    include_xgb: bool,
) -> None:
    lines = [
        "# Phase 5.4.2 Batch 2 — ML Validation & Controlled Selection Report",
        "",
        f"- **Generated (UTC):** `{ts}`",
        "- **Scope:** Controlled validation training & model selection ONLY across `8` approved `(grain x target x horizon)` combinations (`total_bio`, `total_demo`; `h=1`, `h=7`; `district`, `state`). **December 2025 test set (`>= 2025-12-01`) was NEVER accessed or evaluated.**",
        f"- **Chronological Validation Protocol:** Expanding-window training via `get_expanding_training_mask` across cutoffs `{', '.join(APPROVED_VALIDATION_CUTOFFS)}` (`h=7` `Nov 24-29` validation origins purged via `get_validation_eval_mask`).",
        f"- **Runtime:** `{runtime_seconds:.2f}s` | **Max Process RSS:** `{max_rss_mb:.2f} MB` | **XGBoost Included:** `{include_xgb}`",
        f"- **Frozen Validation Selection Manifest SHA-256:** `{selection_sha256}`",
        "",
        "## 1. Selected ML Models vs. Phase 5.3.2 Frozen Validation Baselines",
        "",
        "| Grain | Target | H | Selected ML Config | ML Val WAPE (%) | ML Val MAE | ML Val RMSE | ML Bias | Phase 5.3.2 Baseline Winner | Baseline Val WAPE (%) | WAPE Delta (pp) | Beats Baseline (Val)? |",
        "|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in sel_df.itertuples(index=False):
        delta_s = f"{r.ml_vs_baseline_wape_delta_pp:+.2f} pp" if pd.notna(r.ml_vs_baseline_wape_delta_pp) else "N/A"
        bw_s = f"{r.baseline_val_wape:.2f}%" if pd.notna(r.baseline_val_wape) else "N/A"
        lines.append(
            f"| `{r.geography_level}` | `{r.target_name}` | `h={r.forecast_horizon}` | **`{r.config_id}`** | "
            f"{r.ml_val_wape:.2f}% | {r.ml_val_mae:,.2f} | {r.ml_val_rmse:,.2f} | {r.ml_val_bias:+.2f} | "
            f"`{r.baseline_selected_model}` | {bw_s} | {delta_s} | `{r.beats_baseline_on_val_wape}` |"
        )

    lines.extend([
        "",
        "## 2. All Candidate Models Ranked by Combination (Validation Only)",
        "",
        "| Grain | Target | H | Rank | Config ID | Family | Val Rows | Val WAPE (%) | Val MAE | Val RMSE | Fit Sec (Total) |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in comp_df.itertuples(index=False):
        lines.append(
            f"| `{r.geography_level}` | `{r.target_name}` | `h={r.forecast_horizon}` | {int(r.ml_rank_in_combo)} | "
            f"`{r.config_id}` | `{r.model_family}` | {int(r.val_rows):,} | {r.ml_val_wape:.2f}% | "
            f"{r.ml_val_mae:,.2f} | {r.ml_val_rmse:,.2f} | {r.total_fit_seconds:.2f}s |"
        )

    lines.extend([
        "",
        "## 3. Leakage Safeguards & Persisted Artifacts",
        "",
        f"- **Training Cutoff Enforcement:** Every fold filtered strictly via `get_expanding_training_mask(..., eval_origin_date=cutoff)` (`0` rows with `target_date > cutoff` or `>= 2025-12-01`).",
        f"- **Fold-Isolated Preprocessing:** `SimpleImputer(median, add_indicator=True)`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder(unknown->NaN)`, and `TargetEncoder` fitted strictly on training slices.",
        f"- **Saved Selected Cutoff Model Artifacts:** `{len(artifacts_meta)}` `.joblib` + `.metadata.json` files persisted under `experiments/phase5/ml/artifacts/` (`december_test_accessed: false`).",
        f"- **Cutoff Evaluations Executed:** `{len(cutoff_results_df)}` individual cutoff runs logged in `reports/phase5_4_2_batch2_validation_results.csv`.",
    ])
    (reports_dir / "phase5_4_2_batch2_implementation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_batch2_validation_experiments(
    *,
    dataset_df: pd.DataFrame | None = None,
    dataset_sha256: str | None = None,
    processed_dir: Path = Path("data/processed"),
    experiments_dir: Path = Path("experiments/phase5/ml"),
    baseline_dir: Path = Path("experiments/phase5/baselines"),
    reports_dir: Path = Path("reports"),
    config_path: Path | None = None,
    combinations: tuple[tuple[str, str, int], ...] = APPROVED_COMBINATIONS,
    include_xgb: bool = True,
    n_jobs: int = 2,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Execute complete controlled Batch 2 validation pipeline and freeze winning models."""
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    cfg = load_ml_config(config_path)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = experiments_dir / "artifacts"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if dataset_df is None:
        dataset_df, dataset_sha256 = load_prepared_forecasting_source(processed_dir)
    dataset_sha256 = dataset_sha256 or "synthetic_in_memory"

    xgb_enabled = bool(include_xgb and is_xgboost_available())

    cutoff_rows: list[dict[str, Any]] = []
    all_pred_frames: list[pd.DataFrame] = []
    # Retain only winner runs keyed by (grain, target, horizon, config_id) -> list[FittedCutoffRun]
    runs_by_key: dict[tuple[str, str, int, str], list[FittedCutoffRun]] = {}

    for grain, target_name, horizon in combinations:
        logger.info("Evaluating Batch 2 validation slice: %s | %s | h=%d", grain, target_name, horizon)
        feat_df = build_ml_feature_dataframe(
            dataset_df,
            target_name=target_name,
            horizon=horizon,
            geography_level=grain,
        )
        slices = build_validation_cutoff_slices(
            feat_df,
            target_name=target_name,
            horizon=horizon,
            geography_level=grain,
        )
        candidates = get_controlled_candidate_configs(geography_level=grain, include_xgb=xgb_enabled)

        for cand in candidates:
            cand_runs: list[FittedCutoffRun] = []
            for sl in slices:
                res = train_and_predict_cutoff_slice(
                    feat_df,
                    sl,
                    cand,
                    random_seed=random_seed,
                    n_jobs=n_jobs,
                )
                # Explicit safety assertion: validation metrics never see >= 2025-12-01
                assert (pd.to_datetime(res.predictions_df["target_date"]) < pd.Timestamp(TEST_START)).all()
                m = evaluate_prediction_slice(res.predictions_df, eligible_eval_rows=res.val_rows)
                cutoff_rows.append(
                    {
                        "config_id": cand.config_id,
                        "model_family": cand.model_family,
                        "target_transform": cand.target_transform,
                        "target_name": target_name,
                        "forecast_horizon": int(horizon),
                        "geography_level": grain,
                        "validation_cutoff": sl.cutoff_date,
                        "batch_end_date": sl.batch_end_date,
                        "train_rows": res.train_rows,
                        "val_rows": res.val_rows,
                        "observed_targets": m["observed_targets"],
                        "mae": m["mae"],
                        "rmse": m["rmse"],
                        "wape": m["wape"],
                        "wape_status": m["wape_status"],
                        "bias": m["bias"],
                        "prediction_coverage_pct": m["prediction_coverage_pct"],
                        "macro_geo_mae": m["macro_geo_mae"],
                        "fit_seconds": round(res.fit_seconds, 4),
                        "predict_seconds": round(res.predict_seconds, 4),
                        "peak_traced_mb": round(res.peak_traced_mb, 2),
                        "process_rss_mb": round(res.process_rss_mb, 2),
                        "params_json": json.dumps(cand.params, sort_keys=True),
                    }
                )
                all_pred_frames.append(res.predictions_df)
                cand_runs.append(res)
            runs_by_key[(grain, target_name, int(horizon), cand.config_id)] = cand_runs

    cutoff_results_df = pd.DataFrame(cutoff_rows)
    pooled_preds_df = pd.concat(all_pred_frames, ignore_index=True)
    pooled_val_df = summarize_pooled_validation_results(cutoff_results_df, pooled_preds_df)

    # Read-only baseline benchmark load (optional for synthetic runs)
    base_sel_df = None
    base_metrics_df = None
    base_sel_p = baseline_dir / "baseline_validation_selection.csv"
    base_met_p = baseline_dir / "baseline_validation_metrics.csv"
    if base_sel_p.is_file():
        base_sel_df = pd.read_csv(base_sel_p)
    if base_met_p.is_file():
        base_metrics_df = pd.read_csv(base_met_p)

    comp_df, sel_df = compare_and_select_validation_models(
        pooled_val_df,
        baseline_val_selection_df=base_sel_df,
        baseline_val_metrics_df=base_metrics_df,
        min_coverage_pct=90.0,
    )

    # Persist artifacts ONLY for frozen validation-selected winners (keeps disk compact)
    artifacts_meta: list[dict[str, Any]] = []
    frozen_selections: dict[str, Any] = {}
    for row in sel_df.itertuples(index=False):
        key = (str(row.geography_level), str(row.target_name), int(row.forecast_horizon), str(row.config_id))
        winner_runs = runs_by_key[key]
        combo_artifacts: list[dict[str, Any]] = []
        for wr in winner_runs:
            meta = save_model_artifact(
                wr,
                target_name=str(row.target_name),
                horizon=int(row.forecast_horizon),
                geography_level=str(row.geography_level),
                artifact_dir=artifacts_dir,
                random_seed=random_seed,
            )
            artifacts_meta.append(meta)
            combo_artifacts.append(
                {
                    "validation_cutoff": wr.cutoff_date,
                    "artifact_filename": meta["artifact_filename"],
                    "artifact_sha256": meta["artifact_sha256"],
                    "train_rows": meta["train_rows"],
                    "val_rows": meta["val_rows"],
                }
            )
        combo_key = f"{row.target_name}__h{int(row.forecast_horizon)}__{row.geography_level}"
        frozen_selections[combo_key] = {
            "target_name": str(row.target_name),
            "forecast_horizon": int(row.forecast_horizon),
            "geography_level": str(row.geography_level),
            "selected_config_id": str(row.config_id),
            "model_family": str(row.model_family),
            "params": json.loads(str(row.params_json)),
            "ml_val_wape": float(row.ml_val_wape),
            "ml_val_mae": float(row.ml_val_mae),
            "ml_val_rmse": float(row.ml_val_rmse),
            "ml_val_bias": float(row.ml_val_bias),
            "baseline_selected_model": str(row.baseline_selected_model),
            "baseline_val_wape": float(row.baseline_val_wape) if pd.notna(row.baseline_val_wape) else None,
            "cutoff_artifacts": combo_artifacts,
        }

    # Save frozen selection manifest & validation predictions under experiments/phase5/ml/
    sel_manifest = {
        "phase": "5.4.2_batch2_frozen_validation_selection",
        "created_utc": ts,
        "random_seed": int(random_seed),
        "december_test_accessed": False,
        "december_test_evaluated": False,
        "validation_cutoffs": list(APPROVED_VALIDATION_CUTOFFS),
        "selection_policy": "min_pooled_validation_wape_then_mae_then_rmse_with_90pct_coverage_gate",
        "selections": frozen_selections,
    }
    sel_manifest_path = experiments_dir / "ml_validation_selection_manifest.json"
    sel_manifest_path.write_text(json.dumps(sel_manifest, indent=2), encoding="utf-8")
    selection_sha256 = _sha256_file(sel_manifest_path)

    pooled_preds_df.to_parquet(experiments_dir / "ml_validation_predictions.parquet", index=False, compression="snappy")

    # Export required Batch 2 reports
    val_res_path = reports_dir / "phase5_4_2_batch2_validation_results.csv"
    comp_path = reports_dir / "phase5_4_2_batch2_model_comparison.csv"
    manifest_path = reports_dir / "phase5_4_2_batch2_experiment_manifest.json"

    cutoff_results_df.to_csv(val_res_path, index=False)
    comp_df.to_csv(comp_path, index=False)

    elapsed = time.perf_counter() - t0
    max_rss_mb = float(cutoff_results_df["process_rss_mb"].max())

    _write_batch2_implementation_report(
        reports_dir,
        ts=ts,
        cutoff_results_df=cutoff_results_df,
        comp_df=comp_df,
        sel_df=sel_df,
        selection_sha256=selection_sha256,
        artifacts_meta=artifacts_meta,
        runtime_seconds=elapsed,
        max_rss_mb=max_rss_mb,
        include_xgb=xgb_enabled,
    )

    exp_manifest = {
        "phase": "5.4.2_batch2",
        "created_utc": ts,
        "random_seed": int(random_seed),
        "december_test_accessed": False,
        "december_test_evaluated": False,
        "config_version": cfg.get("architecture_audit_version", "5.4.1"),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "sklearn_version": sklearn.__version__,
        "xgboost_enabled": xgb_enabled,
        "n_jobs": int(n_jobs),
        "predictor_columns": list(ML_ALL_PREDICTOR_COLUMNS),
        "validation_cutoffs": list(APPROVED_VALIDATION_CUTOFFS),
        "combinations_evaluated": [list(c) for c in combinations],
        "cutoff_runs_total": int(len(cutoff_results_df)),
        "dataset_fingerprint_sha256": dataset_sha256,
        "frozen_validation_selection_manifest_sha256": selection_sha256,
        "runtime_seconds": round(elapsed, 3),
        "max_process_rss_mb": round(max_rss_mb, 2),
        "saved_artifacts_count": int(len(artifacts_meta)),
        "saved_artifacts": artifacts_meta,
    }
    manifest_path.write_text(json.dumps(exp_manifest, indent=2), encoding="utf-8")

    logger.info("Phase 5.4.2 Batch 2 completed cleanly in %.2fs (max RSS %.2f MB).", elapsed, max_rss_mb)
    return {
        "cutoff_results_df": cutoff_results_df,
        "pooled_val_df": pooled_val_df,
        "comparison_df": comp_df,
        "selection_df": sel_df,
        "selection_sha256": selection_sha256,
        "experiment_manifest": exp_manifest,
        "artifacts_meta": artifacts_meta,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UIDAI Phase 5.4.2 Batch 2 Validation ML Experiments")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments/phase5/ml"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("experiments/phase5/baselines"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--pilot", action="store_true", help="Run Stage E single small real-data pilot only.")
    parser.add_argument("--no-xgb", action="store_true", help="Disable optional XGBoost comparator.")
    parser.add_argument("--n-jobs", type=int, default=2)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    try:
        dataset_df, sha = load_prepared_forecasting_source(args.processed_dir)
        if args.pilot:
            res = run_pilot_experiment(dataset_df, random_seed=42, n_jobs=args.n_jobs)
            print(res["pilot_results"].to_string(index=False))
            return 0
        run_batch2_validation_experiments(
            dataset_df=dataset_df,
            dataset_sha256=sha,
            processed_dir=args.processed_dir,
            experiments_dir=args.experiments_dir,
            baseline_dir=args.baseline_dir,
            reports_dir=args.reports_dir,
            include_xgb=not args.no_xgb,
            n_jobs=args.n_jobs,
        )
    except Exception:
        logger.exception("Phase 5.4.2 Batch 2 execution failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
