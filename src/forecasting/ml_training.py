"""Chronological expanding-window ML training infrastructure (Phase 5.4.2 Batch 2).

Enforces strict `get_expanding_training_mask` training cutoffs and `get_validation_eval_mask`
validation isolation (`target_date < 2025-12-01`), preventing `h=7` cross-boundary leakage
and preserving complete isolation of the held-out December 2025 test set.
"""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.pipeline import Pipeline

from src.forecasting.ml_features import (
    ML_ALL_PREDICTOR_COLUMNS,
    SUPPORTED_ML_GRAINS,
    SUPPORTED_ML_HORIZONS,
    SUPPORTED_ML_TARGETS,
    split_ml_features_target_meta,
)
from src.forecasting.ml_models import ModelCandidateConfig, build_ml_pipeline
from src.forecasting.ml_preprocessing import validate_predictor_matrix_schema
from src.forecasting.split_generator import (
    TEST_START,
    VAL_END,
    get_expanding_training_mask,
    get_validation_eval_mask,
)

# Approved Batch 2 expanding validation cutoffs and corresponding origin batch ends
VALIDATION_CUTOFF_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2025-11-09", "2025-11-16"),
    ("2025-11-16", "2025-11-23"),
    ("2025-11-23", VAL_END),
)

APPROVED_VALIDATION_CUTOFFS: tuple[str, ...] = tuple(c for c, _ in VALIDATION_CUTOFF_WINDOWS)


@dataclass(frozen=True)
class CutoffSlice:
    """Single leakage-verified training/validation fold anchored at `cutoff_date`."""

    cutoff_date: str
    batch_end_date: str
    train_mask: pd.Series
    val_mask: pd.Series
    train_rows: int
    val_rows: int


@dataclass
class FittedCutoffRun:
    """Result of fitting and predicting one ModelCandidateConfig on one CutoffSlice."""

    candidate: ModelCandidateConfig
    cutoff_date: str
    batch_end_date: str
    train_rows: int
    val_rows: int
    fit_seconds: float
    predict_seconds: float
    peak_traced_mb: float
    process_rss_mb: float
    predictions_df: pd.DataFrame
    pipeline: Pipeline


def build_validation_cutoff_slices(
    feature_df: pd.DataFrame,
    *,
    target_name: str,
    horizon: int,
    geography_level: str,
    cutoff_windows: tuple[tuple[str, str], ...] = VALIDATION_CUTOFF_WINDOWS,
) -> list[CutoffSlice]:
    """Construct chronological expanding-window training and validation masks per approved cutoff.

    Guarantees:
      1. Training uses ONLY `get_expanding_training_mask(target_date <= cutoff)` (never naive `origin_split`).
      2. Validation uses ONLY `get_validation_eval_mask` within `(cutoff, batch_end_date]`.
      3. Zero `h=7` `Nov 24-29` purged origins enter validation.
      4. Zero December (`>= 2025-12-01`) rows enter either training or validation.
    """
    if target_name not in SUPPORTED_ML_TARGETS:
        raise ValueError(f"Unsupported target_name {target_name!r}.")
    if int(horizon) not in SUPPORTED_ML_HORIZONS:
        raise ValueError(f"Unsupported horizon {horizon!r}.")
    if geography_level not in SUPPORTED_ML_GRAINS:
        raise ValueError(f"Unsupported geography_level {geography_level!r}.")

    val_eval_mask = get_validation_eval_mask(feature_df)
    origins = pd.to_datetime(feature_df["forecast_origin_date"])
    targets = pd.to_datetime(feature_df["target_date"])
    dec_start = pd.Timestamp(TEST_START)

    # Global safety gate: validation mask itself must have zero December targets or purged rows
    if val_eval_mask.any():
        if (targets.loc[val_eval_mask] >= dec_start).any():
            raise AssertionError("Leakage check failed: December target detected inside get_validation_eval_mask.")
        if (feature_df.loc[val_eval_mask, "effective_split"] != "validation").any():
            raise AssertionError("Split isolation failed: non-validation effective_split in validation mask.")

    slice_filter = (
        (feature_df["target_name"] == target_name)
        & (feature_df["forecast_horizon"] == int(horizon))
        & (feature_df["geography_level"] == geography_level)
    )

    slices: list[CutoffSlice] = []
    for cutoff_str, batch_end_str in cutoff_windows:
        cutoff_ts = pd.Timestamp(cutoff_str)
        batch_end_ts = pd.Timestamp(batch_end_str)
        if cutoff_ts >= dec_start or batch_end_ts >= dec_start:
            raise ValueError(f"Cutoff window ({cutoff_str}, {batch_end_str}) touches or crosses December test start {TEST_START}.")

        train_mask = get_expanding_training_mask(
            feature_df,
            eval_origin_date=cutoff_ts,
            target_name=target_name,
            horizon=int(horizon),
            geography_level=geography_level,
        )
        val_batch_mask = (
            val_eval_mask
            & slice_filter
            & (origins > cutoff_ts)
            & (origins <= batch_end_ts)
        )

        n_train = int(train_mask.sum())
        n_val = int(val_batch_mask.sum())
        if n_val == 0:
            # Expected cleanly for h=7 at cutoff 2025-11-23 because Nov 24-29 validation origins are purged
            continue
        if n_train == 0:
            raise ValueError(
                f"Zero training rows available at cutoff {cutoff_str} for {target_name} h={horizon} {geography_level}."
            )

        # Strict chronological boundary assertions
        if (targets.loc[train_mask] > cutoff_ts).any():
            raise AssertionError(f"Leakage detected: training target_date > cutoff {cutoff_str}.")
        if (targets.loc[train_mask] >= dec_start).any():
            raise AssertionError("Leakage detected: December target entered training mask.")
        if not feature_df.loc[train_mask, "target_observed"].eq(True).all():
            raise AssertionError("Integrity failure: unobserved target entered training mask.")
        if not feature_df.loc[train_mask, "eligible_origin"].eq(True).all():
            raise AssertionError("Integrity failure: ineligible origin entered training mask.")

        if (origins.loc[val_batch_mask] <= cutoff_ts).any():
            raise AssertionError(f"Leakage detected: validation origin <= cutoff {cutoff_str}.")
        if (targets.loc[val_batch_mask] >= dec_start).any():
            raise AssertionError("Leakage detected: December target entered validation batch.")
        if feature_df.loc[val_batch_mask, "validation_purged_dec_overlap"].eq(True).any():
            raise AssertionError("Leakage detected: purged h=7 validation row entered validation batch.")

        slices.append(
            CutoffSlice(
                cutoff_date=cutoff_str,
                batch_end_date=batch_end_str,
                train_mask=train_mask,
                val_mask=val_batch_mask,
                train_rows=n_train,
                val_rows=n_val,
            )
        )

    if not slices:
        raise ValueError(
            f"No active validation slices produced for {target_name} h={horizon} {geography_level}."
        )
    return slices


def train_and_predict_cutoff_slice(
    feature_df: pd.DataFrame,
    cutoff_slice: CutoffSlice,
    candidate: ModelCandidateConfig,
    *,
    random_seed: int = 42,
    n_jobs: int = 2,
) -> FittedCutoffRun:
    """Fit preprocessor + estimator strictly on `cutoff_slice.train_mask` and predict `val_mask`."""
    X_all, y_all, meta_all = split_ml_features_target_meta(feature_df)
    validate_predictor_matrix_schema(X_all, ML_ALL_PREDICTOR_COLUMNS)

    X_train = X_all.loc[cutoff_slice.train_mask]
    y_train = y_all.loc[cutoff_slice.train_mask].to_numpy(dtype=np.float64)
    X_val = X_all.loc[cutoff_slice.val_mask]
    meta_val = meta_all.loc[cutoff_slice.val_mask].copy()

    # Final defensive check against NaN/negative/December contamination
    if np.isnan(y_train).any() or np.isinf(y_train).any() or (y_train < 0.0).any():
        raise ValueError("Invalid training target values (NaN, inf, or negative) inside train_mask.")
    if (pd.to_datetime(meta_val["target_date"]) >= pd.Timestamp(TEST_START)).any():
        raise AssertionError("Validation prediction slice attempted to include December test targets.")

    te_cv = min(5, max(2, len(X_train)))
    pipeline = build_ml_pipeline(
        candidate.model_family,
        params=candidate.params,
        random_seed=random_seed,
        target_encoder_cv=te_cv,
        n_jobs=n_jobs,
    )

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    raw_pred = np.asarray(pipeline.predict(X_val), dtype=np.float64)
    pred_sec = time.perf_counter() - t1

    _, peak_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)

    # Enforce finite non-negative operational volume predictions
    y_pred = np.clip(raw_pred, 0.0, None)
    if not np.isfinite(y_pred).all():
        raise ValueError(
            f"Model {candidate.config_id} produced non-finite predictions at cutoff {cutoff_slice.cutoff_date}."
        )

    preds_df = pd.DataFrame(
        {
            "config_id": candidate.config_id,
            "model_family": candidate.model_family,
            "target_name": meta_val["target_name"].to_numpy(),
            "forecast_horizon": meta_val["forecast_horizon"].to_numpy(dtype=np.int16),
            "geography_level": meta_val["geography_level"].to_numpy(),
            "geography_id": meta_val["geography_id"].to_numpy(),
            "forecast_origin_date": pd.to_datetime(meta_val["forecast_origin_date"]).to_numpy(),
            "target_date": pd.to_datetime(meta_val["target_date"]).to_numpy(),
            "validation_cutoff": cutoff_slice.cutoff_date,
            "actual_value": meta_val["target_value"].to_numpy(dtype=np.float64),
            "predicted_value": y_pred,
            "target_observed": meta_val["target_observed"].to_numpy(dtype=bool),
            "eligible_origin": meta_val["eligible_origin"].to_numpy(dtype=bool),
            "effective_split": meta_val["effective_split"].to_numpy(),
        }
    )

    return FittedCutoffRun(
        candidate=candidate,
        cutoff_date=cutoff_slice.cutoff_date,
        batch_end_date=cutoff_slice.batch_end_date,
        train_rows=int(len(X_train)),
        val_rows=int(len(X_val)),
        fit_seconds=float(fit_sec),
        predict_seconds=float(pred_sec),
        peak_traced_mb=float(peak_bytes / (1024 * 1024)),
        process_rss_mb=float(rss_mb),
        predictions_df=preds_df,
        pipeline=pipeline,
    )


def save_model_artifact(
    fitted_run: FittedCutoffRun,
    *,
    target_name: str,
    horizon: int,
    geography_level: str,
    artifact_dir: Path,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Persist fitted Pipeline artifact and verifiable JSON metadata without touching test data."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{target_name}__h{int(horizon)}__{geography_level}__{fitted_run.candidate.config_id}__cutoff_{fitted_run.cutoff_date}"
    model_path = artifact_dir / f"{stem}.joblib"
    meta_path = artifact_dir / f"{stem}.metadata.json"

    joblib.dump(fitted_run.pipeline, model_path, compress=3)
    h = hashlib.sha256()
    with model_path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    model_sha = h.hexdigest()

    metadata = {
        "phase": "5.4.2_batch2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_id": fitted_run.candidate.config_id,
        "model_family": fitted_run.candidate.model_family,
        "target_transform": fitted_run.candidate.target_transform,
        "params": fitted_run.candidate.params,
        "target_name": target_name,
        "forecast_horizon": int(horizon),
        "geography_level": geography_level,
        "validation_cutoff": fitted_run.cutoff_date,
        "batch_end_date": fitted_run.batch_end_date,
        "train_rows": int(fitted_run.train_rows),
        "val_rows": int(fitted_run.val_rows),
        "fit_seconds": round(fitted_run.fit_seconds, 4),
        "random_seed": int(random_seed),
        "predictor_columns": list(ML_ALL_PREDICTOR_COLUMNS),
        "december_test_accessed": False,
        "artifact_filename": model_path.name,
        "artifact_bytes": int(model_path.stat().st_size),
        "artifact_sha256": model_sha,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


__all__ = [
    "APPROVED_VALIDATION_CUTOFFS",
    "CutoffSlice",
    "FittedCutoffRun",
    "VALIDATION_CUTOFF_WINDOWS",
    "build_validation_cutoff_slices",
    "save_model_artifact",
    "train_and_predict_cutoff_slice",
]
