"""Causal multivariate ML anomaly detection using Isolation Forest (Phase 6.4).

Trains strictly chronologically inside the pre-December dense reporting window
(`2025-09-01`..`2025-11-09` train; `2025-11-10`..`2025-11-29` validation;
December held out completely untouched). Never zero-fills missing observations,
fits preprocessing exclusively on training folds, enforces district/state
separation, verifies SHA-256 artifact digests on reload, and does not fabricate
uncalibrated probabilities or final Phase 6.5 severity classes.
"""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.anomaly_detection.data_prep import (
    APPROVED_DEV_START_DATE,
    FORBIDDEN_FULL_PERIOD_COLUMNS,
    HELD_OUT_DECEMBER_START,
    DataPreparationError,
)

DEFAULT_TRAIN_START = "2025-09-01"
DEFAULT_TRAIN_END = "2025-11-09"
DEFAULT_VAL_START = "2025-11-10"
DEFAULT_VAL_END = "2025-11-29"
DEFAULT_ARTIFACTS_DIR = Path("experiments/phase6/anomaly_models")

# Non-predictor identity, raw-count, and leaky fields strictly barred from ML X matrix
FORBIDDEN_ML_ANOMALY_COLUMNS: frozenset[str] = frozenset(
    {
        "date",
        "observation_date",
        "state",
        "district",
        "parent_state",
        "geography_level",
        "geography_id",
        "cohort_eligible",
        "cohort_tier",
        "cohort_exclusion_reason",
        "total_bio",
        "total_demo",
        "total_enroll",
        "active_pincodes",
        "active_pincodes_bio",
        "active_pincodes_demo",
        "active_pincodes_enroll",
        "observed_districts",
        "pincode_multi_state_count",
        *FORBIDDEN_FULL_PERIOD_COLUMNS,
    }
)

# Non-redundant causal multivariate feature configurations (scale-invariant across 759 districts)
FEATURE_CONFIGS: dict[str, tuple[str, ...]] = {
    "dual_update_core": (
        "bio_log1p_dev_28d",
        "demo_log1p_dev_28d",
        "bio_short_vs_long_log1p_trend",
        "demo_short_vs_long_log1p_trend",
        "bio_per_active_pincode_log1p_dev_28d",
        "demo_per_active_pincode_log1p_dev_28d",
        "bio_district_share_log1p_dev_28d",
        "demo_district_share_log1p_dev_28d",
        "cross_bio_to_demo_log_ratio_dev_28d",
    ),
    "dual_update_calendar": (
        "bio_log1p_dev_28d",
        "demo_log1p_dev_28d",
        "bio_log1p_dev_dow",
        "demo_log1p_dev_dow",
        "bio_short_vs_long_log1p_trend",
        "demo_short_vs_long_log1p_trend",
        "bio_per_active_pincode_log1p_dev_28d",
        "demo_per_active_pincode_log1p_dev_28d",
        "bio_district_share_log1p_dev_28d",
        "demo_district_share_log1p_dev_28d",
        "cross_bio_to_demo_log_ratio_dev_28d",
        "is_weekend",
    ),
    "tri_source_full": (
        "bio_log1p_dev_28d",
        "demo_log1p_dev_28d",
        "enroll_log1p_dev_28d",
        "bio_log1p_dev_dow",
        "demo_log1p_dev_dow",
        "bio_short_vs_long_log1p_trend",
        "demo_short_vs_long_log1p_trend",
        "bio_per_active_pincode_log1p_dev_28d",
        "demo_per_active_pincode_log1p_dev_28d",
        "bio_district_share_log1p_dev_28d",
        "demo_district_share_log1p_dev_28d",
        "cross_bio_to_demo_log_ratio_dev_28d",
        "cross_bio_to_enroll_log_ratio_dev_28d",
        "cross_demo_to_enroll_log_ratio_dev_28d",
        "is_weekend",
    ),
    "state_dual_update": (
        "bio_log1p_dev_28d",
        "demo_log1p_dev_28d",
        "bio_log1p_dev_dow",
        "demo_log1p_dev_dow",
        "bio_short_vs_long_log1p_trend",
        "demo_short_vs_long_log1p_trend",
        "bio_per_active_pincode_log1p_dev_28d",
        "demo_per_active_pincode_log1p_dev_28d",
        "cross_bio_to_demo_log_ratio_dev_28d",
        "is_weekend",
    ),
}

CONFIG_REQUIRED_GRAIN: dict[str, str] = {
    "dual_update_core": "district",
    "dual_update_calendar": "district",
    "tri_source_full": "district",
    "state_dual_update": "state",
}

ML_OUTPUT_COLUMNS: tuple[str, ...] = (
    "geography_level",
    "geography_id",
    "observation_date",
    "model_version",
    "decision_function_score",
    "score_samples",
    "anomaly_score",
    "binary_anomaly_indicator",
    "raw_iforest_direction",
    "supporting_feature_direction_evidence",
    "scoring_status",
    "unscorable_reason",
    "feature_configuration",
    "missingness_indicators",
    "missing_predictor_count",
    "model_artifact_reference",
)


@dataclass(frozen=True)
class IsolationForestModelConfig:
    """Explicit hyperparameter, split, and feature configuration for Phase 6.4 Isolation Forest."""

    feature_configuration: str = "dual_update_calendar"
    geography_level: Literal["district", "state"] = "district"
    n_estimators: int = 100
    max_samples: int = 256
    contamination: float | Literal["auto"] = 0.02
    random_state: int = 42
    n_jobs: int = 1
    train_start: str = DEFAULT_TRAIN_START
    train_end: str = DEFAULT_TRAIN_END
    val_start: str = DEFAULT_VAL_START
    val_end: str = DEFAULT_VAL_END

    @property
    def predictor_columns(self) -> tuple[str, ...]:
        if self.feature_configuration not in FEATURE_CONFIGS:
            raise ValueError(f"Unknown feature_configuration {self.feature_configuration!r}.")
        return FEATURE_CONFIGS[self.feature_configuration]

    @property
    def requires_all_three_sources(self) -> bool:
        return self.feature_configuration == "tri_source_full"

    @property
    def model_version(self) -> str:
        contam_tag = str(self.contamination).replace(".", "p")
        return f"{self.geography_level}__{self.feature_configuration}__iforest_c{contam_tag}_s{self.random_state}_v1"


@dataclass(frozen=True)
class TrainedAnomalyModelBundle:
    """In-memory trained unsupervised pipeline paired with fingerprint & preprocessing metadata."""

    config: IsolationForestModelConfig
    pipeline: Pipeline
    predictor_columns: tuple[str, ...]
    train_rows: int
    val_rows: int
    training_data_fingerprint: str
    preprocessing_metadata: dict[str, Any]
    fit_runtime_seconds: float
    peak_traced_mb: float


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _validate_feature_configuration(cfg: IsolationForestModelConfig, df: pd.DataFrame) -> None:
    if cfg.feature_configuration not in FEATURE_CONFIGS:
        raise ValueError(f"Unknown feature_configuration {cfg.feature_configuration!r}.")
    expected_grain = CONFIG_REQUIRED_GRAIN[cfg.feature_configuration]
    if cfg.geography_level != expected_grain:
        raise ValueError(
            f"Feature configuration {cfg.feature_configuration!r} requires geography_level={expected_grain!r}; "
            f"got {cfg.geography_level!r}."
        )
    if cfg.n_jobs != 1:
        raise ValueError("Phase 6.4 requires n_jobs=1 for deterministic single-thread execution on 8 GB CPU.")

    preds = cfg.predictor_columns
    forbidden_hits = [c for c in preds if c in FORBIDDEN_ML_ANOMALY_COLUMNS]
    if forbidden_hits:
        raise ValueError(f"Forbidden identifier, raw count, or leaky columns in predictors: {forbidden_hits}")

    req_meta = ["geography_level", "geography_id", "date", "biometric_observed", "demographic_observed", "enrolment_observed", "all_sources_observed", "bio_hist_sufficiency_flag", "demo_hist_sufficiency_flag", "enroll_hist_sufficiency_flag"]
    missing = [c for c in [*req_meta, *preds] if c not in df.columns]
    if missing:
        raise ValueError(f"Input feature DataFrame missing required columns: {missing}")

    grains = df["geography_level"].astype(str).unique().tolist()
    if any(g != cfg.geography_level for g in grains):
        raise ValueError(
            f"District/state separation violated: expected only {cfg.geography_level!r}, found {grains}."
        )


def _validate_chronological_frame(
    df: pd.DataFrame,
    *,
    allow_december: bool = False,
) -> pd.DataFrame:
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise").dt.normalize()
    if not allow_december and not work.empty and (work["date"] >= pd.Timestamp(HELD_OUT_DECEMBER_START)).any():
        raise DataPreparationError("December 2025 rows forbidden in Phase 6.4 development training/validation.")
    if not work.empty and (work["date"] < pd.Timestamp(APPROVED_DEV_START_DATE)).any():
        raise DataPreparationError("Pre-September 2025 rows forbidden (July-to-September regime boundary).")
    return work.sort_values(["geography_id", "date"], kind="mergesort").reset_index(drop=True)


def evaluate_ml_scorability(
    df: pd.DataFrame,
    cfg: IsolationForestModelConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify rows eligible for multivariate ML scoring without ever zero-filling missing sources."""
    bio_obs = df["biometric_observed"].astype(bool).to_numpy(dtype=bool)
    demo_obs = df["demographic_observed"].astype(bool).to_numpy(dtype=bool)
    enroll_obs = df["enrolment_observed"].astype(bool).to_numpy(dtype=bool)
    all_obs = df["all_sources_observed"].astype(bool).to_numpy(dtype=bool)
    bio_suff = df["bio_hist_sufficiency_flag"].astype(bool).to_numpy(dtype=bool)
    demo_suff = df["demo_hist_sufficiency_flag"].astype(bool).to_numpy(dtype=bool)
    enroll_suff = df["enroll_hist_sufficiency_flag"].astype(bool).to_numpy(dtype=bool)

    if cfg.requires_all_three_sources:
        src_ok = all_obs & bio_obs & demo_obs & enroll_obs
        hist_ok = bio_suff & demo_suff & enroll_suff
    else:
        src_ok = bio_obs & demo_obs
        hist_ok = bio_suff & demo_suff

    scorable = src_ok & hist_ok
    reasons = np.full(len(df), None, dtype=object)
    reasons[~src_ok] = "SOURCE_UNOBSERVED"
    reasons[src_ok & (~hist_ok)] = "INSUFFICIENT_HISTORICAL_OBSERVATIONS"
    return scorable, reasons


def extract_ml_predictor_matrix(
    df: pd.DataFrame,
    predictor_columns: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract float32 predictor matrix rejecting +/-inf while preserving NaNs cleanly."""
    forbidden_hits = [c for c in predictor_columns if c in FORBIDDEN_ML_ANOMALY_COLUMNS]
    if forbidden_hits:
        raise ValueError(f"Predictor matrix cannot contain forbidden fields: {forbidden_hits}")

    cols_arrays: list[np.ndarray] = []
    for col in predictor_columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            arr = s.to_numpy(dtype=np.float32)
        else:
            arr64 = pd.to_numeric(s, errors="raise").to_numpy(dtype=np.float64)
            if np.isinf(arr64).any():
                raise ValueError(f"Non-finite +/-inf values detected in predictor column {col!r}.")
            arr = arr64.astype(np.float32)
        cols_arrays.append(arr)

    X = np.column_stack(cols_arrays).astype(np.float32) if cols_arrays else np.empty((len(df), 0), dtype=np.float32)
    nan_mask = np.isnan(X)
    miss_cnt = nan_mask.sum(axis=1, dtype=np.int16)

    miss_tags = np.full(len(df), "none", dtype=object)
    if (miss_cnt > 0).any():
        col_names = np.asarray(list(predictor_columns), dtype=object)
        for idx in np.flatnonzero(miss_cnt > 0):
            miss_cols = col_names[nan_mask[idx]]
            miss_tags[idx] = "missing=" + "|".join(str(c) for c in miss_cols)
    return X, miss_tags, miss_cnt


def _compute_training_fingerprint(train_df: pd.DataFrame, X_train: np.ndarray, cfg: IsolationForestModelConfig) -> str:
    h = hashlib.sha256()
    h.update(cfg.model_version.encode("utf-8"))
    h.update(",".join(cfg.predictor_columns).encode("utf-8"))
    for gid, d_str in zip(train_df["geography_id"].astype(str), train_df["date"].dt.strftime("%Y-%m-%d")):
        h.update(f"{gid}|{d_str};".encode("utf-8"))
    h.update(np.ascontiguousarray(X_train, dtype=np.float32).tobytes())
    return h.hexdigest()


def _build_unfitted_iforest_pipeline(cfg: IsolationForestModelConfig) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=int(cfg.n_estimators),
                    max_samples=int(cfg.max_samples),
                    contamination=cfg.contamination,
                    random_state=int(cfg.random_state),
                    n_jobs=int(cfg.n_jobs),
                ),
            ),
        ]
    )


def train_isolation_forest(
    feature_df: pd.DataFrame,
    *,
    config: IsolationForestModelConfig | None = None,
    allow_december: bool = False,
) -> TrainedAnomalyModelBundle:
    """Fit preprocessing + Isolation Forest strictly on scorable chronological training dates."""
    cfg = config or IsolationForestModelConfig()
    _validate_feature_configuration(cfg, feature_df)
    work = _validate_chronological_frame(feature_df, allow_december=allow_december)

    train_start_ts = pd.Timestamp(cfg.train_start).normalize()
    train_end_ts = pd.Timestamp(cfg.train_end).normalize()
    val_start_ts = pd.Timestamp(cfg.val_start).normalize()
    val_end_ts = pd.Timestamp(cfg.val_end).normalize()
    if not (train_start_ts <= train_end_ts < val_start_ts <= val_end_ts):
        raise ValueError("Invalid chronological split boundaries: train_end must strictly precede val_start.")

    scorable_all, _ = evaluate_ml_scorability(work, cfg)
    train_mask = (work["date"] >= train_start_ts) & (work["date"] <= train_end_ts) & scorable_all
    val_mask = (work["date"] >= val_start_ts) & (work["date"] <= val_end_ts) & scorable_all

    train_df = work.loc[train_mask].reset_index(drop=True)
    if train_df.empty:
        raise ValueError(f"Zero scorable training rows found inside [{cfg.train_start}, {cfg.train_end}].")

    X_train, _, _ = extract_ml_predictor_matrix(train_df, cfg.predictor_columns)
    # Require finite training rows on at least core columns (all-NaN column cannot fit imputer cleanly)
    if np.isnan(X_train).all(axis=0).any():
        bad_cols = [cfg.predictor_columns[i] for i in np.flatnonzero(np.isnan(X_train).all(axis=0))]
        raise ValueError(f"Training matrix has all-NaN predictor column(s): {bad_cols}")

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        pipe = _build_unfitted_iforest_pipeline(cfg)
        pipe.fit(X_train)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    dt = time.perf_counter() - t0

    imputer: SimpleImputer = pipe.named_steps["imputer"]
    scaler: RobustScaler = pipe.named_steps["scaler"]
    indicator_indices = (
        [int(i) for i in imputer.indicator_.features_.tolist()]
        if getattr(imputer, "indicator_", None) is not None
        else []
    )
    preproc_meta = {
        "imputer_strategy": "median",
        "imputer_add_indicator": True,
        "train_medians": [float(v) for v in imputer.statistics_.tolist()],
        "missing_indicator_feature_indices": indicator_indices,
        "missing_indicator_feature_names": [cfg.predictor_columns[i] for i in indicator_indices],
        "scaler": "RobustScaler",
        "scaler_center": [float(v) for v in scaler.center_.tolist()],
        "scaler_scale": [float(v) for v in scaler.scale_.tolist()],
        "input_dtype": "float32",
    }

    fingerprint = _compute_training_fingerprint(train_df, X_train, cfg)
    return TrainedAnomalyModelBundle(
        config=cfg,
        pipeline=pipe,
        predictor_columns=cfg.predictor_columns,
        train_rows=int(len(train_df)),
        val_rows=int(val_mask.sum()),
        training_data_fingerprint=fingerprint,
        preprocessing_metadata=preproc_meta,
        fit_runtime_seconds=round(dt, 4),
        peak_traced_mb=round(peak_bytes / (1024 * 1024), 2),
    )


def _derive_supporting_feature_direction(
    df: pd.DataFrame,
    scorable_mask: np.ndarray,
    binary_anomaly: np.ndarray,
    *,
    dev_threshold: float = 0.75,
) -> np.ndarray:
    """Attach purely contextual marginal feature-shift evidence on flagged rows; never alters raw IF meaning."""
    out = np.full(len(df), None, dtype=object)
    flagged_idx = np.flatnonzero(scorable_mask & binary_anomaly)
    if flagged_idx.size == 0:
        return out

    bio_dev = pd.to_numeric(df.get("bio_log1p_dev_28d", np.nan), errors="coerce").to_numpy(dtype=np.float64)
    demo_dev = pd.to_numeric(df.get("demo_log1p_dev_28d", np.nan), errors="coerce").to_numpy(dtype=np.float64)
    for idx in flagged_idx:
        tags: list[str] = []
        b = bio_dev[idx]
        d = demo_dev[idx]
        if np.isfinite(b) and abs(b) >= dev_threshold:
            tags.append(f"bio_dev:{'+' if b > 0 else '-'}{abs(b):.2f}")
        if np.isfinite(d) and abs(d) >= dev_threshold:
            tags.append(f"demo_dev:{'+' if d > 0 else '-'}{abs(d):.2f}")
        out[idx] = "|".join(tags) if tags else "multivariate_joint_only"
    return out


def score_isolation_forest(
    feature_df: pd.DataFrame,
    bundle: TrainedAnomalyModelBundle,
    *,
    artifact_reference: str = "in_memory_unserialized",
    allow_december: bool = False,
) -> pd.DataFrame:
    """Score observations with verified trained Isolation Forest preserving missingness and zero invention of direction."""
    cfg = bundle.config
    _validate_feature_configuration(cfg, feature_df)
    work = _validate_chronological_frame(feature_df, allow_december=allow_december)

    n = len(work)
    scorable_mask, unscorable_reasons = evaluate_ml_scorability(work, cfg)
    X_all, miss_tags, miss_cnt = extract_ml_predictor_matrix(work, bundle.predictor_columns)

    dec_scores = np.full(n, np.nan, dtype=np.float64)
    raw_samples = np.full(n, np.nan, dtype=np.float64)
    anom_scores = np.full(n, np.nan, dtype=np.float64)
    binary_flag = np.zeros(n, dtype=bool)

    if scorable_mask.any():
        X_sc = X_all[scorable_mask]
        dec = bundle.pipeline.decision_function(X_sc)
        smp = bundle.pipeline.score_samples(X_sc)
        pred_lbl = bundle.pipeline.predict(X_sc)  # -1 = anomaly (decision_function < 0), +1 = normal
        dec_scores[scorable_mask] = dec
        raw_samples[scorable_mask] = smp
        anom_scores[scorable_mask] = -smp
        binary_flag[scorable_mask] = pred_lbl == -1

    raw_dir = np.where(scorable_mask, "UNDIRECTED_MULTIVARIATE", "NOT_SCORABLE")
    support_ev = _derive_supporting_feature_direction(work, scorable_mask, binary_flag)
    status_arr = np.where(scorable_mask, "SCORABLE", "NOT_SCORABLE")

    out = pd.DataFrame(
        {
            "geography_level": work["geography_level"].astype(str).to_numpy(),
            "geography_id": work["geography_id"].astype(str).to_numpy(),
            "observation_date": work["date"].to_numpy(),
            "model_version": cfg.model_version,
            "decision_function_score": dec_scores.astype(np.float32),
            "score_samples": raw_samples.astype(np.float32),
            "anomaly_score": anom_scores.astype(np.float32),
            "binary_anomaly_indicator": binary_flag,
            "raw_iforest_direction": raw_dir,
            "supporting_feature_direction_evidence": support_ev,
            "scoring_status": status_arr,
            "unscorable_reason": unscorable_reasons,
            "feature_configuration": cfg.feature_configuration,
            "missingness_indicators": miss_tags,
            "missing_predictor_count": miss_cnt.astype(np.int16),
            "model_artifact_reference": str(artifact_reference),
        }
    )
    return out.loc[:, list(ML_OUTPUT_COLUMNS)]


def save_anomaly_model_artifact(
    bundle: TrainedAnomalyModelBundle,
    *,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    selection_rationale: str,
) -> tuple[Path, Path, dict[str, Any]]:
    """Serialize trained Isolation Forest pipeline and write tamper-evident metadata JSON."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = bundle.config
    model_id = cfg.model_version
    model_path = out_dir / f"{model_id}.joblib"
    meta_path = out_dir / f"{model_id}.metadata.json"

    joblib.dump(bundle.pipeline, model_path, compress=3)
    art_sha = _sha256_file(model_path)

    metadata: dict[str, Any] = {
        "phase": "6.4",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_version": model_id,
        "algorithm": "sklearn.ensemble.IsolationForest",
        "feature_configuration": cfg.feature_configuration,
        "geography_level": cfg.geography_level,
        "predictor_columns": list(bundle.predictor_columns),
        "model_params": {
            "n_estimators": int(cfg.n_estimators),
            "max_samples": int(cfg.max_samples),
            "contamination": cfg.contamination,
            "random_state": int(cfg.random_state),
            "n_jobs": int(cfg.n_jobs),
        },
        "training_period": [cfg.train_start, cfg.train_end],
        "validation_period": [cfg.val_start, cfg.val_end],
        "december_data_accessed": False,
        "random_seed": int(cfg.random_state),
        "train_rows": int(bundle.train_rows),
        "val_rows": int(bundle.val_rows),
        "training_data_fingerprint": bundle.training_data_fingerprint,
        "preprocessing_metadata": bundle.preprocessing_metadata,
        "sklearn_version": sklearn.__version__,
        "fit_runtime_seconds": bundle.fit_runtime_seconds,
        "peak_traced_mb": bundle.peak_traced_mb,
        "artifact_filename": model_path.name,
        "artifact_bytes": int(model_path.stat().st_size),
        "artifact_sha256": art_sha,
        "selection_rationale": selection_rationale,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path, meta_path, metadata


def load_and_verify_anomaly_model(
    model_path: Path | str,
    *,
    metadata_path: Path | str | None = None,
    expected_sha256: str | None = None,
) -> tuple[TrainedAnomalyModelBundle, dict[str, Any]]:
    """Verify artifact existence, SHA-256 checksum, predictor schema, and zero December leakage before loading."""
    m_path = Path(model_path)
    j_path = Path(metadata_path) if metadata_path is not None else m_path.with_suffix(".metadata.json")
    if not m_path.is_file():
        raise FileNotFoundError(f"Anomaly model artifact missing at {m_path}")
    if not j_path.is_file():
        raise FileNotFoundError(f"Anomaly model metadata missing at {j_path}")

    meta = json.loads(j_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(m_path)
    if actual_sha != str(meta.get("artifact_sha256")):
        raise ValueError(
            f"SHA-256 mismatch for {m_path.name}: metadata={meta.get('artifact_sha256')}, actual={actual_sha}"
        )
    if expected_sha256 is not None and actual_sha != str(expected_sha256):
        raise ValueError(f"SHA-256 mismatch vs expected digest: expected={expected_sha256}, actual={actual_sha}")
    if meta.get("december_data_accessed") is not False:
        raise ValueError(f"Artifact {j_path.name} does not guarantee december_data_accessed == False.")

    feat_cfg = str(meta["feature_configuration"])
    if feat_cfg not in FEATURE_CONFIGS or tuple(meta.get("predictor_columns", ())) != FEATURE_CONFIGS[feat_cfg]:
        raise ValueError(f"Predictor schema mismatch inside {j_path.name} for config {feat_cfg!r}.")

    params = meta["model_params"]
    cfg = IsolationForestModelConfig(
        feature_configuration=feat_cfg,
        geography_level=meta["geography_level"],
        n_estimators=int(params["n_estimators"]),
        max_samples=int(params["max_samples"]),
        contamination=params["contamination"],
        random_state=int(params["random_state"]),
        n_jobs=int(params["n_jobs"]),
        train_start=str(meta["training_period"][0]),
        train_end=str(meta["training_period"][1]),
        val_start=str(meta["validation_period"][0]),
        val_end=str(meta["validation_period"][1]),
    )
    pipe = joblib.load(m_path)
    bundle = TrainedAnomalyModelBundle(
        config=cfg,
        pipeline=pipe,
        predictor_columns=tuple(meta["predictor_columns"]),
        train_rows=int(meta["train_rows"]),
        val_rows=int(meta["val_rows"]),
        training_data_fingerprint=str(meta["training_data_fingerprint"]),
        preprocessing_metadata=dict(meta["preprocessing_metadata"]),
        fit_runtime_seconds=float(meta["fit_runtime_seconds"]),
        peak_traced_mb=float(meta["peak_traced_mb"]),
    )
    return bundle, meta


def inject_synthetic_multivariate_anomalies(
    clean_val_df: pd.DataFrame,
    *,
    random_state: int = 42,
    n_each_type: int = 100,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Inject controlled synthetic perturbations into scorable validation rows for sensitivity auditing ONLY.

    Note: Synthetic detection rates measure sensitivity to hypothesized shapes, never real-world precision/recall.
    """
    rng = np.random.default_rng(random_state)
    work = clean_val_df.copy().reset_index(drop=True)
    n = len(work)
    if n < 4 * n_each_type:
        n_each_type = max(1, n // 5)

    perm = rng.permutation(n)
    labels = np.zeros(n, dtype=bool)
    anom_types = np.full(n, "normal", dtype=object)

    # 1. Joint volume spike (+4x on both bio and demo + intensity + share)
    idx_joint = perm[:n_each_type]
    shift_joint = np.float32(np.log(4.0))
    for col in ("bio_log1p_dev_28d", "demo_log1p_dev_28d", "bio_per_active_pincode_log1p_dev_28d", "demo_per_active_pincode_log1p_dev_28d"):
        if col in work.columns:
            work.loc[idx_joint, col] = work.loc[idx_joint, col] + shift_joint
    labels[idx_joint] = True
    anom_types[idx_joint] = "joint_spike_4x"

    # 2. Severe drop (-85%, ~ -1.90 in log1p)
    idx_drop = perm[n_each_type : 2 * n_each_type]
    shift_drop = np.float32(np.log(0.15))
    for col in ("bio_log1p_dev_28d", "demo_log1p_dev_28d", "bio_per_active_pincode_log1p_dev_28d", "demo_per_active_pincode_log1p_dev_28d"):
        if col in work.columns:
            work.loc[idx_drop, col] = work.loc[idx_drop, col] + shift_drop
    labels[idx_drop] = True
    anom_types[idx_drop] = "joint_drop_85pct"

    # 3. Cross-category decoupling (bio jumps +5x while demo stays baseline -> strong cross_bio_to_demo shift)
    idx_cross = perm[2 * n_each_type : 3 * n_each_type]
    shift_5x = np.float32(np.log(5.0))
    for col in ("bio_log1p_dev_28d", "bio_per_active_pincode_log1p_dev_28d", "cross_bio_to_demo_log_ratio_dev_28d", "bio_district_share_log1p_dev_28d"):
        if col in work.columns:
            work.loc[idx_cross, col] = work.loc[idx_cross, col] + shift_5x
    labels[idx_cross] = True
    anom_types[idx_cross] = "cross_decouple_bio_5x"

    return work, labels, anom_types


def evaluate_cross_cutoff_stability(
    feature_df: pd.DataFrame,
    *,
    config_template: IsolationForestModelConfig,
    cutoffs: Sequence[str] = ("2025-11-02", "2025-11-09"),
    eval_start: str = DEFAULT_VAL_START,
    eval_end: str = DEFAULT_VAL_END,
) -> dict[str, Any]:
    """Compare score rank stability (Spearman rho) and top-K Jaccard overlap across training cutoffs."""
    if len(cutoffs) < 2:
        raise ValueError("Need at least two chronological cutoffs for stability evaluation.")

    eval_slice = feature_df.loc[
        (feature_df["date"] >= pd.Timestamp(eval_start))
        & (feature_df["date"] <= pd.Timestamp(eval_end))
    ].reset_index(drop=True)

    scores_by_cutoff: dict[str, np.ndarray] = {}
    scorable_ref: np.ndarray | None = None
    for c_str in cutoffs:
        c_cfg = IsolationForestModelConfig(
            feature_configuration=config_template.feature_configuration,
            geography_level=config_template.geography_level,
            n_estimators=config_template.n_estimators,
            max_samples=config_template.max_samples,
            contamination=config_template.contamination,
            random_state=config_template.random_state,
            n_jobs=1,
            train_start=config_template.train_start,
            train_end=c_str,
            val_start=eval_start,
            val_end=eval_end,
        )
        b = train_isolation_forest(feature_df, config=c_cfg)
        sc = score_isolation_forest(eval_slice, b)
        mask = (sc["scoring_status"] == "SCORABLE").to_numpy(dtype=bool)
        if scorable_ref is None:
            scorable_ref = mask
        scores_by_cutoff[c_str] = sc["anomaly_score"].to_numpy(dtype=np.float64)

    assert scorable_ref is not None
    c1, c2 = str(cutoffs[0]), str(cutoffs[1])
    s1 = scores_by_cutoff[c1][scorable_ref]
    s2 = scores_by_cutoff[c2][scorable_ref]
    rho, _ = spearmanr(s1, s2)

    jaccard_summary: dict[str, float] = {}
    for pct in (1.0, 2.0, 5.0):
        thr1 = np.percentile(s1, 100.0 - pct)
        thr2 = np.percentile(s2, 100.0 - pct)
        f1 = s1 >= thr1
        f2 = s2 >= thr2
        union = int(np.sum(f1 | f2))
        inter = int(np.sum(f1 & f2))
        jaccard_summary[f"top_{pct:.0f}pct_jaccard"] = round(inter / union, 4) if union > 0 else 1.0

    return {
        "cutoffs_compared": [c1, c2],
        "n_common_scorable": int(scorable_ref.sum()),
        "spearman_rho": round(float(rho), 4),
        **jaccard_summary,
    }
