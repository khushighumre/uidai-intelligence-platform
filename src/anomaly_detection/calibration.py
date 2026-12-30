"""Chronological detector evaluation and empirical threshold calibration (Phase 6.5).

Evaluates all four statistical detectors (`rolling_median_mad`, `weekday_stratified_mad`,
`cusum_persistent_shift`, `two_window_median_shift`) and both Isolation Forest artifacts
(`district` and `state`) strictly on pre-December data (`2025-09-01`..`2025-11-09`
calibration fit; `2025-11-10`..`2025-11-29` validation). December (`>= 2025-12-01`)
is strictly inaccessible during calibration (`DataPreparationError`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from src.anomaly_detection.data_prep import (
    APPROVED_DEV_START_DATE,
    HELD_OUT_DECEMBER_START,
    DataPreparationError,
)
from src.anomaly_detection.feature_builder import APPLICABLE_ANOMALY_TARGETS
from src.anomaly_detection.ml_detectors import (
    TrainedAnomalyModelBundle,
    evaluate_cross_cutoff_stability,
    load_and_verify_anomaly_model,
    score_isolation_forest,
)
from src.anomaly_detection.statistical_detectors import (
    CUSUMConfig,
    RollingMADConfig,
    TwoWindowShiftConfig,
    WeekdayMADConfig,
    run_statistical_detectors,
)

DEFAULT_CALIBRATION_START = "2025-09-01"
DEFAULT_SETTLED_CALIBRATION_START = "2025-10-01"
DEFAULT_CALIBRATION_END = "2025-11-09"
DEFAULT_VALIDATION_START = "2025-11-10"
DEFAULT_VALIDATION_END = "2025-11-29"

DEFAULT_DISTRICT_MODEL_PATH = Path(
    "experiments/phase6/anomaly_models/district__dual_update_core__iforest_c0p02_s42_v1.joblib"
)
DEFAULT_STATE_MODEL_PATH = Path(
    "experiments/phase6/anomaly_models/state__state_dual_update__iforest_c0p02_s42_v1.joblib"
)
DEFAULT_PHASE6_5_CONFIG_PATH = Path("configs/phase6/phase6_5_anomaly_calibration.yaml")
DEFAULT_CALIBRATION_OUT_DIR = Path("experiments/phase6/calibration")

CANONICAL_STAT_DETECTORS: tuple[str, ...] = (
    "rolling_median_mad",
    "weekday_stratified_mad",
    "cusum_persistent_shift",
    "two_window_median_shift",
)

# 101 quantile grid + fine upper tail knots for deterministic empirical CDF normalization
CDF_PROBABILITY_GRID: tuple[float, ...] = tuple(
    sorted(
        {
            *[round(p, 4) for p in np.linspace(0.0, 0.99, 100).tolist()],
            0.9925,
            0.995,
            0.9975,
            0.999,
            1.0,
        }
    )
)


@dataclass(frozen=True)
class CalibrationConfig:
    """Strict chronological calibration & validation configuration (zero December access)."""

    cal_start: str = DEFAULT_CALIBRATION_START
    settled_start: str = DEFAULT_SETTLED_CALIBRATION_START
    cal_end: str = DEFAULT_CALIBRATION_END
    val_start: str = DEFAULT_VALIDATION_START
    val_end: str = DEFAULT_VALIDATION_END
    min_obs_dow_audit: int = 2
    exploratory_budget_min: float = 0.01
    exploratory_budget_max: float = 0.02
    rolling_config: RollingMADConfig = RollingMADConfig(scale="raw")
    weekday_config: WeekdayMADConfig = WeekdayMADConfig(scale="raw", min_obs_dow=2)
    cusum_config: CUSUMConfig = CUSUMConfig()
    two_window_config: TwoWindowShiftConfig = TwoWindowShiftConfig()


def validate_pre_december_dates(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    allow_december: bool = False,
) -> pd.DataFrame:
    """Reject any December 2025 or pre-September 2025 rows during calibration/validation."""
    if df.empty:
        return df.copy()
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="raise").dt.normalize()
    if not allow_december and (work[date_col] >= pd.Timestamp(HELD_OUT_DECEMBER_START)).any():
        raise DataPreparationError(
            "December 2025 rows detected; held-out December data is strictly inaccessible during Phase 6.5 calibration."
        )
    if (work[date_col] < pd.Timestamp(APPROVED_DEV_START_DATE)).any():
        raise DataPreparationError(
            f"Pre-{APPROVED_DEV_START_DATE} rows detected; sparse snapshot regime cannot enter anomaly calibration."
        )
    return work


def compute_empirical_cdf_knots(
    scores: np.ndarray,
    probs: Sequence[float] = CDF_PROBABILITY_GRID,
) -> dict[str, list[float]]:
    """Build monotone empirical quantile lookup table strictly from finite training-period magnitudes."""
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Cannot build empirical CDF knots from empty/non-finite calibration score array.")
    p_arr = np.asarray(probs, dtype=np.float64)
    q_arr = np.quantile(arr, p_arr, method="linear")
    # Ensure strict non-decreasing knots for deterministic np.interp
    q_arr = np.maximum.accumulate(q_arr)
    return {
        "probs": [round(float(p), 6) for p in p_arr.tolist()],
        "values": [round(float(v), 6) for v in q_arr.tolist()],
    }


def interpolate_empirical_percentile(
    magnitudes: np.ndarray,
    cdf_knots: Mapping[str, Sequence[float]],
) -> np.ndarray:
    """Map non-negative anomaly score magnitudes onto [0.0, 1.0] empirical calibration percentiles."""
    arr = np.asarray(magnitudes, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if not valid.any():
        return out
    xp = np.asarray(cdf_knots["values"], dtype=np.float64)
    fp = np.asarray(cdf_knots["probs"], dtype=np.float64)
    # Clamping: values <= xp[0] map to 0.0, values >= xp[-1] map to 1.0
    out[valid] = np.interp(arr[valid], xp, fp, left=0.0, right=1.0)
    return np.clip(out, 0.0, 1.0)


def fit_detector_calibration_reference(
    stat_outputs_by_grain: Mapping[str, pd.DataFrame],
    iforest_outputs_by_grain: Mapping[str, pd.DataFrame],
    *,
    config: CalibrationConfig = CalibrationConfig(),
    iforest_metadata_by_grain: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fit empirical CDF references and threshold summary strictly on `[cal_start, cal_end]`."""
    cal_start_ts = pd.Timestamp(config.cal_start).normalize()
    settled_ts = pd.Timestamp(config.settled_start).normalize()
    cal_end_ts = pd.Timestamp(config.cal_end).normalize()
    val_start_ts = pd.Timestamp(config.val_start).normalize()
    val_end_ts = pd.Timestamp(config.val_end).normalize()
    if not (cal_start_ts <= settled_ts <= cal_end_ts < val_start_ts <= val_end_ts):
        raise ValueError("Invalid chronological split ordering for Phase 6.5 calibration.")

    # Verify zero December data exists in any frame
    for grain, df in stat_outputs_by_grain.items():
        validate_pre_december_dates(df, date_col="observation_date", allow_december=False)
        if df["geography_level"].nunique() > 1 or (
            not df.empty and df["geography_level"].iloc[0] != grain
        ):
            raise ValueError(f"Grain separation violated in statistical output frame for {grain!r}.")
    for grain, df in iforest_outputs_by_grain.items():
        validate_pre_december_dates(df, date_col="observation_date", allow_december=False)
        if df["geography_level"].nunique() > 1 or (
            not df.empty and df["geography_level"].iloc[0] != grain
        ):
            raise ValueError(f"Grain separation violated in Isolation Forest output frame for {grain!r}.")

    stat_cdfs: dict[str, dict[str, dict[str, Any]]] = {}
    iforest_cdfs: dict[str, dict[str, Any]] = {}
    evaluation_rows: list[dict[str, Any]] = []

    for grain in sorted(stat_outputs_by_grain.keys()):
        st_df = stat_outputs_by_grain[grain].copy()
        st_df["observation_date"] = pd.to_datetime(st_df["observation_date"]).dt.normalize()
        stat_cdfs[grain] = {}

        for (target_name, det_name), grp in st_df.groupby(["target_name", "detector_name"]):
            sc_col = grp["scorability_status"] == "SCORABLE"
            cal_mask = sc_col & (grp["observation_date"] >= cal_start_ts) & (grp["observation_date"] <= cal_end_ts)
            set_mask = sc_col & (grp["observation_date"] >= settled_ts) & (grp["observation_date"] <= cal_end_ts)
            val_mask = sc_col & (grp["observation_date"] >= val_start_ts) & (grp["observation_date"] <= val_end_ts)

            cal_abs = np.abs(grp.loc[cal_mask, "signed_anomaly_score"].to_numpy(dtype=np.float64))
            set_abs = np.abs(grp.loc[set_mask, "signed_anomaly_score"].to_numpy(dtype=np.float64))
            val_abs = np.abs(grp.loc[val_mask, "signed_anomaly_score"].to_numpy(dtype=np.float64))

            if cal_abs.size == 0:
                raise ValueError(f"Zero scorable calibration rows for ({grain}, {target_name}, {det_name}).")

            cdf_knots = compute_empirical_cdf_knots(cal_abs)
            # Hybrid operational thresholds balance empirical tail stability with physical robustness floors
            q95_cal, q98_cal, q99_cal, qmax_cal = np.quantile(cal_abs, [0.95, 0.98, 0.99, 1.0])
            q95_set, q98_set, q99_set = (
                np.quantile(set_abs, [0.95, 0.98, 0.99]) if set_abs.size > 0 else (q95_cal, q98_cal, q99_cal)
            )
            q50_val, q95_val, q98_val, q99_val, qmax_val = (
                np.quantile(val_abs, [0.50, 0.95, 0.98, 0.99, 1.0]) if val_abs.size > 0 else (np.nan,) * 5
            )

            key = f"{target_name}::{det_name}"
            stat_cdfs[grain][key] = {
                "grain": grain,
                "target_name": target_name,
                "detector_name": det_name,
                "cal_scorable_count": int(cal_abs.size),
                "settled_scorable_count": int(set_abs.size),
                "val_scorable_count": int(val_abs.size),
                "cdf_knots": cdf_knots,
                "cal_quantiles": {
                    "q95": round(float(q95_cal), 4),
                    "q98": round(float(q98_cal), 4),
                    "q99": round(float(q99_cal), 4),
                    "max": round(float(qmax_cal), 4),
                },
                "settled_quantiles": {
                    "q95": round(float(q95_set), 4),
                    "q98": round(float(q98_set), 4),
                    "q99": round(float(q99_set), 4),
                },
            }

            val_all_grp = grp[(grp["observation_date"] >= val_start_ts) & (grp["observation_date"] <= val_end_ts)]
            val_sc_grp = val_all_grp[val_all_grp["scorability_status"] == "SCORABLE"]
            un_counts = val_all_grp.loc[val_all_grp["scorability_status"] != "SCORABLE", "unscorable_reason"].value_counts().to_dict()
            evaluation_rows.append(
                {
                    "grain": grain,
                    "target_name": target_name,
                    "detector_name": det_name,
                    "cal_total_rows": int(((grp["observation_date"] >= cal_start_ts) & (grp["observation_date"] <= cal_end_ts)).sum()),
                    "cal_scorable_rows": int(cal_abs.size),
                    "val_total_rows": int(len(val_all_grp)),
                    "val_scorable_rows": int(len(val_sc_grp)),
                    "val_scorable_pct": round(100.0 * len(val_sc_grp) / max(1, len(val_all_grp)), 2),
                    "val_unscorable_reasons": json.dumps(un_counts, sort_keys=True),
                    "val_default_high_count": int((val_sc_grp["anomaly_direction"] == "HIGH").sum()),
                    "val_default_low_count": int((val_sc_grp["anomaly_direction"] == "LOW").sum()),
                    "cal_abs_q95": round(float(q95_cal), 4),
                    "cal_abs_q98": round(float(q98_cal), 4),
                    "cal_abs_q99": round(float(q99_cal), 4),
                    "settled_abs_q98": round(float(q98_set), 4),
                    "val_abs_q50": round(float(q50_val), 4),
                    "val_abs_q95": round(float(q95_val), 4),
                    "val_abs_q98": round(float(q98_val), 4),
                    "val_abs_q99": round(float(q99_val), 4),
                    "val_abs_max": round(float(qmax_val), 4),
                    "val_pct_above_cal_q98": round(100.0 * float(np.mean(val_abs > q98_cal)), 2) if val_abs.size else np.nan,
                    "val_pct_above_settled_q98": round(100.0 * float(np.mean(val_abs > q98_set)), 2) if val_abs.size else np.nan,
                }
            )

    for grain in sorted(iforest_outputs_by_grain.keys()):
        if_df = iforest_outputs_by_grain[grain].copy()
        if_df["observation_date"] = pd.to_datetime(if_df["observation_date"]).dt.normalize()
        sc_col = if_df["scoring_status"] == "SCORABLE"
        cal_mask = sc_col & (if_df["observation_date"] >= cal_start_ts) & (if_df["observation_date"] <= cal_end_ts)
        set_mask = sc_col & (if_df["observation_date"] >= settled_ts) & (if_df["observation_date"] <= cal_end_ts)
        val_mask = sc_col & (if_df["observation_date"] >= val_start_ts) & (if_df["observation_date"] <= val_end_ts)

        cal_scores = if_df.loc[cal_mask, "anomaly_score"].to_numpy(dtype=np.float64)
        set_scores = if_df.loc[set_mask, "anomaly_score"].to_numpy(dtype=np.float64)
        val_scores = if_df.loc[val_mask, "anomaly_score"].to_numpy(dtype=np.float64)
        if cal_scores.size == 0:
            raise ValueError(f"Zero scorable Isolation Forest calibration rows for {grain!r}.")

        cdf_knots = compute_empirical_cdf_knots(cal_scores)
        q95_cal, q98_cal, q99_cal, qmax_cal = np.quantile(cal_scores, [0.95, 0.98, 0.99, 1.0])
        q95_set, q98_set, q99_set = (
            np.quantile(set_scores, [0.95, 0.98, 0.99]) if set_scores.size > 0 else (q95_cal, q98_cal, q99_cal)
        )
        q50_val, q95_val, q98_val, q99_val, qmax_val = (
            np.quantile(val_scores, [0.50, 0.95, 0.98, 0.99, 1.0]) if val_scores.size > 0 else (np.nan,) * 5
        )

        meta_ref = dict(iforest_metadata_by_grain.get(grain, {})) if iforest_metadata_by_grain else {}
        iforest_cdfs[grain] = {
            "grain": grain,
            "target_scope": "dual_update_bio_demo",
            "model_version": str(if_df["model_version"].dropna().iloc[0]),
            "artifact_sha256": meta_ref.get("artifact_sha256"),
            "cal_scorable_count": int(cal_scores.size),
            "val_scorable_count": int(val_scores.size),
            "cdf_knots": cdf_knots,
            "cal_quantiles": {
                "q95": round(float(q95_cal), 4),
                "q98": round(float(q98_cal), 4),
                "q99": round(float(q99_cal), 4),
                "max": round(float(qmax_cal), 4),
            },
            "settled_quantiles": {
                "q95": round(float(q95_set), 4),
                "q98": round(float(q98_set), 4),
                "q99": round(float(q99_set), 4),
            },
        }

        val_all_if = if_df[(if_df["observation_date"] >= val_start_ts) & (if_df["observation_date"] <= val_end_ts)]
        val_sc_if = val_all_if[val_all_if["scoring_status"] == "SCORABLE"]
        un_counts = val_all_if.loc[val_all_if["scoring_status"] != "SCORABLE", "unscorable_reason"].value_counts().to_dict()
        evaluation_rows.append(
            {
                "grain": grain,
                "target_name": "dual_update_bio_demo",
                "detector_name": "isolation_forest",
                "cal_total_rows": int(((if_df["observation_date"] >= cal_start_ts) & (if_df["observation_date"] <= cal_end_ts)).sum()),
                "cal_scorable_rows": int(cal_scores.size),
                "val_total_rows": int(len(val_all_if)),
                "val_scorable_rows": int(len(val_sc_if)),
                "val_scorable_pct": round(100.0 * len(val_sc_if) / max(1, len(val_all_if)), 2),
                "val_unscorable_reasons": json.dumps(un_counts, sort_keys=True),
                "val_default_high_count": int(val_sc_if["binary_anomaly_indicator"].sum()),
                "val_default_low_count": 0,  # IF is UNDIRECTED_MULTIVARIATE
                "cal_abs_q95": round(float(q95_cal), 4),
                "cal_abs_q98": round(float(q98_cal), 4),
                "cal_abs_q99": round(float(q99_cal), 4),
                "settled_abs_q98": round(float(q98_set), 4),
                "val_abs_q50": round(float(q50_val), 4),
                "val_abs_q95": round(float(q95_val), 4),
                "val_abs_q98": round(float(q98_val), 4),
                "val_abs_q99": round(float(q99_val), 4),
                "val_abs_max": round(float(qmax_val), 4),
                "val_pct_above_cal_q98": round(100.0 * float(np.mean(val_scores > q98_cal)), 2) if val_scores.size else np.nan,
                "val_pct_above_settled_q98": round(100.0 * float(np.mean(val_scores > q98_set)), 2) if val_scores.size else np.nan,
            }
        )

    return {
        "phase": "6.5",
        "december_data_accessed": False,
        "windows": {
            "calibration_train": [config.cal_start, config.cal_end],
            "calibration_settled_ref": [config.settled_start, config.cal_end],
            "validation": [config.val_start, config.val_end],
            "held_out_locked": ["2025-12-01", "2025-12-31"],
        },
        "statistical_cdfs": stat_cdfs,
        "iforest_cdfs": iforest_cdfs,
        "evaluation_summary": evaluation_rows,
    }


def compute_detector_agreement_matrix(
    stat_df: pd.DataFrame,
    iforest_df: pd.DataFrame,
    *,
    target_name: str,
    start_date: str = DEFAULT_VALIDATION_START,
    end_date: str = DEFAULT_VALIDATION_END,
) -> pd.DataFrame:
    """Compute pairwise Spearman correlation across detector absolute magnitudes on common scorable rows."""
    validate_pre_december_dates(stat_df, date_col="observation_date", allow_december=False)
    validate_pre_december_dates(iforest_df, date_col="observation_date", allow_december=False)
    s_ts, e_ts = pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize()

    sub = stat_df.loc[
        (pd.to_datetime(stat_df["observation_date"]).dt.normalize() >= s_ts)
        & (pd.to_datetime(stat_df["observation_date"]).dt.normalize() <= e_ts)
        & (stat_df["target_name"] == target_name)
        & (stat_df["scorability_status"] == "SCORABLE")
    ].copy()
    sub["observation_date"] = pd.to_datetime(sub["observation_date"]).dt.normalize()
    piv = sub.pivot(index=["geography_id", "observation_date"], columns="detector_name", values="signed_anomaly_score").abs()

    if target_name in ("total_bio", "total_demo"):
        if_sub = iforest_df.loc[
            (pd.to_datetime(iforest_df["observation_date"]).dt.normalize() >= s_ts)
            & (pd.to_datetime(iforest_df["observation_date"]).dt.normalize() <= e_ts)
            & (iforest_df["scoring_status"] == "SCORABLE")
        ].copy()
        if_sub["observation_date"] = pd.to_datetime(if_sub["observation_date"]).dt.normalize()
        piv["isolation_forest"] = if_sub.set_index(["geography_id", "observation_date"])["anomaly_score"]

    common = piv.dropna()
    if len(common) < 3:
        return pd.DataFrame(index=piv.columns, columns=piv.columns, dtype=np.float64)
    return common.corr(method="spearman").round(4)


def investigate_state_iforest_zero_alerts(
    state_feature_df: pd.DataFrame,
    state_iforest_df: pd.DataFrame,
    state_bundle: TrainedAnomalyModelBundle,
    *,
    cal_end: str = DEFAULT_CALIBRATION_END,
    val_start: str = DEFAULT_VALIDATION_START,
    val_end: str = DEFAULT_VALIDATION_END,
) -> dict[str, Any]:
    """Quantify exactly why state Isolation Forest yielded 0 alerts at contamination=0.02 in validation."""
    validate_pre_december_dates(state_feature_df, date_col="date", allow_december=False)
    validate_pre_december_dates(state_iforest_df, date_col="observation_date", allow_december=False)

    sf = state_iforest_df.copy()
    sf["observation_date"] = pd.to_datetime(sf["observation_date"]).dt.normalize()
    sc = sf["scoring_status"] == "SCORABLE"
    tr = sf[sc & (sf["observation_date"] <= pd.Timestamp(cal_end))].copy()
    va = sf[sc & (sf["observation_date"] >= pd.Timestamp(val_start)) & (sf["observation_date"] <= pd.Timestamp(val_end))].copy()

    tr_flagged = tr[tr["binary_anomaly_indicator"]]
    tr_feat_sub = state_feature_df.merge(
        tr[["geography_id", "observation_date"]],
        left_on=["geography_id", "date"],
        right_on=["geography_id", "observation_date"],
    )
    va_feat_sub = state_feature_df.merge(
        va[["geography_id", "observation_date"]],
        left_on=["geography_id", "date"],
        right_on=["geography_id", "observation_date"],
    )

    dispersion_shift: list[dict[str, Any]] = []
    for col in state_bundle.predictor_columns:
        if col == "is_weekend":
            continue
        tr_vals = pd.to_numeric(tr_feat_sub[col], errors="coerce").to_numpy(dtype=np.float64)
        va_vals = pd.to_numeric(va_feat_sub[col], errors="coerce").to_numpy(dtype=np.float64)
        dispersion_shift.append(
            {
                "predictor": col,
                "train_abs_q98": round(float(np.nanquantile(np.abs(tr_vals), 0.98)), 4),
                "val_abs_q98": round(float(np.nanquantile(np.abs(va_vals), 0.98)), 4),
                "train_nan_count": int(np.isnan(tr_vals).sum()),
                "val_nan_count": int(np.isnan(va_vals).sum()),
            }
        )

    offset_val = float(state_bundle.pipeline.named_steps["iforest"].offset_)
    cutoff_score = -offset_val
    return {
        "model_version": state_bundle.config.model_version,
        "train_scorable_rows": int(len(tr)),
        "val_scorable_rows": int(len(va)),
        "train_flagged_count": int(len(tr_flagged)),
        "train_flagged_rate_pct": round(100.0 * len(tr_flagged) / max(1, len(tr)), 2),
        "train_flagged_months": {
            str(k): int(v)
            for k, v in tr_flagged["observation_date"].dt.strftime("%Y-%m").value_counts().to_dict().items()
        },
        "train_flagged_with_missing_dow": int((tr_flagged["missing_predictor_count"] > 0).sum()),
        "iforest_offset": round(offset_val, 4),
        "anomaly_score_threshold": round(cutoff_score, 4),
        "val_min_decision_function": round(float(va["decision_function_score"].min()), 4) if not va.empty else None,
        "val_max_anomaly_score": round(float(va["anomaly_score"].max()), 4) if not va.empty else None,
        "val_flagged_count": int(va["binary_anomaly_indicator"].sum()),
        "val_above_cal_q95_watch": int((va["anomaly_score"] >= float(np.quantile(tr["anomaly_score"], 0.95))).sum()),
        "top_validation_rows": va.sort_values("anomaly_score", ascending=False)[
            ["geography_id", "observation_date", "anomaly_score", "decision_function_score"]
        ]
        .head(5)
        .assign(observation_date=lambda d: d["observation_date"].dt.strftime("%Y-%m-%d"))
        .to_dict(orient="records"),
        "feature_tail_compression": dispersion_shift,
    }


def save_calibration_outputs(
    cal_artifact: Mapping[str, Any],
    policy_config: Mapping[str, Any],
    *,
    config_path: Path | str = DEFAULT_PHASE6_5_CONFIG_PATH,
    out_dir: Path | str = DEFAULT_CALIBRATION_OUT_DIR,
) -> tuple[Path, Path, Path]:
    """Persist versioned YAML configuration, calibration CDF/metadata JSON, and detector summary CSV."""
    cfg_p = Path(config_path)
    cfg_p.parent.mkdir(parents=True, exist_ok=True)
    cfg_p.write_text(yaml.safe_dump(dict(policy_config), sort_keys=False), encoding="utf-8")

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(cal_artifact["evaluation_summary"])
    csv_path = out_p / "phase6_5_detector_evaluation_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    cfg_sha = hashlib.sha256(cfg_p.read_bytes()).hexdigest()
    meta_payload = {
        **cal_artifact,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(cfg_p).replace("\\", "/"),
        "config_sha256": cfg_sha,
    }
    json_path = out_p / "phase6_5_calibration_reference.json"
    json_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return cfg_p, json_path, csv_path


def load_phase6_5_calibration_reference(
    json_path: Path | str = DEFAULT_CALIBRATION_OUT_DIR / "phase6_5_calibration_reference.json",
) -> dict[str, Any]:
    """Load persisted Phase 6.5 calibration reference and verify zero December contamination."""
    p = Path(json_path)
    if not p.is_file():
        raise FileNotFoundError(f"Calibration reference JSON missing at {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("december_data_accessed") is not False:
        raise ValueError(f"Calibration reference {p.name} does not certify december_data_accessed == False.")
    return data
