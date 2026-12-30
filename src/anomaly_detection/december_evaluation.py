"""Locked December 2025 Holdout Anomaly Evaluation (Phase 6.6).

Consumes ONLY the frozen Phase 6.4 Isolation Forest `.joblib` artifacts, frozen
Phase 6.5 YAML calibration policy (`configs/phase6/phase6_5_anomaly_calibration.yaml`),
and frozen Phase 6.5 empirical CDF reference (`phase6_5_calibration_reference.json`)
to evaluate December 1-31, 2025 strictly out-of-sample without modifying or refitting
any Phase 6.1-6.5 module, model, scaler, CDF, or threshold.
"""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.anomaly_detection.calibration import (
    DEFAULT_CALIBRATION_OUT_DIR,
    DEFAULT_DISTRICT_MODEL_PATH,
    DEFAULT_PHASE6_5_CONFIG_PATH,
    DEFAULT_STATE_MODEL_PATH,
    load_phase6_5_calibration_reference,
)
from src.anomaly_detection.data_prep import (
    APPROVED_DEV_START_DATE,
    DEFAULT_DISTRICT_PARQUET,
    DEFAULT_ELIGIBILITY_CSV,
    DEFAULT_STATE_PARQUET,
    DISTRICT_SELECT_COLUMNS,
    FORBIDDEN_FULL_PERIOD_COLUMNS,
    STATE_SELECT_COLUMNS,
    DataPreparationError,
    load_cohort_eligibility_table,
)
from src.anomaly_detection.feature_builder import (
    APPLICABLE_ANOMALY_TARGETS,
    CausalFeatureConfig,
    _build_per_unit_causal_features,
)
from src.anomaly_detection.geo_aggregator import (
    GeoAggregationConfig,
    aggregate_district_alerts,
    aggregate_source_conditioned_summary,
    aggregate_state_alerts_and_regional_events,
)
from src.anomaly_detection.ml_detectors import (
    TrainedAnomalyModelBundle,
    load_and_verify_anomaly_model,
    score_isolation_forest,
)
from src.anomaly_detection.scoring import ScoringConfig, score_target_with_calibration
from src.anomaly_detection.severity import SeverityConfig, classify_operational_severity
from src.anomaly_detection.statistical_detectors import (
    CUSUMConfig,
    RollingMADConfig,
    TwoWindowShiftConfig,
    WeekdayMADConfig,
    run_statistical_detectors,
)

LOCKED_EVAL_START_DATE = "2025-12-01"
LOCKED_EVAL_END_DATE = "2025-12-31"
DEFAULT_DECEMBER_OUT_DIR = Path("experiments/phase6/december_evaluation")

PROTECTED_PHASE6_SOURCE_FILES: tuple[str, ...] = (
    "src/anomaly_detection/__init__.py",
    "src/anomaly_detection/data_prep.py",
    "src/anomaly_detection/feature_builder.py",
    "src/anomaly_detection/statistical_detectors.py",
    "src/anomaly_detection/ml_detectors.py",
    "src/anomaly_detection/calibration.py",
    "src/anomaly_detection/scoring.py",
    "src/anomaly_detection/severity.py",
    "src/anomaly_detection/geo_aggregator.py",
)


@dataclass(frozen=True)
class FrozenPhase6Assets:
    """Verified, immutable Phase 6.4 models and Phase 6.5 policy/calibration references."""

    config_dict: Mapping[str, Any]
    calibration_ref: Mapping[str, Any]
    district_bundle: TrainedAnomalyModelBundle
    district_meta: Mapping[str, Any]
    state_bundle: TrainedAnomalyModelBundle
    state_meta: Mapping[str, Any]
    scoring_config: ScoringConfig
    severity_config: SeverityConfig
    geo_config: GeoAggregationConfig
    integrity_manifest: Mapping[str, Any]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_phase6_preflight(
    *,
    project_root: Path | None = None,
    config_path: Path | str = DEFAULT_PHASE6_5_CONFIG_PATH,
    calibration_json_path: Path | str = DEFAULT_CALIBRATION_OUT_DIR / "phase6_5_calibration_reference.json",
    district_model_path: Path | str = DEFAULT_DISTRICT_MODEL_PATH,
    state_model_path: Path | str = DEFAULT_STATE_MODEL_PATH,
) -> FrozenPhase6Assets:
    """Strictly verify SHA-256 digests, calibration locks, and Phase 5/6 preservation before any Dec read."""
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()

    def _p(rel_or_abs: Path | str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (root / p).resolve()

    cfg_p = _p(config_path)
    cal_p = _p(calibration_json_path)
    d_mod_p = _p(district_model_path)
    s_mod_p = _p(state_model_path)
    m64_p = (d_mod_p.parent / "anomaly_model_experiment_manifest.json").resolve()
    p5_pol_p = (root / "configs" / "phase5_5_decision_policy.yaml").resolve()
    p5_man_p = (root / "experiments" / "phase5" / "ml" / "ml_validation_selection_manifest.json").resolve()

    for req in (cfg_p, cal_p, d_mod_p, s_mod_p, m64_p, p5_pol_p, p5_man_p):
        if not req.is_file():
            raise FileNotFoundError(f"Mandatory protected artifact missing before December evaluation: {req}")

    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    cal_ref = load_phase6_5_calibration_reference(cal_p)
    m64 = json.loads(m64_p.read_text(encoding="utf-8"))

    if cfg.get("phase") != "6.5" or cfg.get("december_data_accessed") is not False:
        raise ValueError("Phase 6.5 YAML policy failed preflight verification (`december_data_accessed` must be False).")
    if cfg.get("held_out_december_protocol", {}).get("calibration_locked") is not True:
        raise ValueError("Phase 6.5 YAML policy must declare `calibration_locked: true`.")

    cfg_sha = _sha256_file(cfg_p)
    if cfg_sha != str(cal_ref.get("config_sha256")):
        raise ValueError(
            f"Phase 6.5 YAML SHA-256 mismatch vs calibration reference: actual={cfg_sha}, ref={cal_ref.get('config_sha256')}"
        )

    frozen_models_cfg = cfg["held_out_december_protocol"]["frozen_models"]
    exp_dist_sha = str(frozen_models_cfg["district_sha256"])
    exp_state_sha = str(frozen_models_cfg["state_sha256"])
    if exp_dist_sha != str(m64["selected_district_model"]["artifact_sha256"]):
        raise ValueError("District model SHA-256 mismatch between YAML policy and Phase 6.4 manifest.")
    if exp_state_sha != str(m64["selected_state_model"]["artifact_sha256"]):
        raise ValueError("State model SHA-256 mismatch between YAML policy and Phase 6.4 manifest.")

    dist_bundle, dist_meta = load_and_verify_anomaly_model(d_mod_p, expected_sha256=exp_dist_sha)
    state_bundle, state_meta = load_and_verify_anomaly_model(s_mod_p, expected_sha256=exp_state_sha)

    # Confirm calibration_reference CDF model sha matches frozen artifacts
    if cal_ref["iforest_cdfs"]["district"].get("artifact_sha256") != exp_dist_sha:
        raise ValueError("Calibration reference district IF SHA-256 does not match frozen Phase 6.4 artifact.")
    if cal_ref["iforest_cdfs"]["state"].get("artifact_sha256") != exp_state_sha:
        raise ValueError("Calibration reference state IF SHA-256 does not match frozen Phase 6.4 artifact.")

    # Verify exact frozen policy parameters match unaltered rules
    dt = cfg["detector_thresholds"]
    pf = cfg["pillar_fusion"]
    sr = cfg["severity_rules"]
    ga = cfg["geographic_aggregation"]

    sc_cfg = ScoringConfig(
        weight_point=float(pf["weights"]["point"]),
        weight_shift=float(pf["weights"]["shift"]),
        weight_multivariate=float(pf["weights"]["multivariate"]),
        point_subweight_rolling=float(pf["point_subweights"]["rolling_median_mad"]),
        point_subweight_weekday=float(pf["point_subweights"]["weekday_stratified_mad"]),
        shift_subweight_cusum=float(pf["shift_subweights"]["cusum_persistent_shift"]),
        shift_subweight_two_window=float(pf["shift_subweights"]["two_window_median_shift"]),
        pillar_trigger_percentile=float(pf["pillar_trigger_percentile"]),
        detector_watch_percentile=float(dt["watch_percentile"]),
        detector_high_percentile=float(dt["high_percentile"]),
        detector_critical_percentile=float(dt["critical_percentile"]),
        detector_watch_min_abs=dict(dt["watch_min_abs_floors"]),
        detector_high_min_abs=dict(dt["high_min_abs_floors"]),
        detector_critical_min_abs=dict(dt["critical_min_abs_floors"]),
        allow_december=True,
    )
    sev_cfg = SeverityConfig(
        watch_combined_threshold=float(sr["watch_combined_threshold"]),
        high_combined_threshold=float(sr["high_combined_threshold"]),
        high_single_pillar_combined_threshold=float(sr["high_single_pillar_combined_threshold"]),
        critical_combined_threshold=float(sr["critical_combined_threshold"]),
        critical_min_corroborating_pillars=int(sr["critical_min_corroborating_pillars"]),
        critical_min_history_days=int(sr["critical_min_history_days"]),
        low_volume_median_floor=float(sr["low_volume_median_floor"]),
        allow_december=True,
    )
    geo_cfg = GeoAggregationConfig(
        min_concurrent_districts=int(ga["min_concurrent_districts"]),
        min_concurrent_district_share=float(ga["min_concurrent_district_share"]),
        min_persistent_days=int(ga["min_persistent_days"]),
        allow_december=True,
    )

    source_hashes = {rel: _sha256_file(_p(rel)) for rel in PROTECTED_PHASE6_SOURCE_FILES}
    manifest = {
        "phase": "6.6",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "preflight_status": "PASSED",
        "no_refit_verified": True,
        "frozen_policy_version": str(cfg["version"]),
        "evaluation_window": [LOCKED_EVAL_START_DATE, LOCKED_EVAL_END_DATE],
        "causal_history_context_window": [APPROVED_DEV_START_DATE, "2025-11-30"],
        "artifact_checksums": {
            "configs/phase6/phase6_5_anomaly_calibration.yaml": cfg_sha,
            "experiments/phase6/calibration/phase6_5_calibration_reference.json": _sha256_file(cal_p),
            "experiments/phase6/anomaly_models/anomaly_model_experiment_manifest.json": _sha256_file(m64_p),
            f"experiments/phase6/anomaly_models/{dist_meta['artifact_filename']}": exp_dist_sha,
            f"experiments/phase6/anomaly_models/{state_meta['artifact_filename']}": exp_state_sha,
            "configs/phase5_5_decision_policy.yaml": _sha256_file(p5_pol_p),
            "experiments/phase5/ml/ml_validation_selection_manifest.json": _sha256_file(p5_man_p),
        },
        "protected_phase6_source_hashes": source_hashes,
    }
    return FrozenPhase6Assets(
        config_dict=cfg,
        calibration_ref=cal_ref,
        district_bundle=dist_bundle,
        district_meta=dist_meta,
        state_bundle=state_bundle,
        state_meta=state_meta,
        scoring_config=sc_cfg,
        severity_config=sev_cfg,
        geo_config=geo_cfg,
        integrity_manifest=manifest,
    )


def validate_and_normalize_locked_frame(
    df: pd.DataFrame,
    *,
    geography_level: str,
    start_date: str = APPROVED_DEV_START_DATE,
    end_date: str = LOCKED_EVAL_END_DATE,
) -> pd.DataFrame:
    """Normalize Sep 1-Dec 31 panel strictly enforcing missingness invariants and no full-period leakage."""
    forbidden_hit = sorted(set(df.columns).intersection(FORBIDDEN_FULL_PERIOD_COLUMNS))
    if forbidden_hit:
        raise DataPreparationError(f"Forbidden full-period columns detected in locked evaluation frame: {forbidden_hit}")

    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.normalize()
    if not out.empty and ((out["date"] < start_ts).any() or (out["date"] > end_ts).any()):
        raise DataPreparationError(
            f"Rows outside locked evaluation span [{start_date}, {end_date}] detected."
        )

    id_cols = ["date", "state", "district"] if geography_level == "district" else ["date", "state"]
    if out.duplicated(subset=id_cols).any():
        raise DataPreparationError(f"Duplicate keys found on {id_cols} in {geography_level} locked frame.")

    out["geography_level"] = geography_level
    if geography_level == "district":
        out["geography_id"] = out["state"].astype(str) + " | " + out["district"].astype(str)
        out["parent_state"] = out["state"].astype(str)
    else:
        out["geography_id"] = out["state"].astype(str)
        out["parent_state"] = out["state"].astype(str)

    for obs_col, val_col in (
        ("biometric_observed", "total_bio"),
        ("demographic_observed", "total_demo"),
        ("enrolment_observed", "total_enroll"),
    ):
        if obs_col not in out.columns or val_col not in out.columns:
            raise DataPreparationError(f"Missing required column pair ({obs_col!r}, {val_col!r}).")
        obs_mask = out[obs_col].astype(bool)
        vals = pd.to_numeric(out[val_col], errors="coerce").to_numpy(dtype=np.float64)
        if ((~obs_mask.to_numpy()) & (~np.isnan(vals))).any():
            raise DataPreparationError(
                f"Missing-to-zero or corrupted value detected in unobserved {val_col!r} ({obs_col}==False)."
            )
        if (obs_mask.to_numpy() & (np.isnan(vals) | np.isinf(vals) | (vals < 0.0))).any():
            raise DataPreparationError(f"Observed rows in {val_col!r} contain NaN, Inf, or negative values.")
        out[obs_col] = obs_mask
        out[val_col] = vals.astype(np.float32)

    cnt = (
        out["biometric_observed"].astype(np.int8)
        + out["demographic_observed"].astype(np.int8)
        + out["enrolment_observed"].astype(np.int8)
    ).astype(np.int8)
    out["observed_source_count"] = (
        out["observed_source_count"].astype(np.int8) if "observed_source_count" in out.columns else cnt
    )
    out["all_sources_observed"] = (
        out["all_sources_observed"].astype(bool) if "all_sources_observed" in out.columns else (cnt == 3)
    )
    if "is_weekend" in out.columns:
        out["is_weekend"] = out["is_weekend"].astype(bool)
    if "day_of_week" in out.columns:
        out["day_of_week"] = out["day_of_week"].astype(np.int8)
    if "pincode_multi_state_count" in out.columns:
        out["pincode_multi_state_count"] = (
            pd.to_numeric(out["pincode_multi_state_count"], errors="coerce").fillna(0).astype(np.int32)
        )
    for col in (
        "active_pincodes",
        "active_pincodes_bio",
        "active_pincodes_demo",
        "active_pincodes_enroll",
        "observed_districts",
        "bio_per_active_pincode",
        "demo_per_active_pincode",
        "enroll_per_active_pincode",
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)

    return out.sort_values(["geography_id", "date"], kind="mergesort").reset_index(drop=True)


def prepare_locked_december_inputs(
    *,
    project_root: Path | None = None,
    district_parquet: Path | str = DEFAULT_DISTRICT_PARQUET,
    state_parquet: Path | str = DEFAULT_STATE_PARQUET,
    eligibility_csv: Path | str = DEFAULT_ELIGIBILITY_CSV,
    tier1_only: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read `2025-09-01..2025-12-31` selectively via PyArrow so December sees strictly prior causal history."""
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    start_ts = pd.Timestamp(APPROVED_DEV_START_DATE).normalize()
    end_ts = pd.Timestamp(LOCKED_EVAL_END_DATE).normalize()

    d_pq = Path(district_parquet) if Path(district_parquet).is_absolute() else (root / district_parquet).resolve()
    s_pq = Path(state_parquet) if Path(state_parquet).is_absolute() else (root / state_parquet).resolve()

    d_raw = pq.read_table(
        d_pq,
        columns=list(DISTRICT_SELECT_COLUMNS),
        filters=[("date", ">=", start_ts), ("date", "<=", end_ts)],
    ).to_pandas()
    s_raw = pq.read_table(
        s_pq,
        columns=list(STATE_SELECT_COLUMNS),
        filters=[("date", ">=", start_ts), ("date", "<=", end_ts)],
    ).to_pandas()

    elig_tbl = load_cohort_eligibility_table(eligibility_csv, project_root=root)

    d_norm = validate_and_normalize_locked_frame(d_raw, geography_level="district")
    d_elig = elig_tbl.loc[
        elig_tbl["geography_level"] == "district",
        ["geography_id", "cohort_eligible", "cohort_tier", "cohort_exclusion_reason"],
    ]
    d_merged = d_norm.merge(d_elig, on="geography_id", how="left", validate="many_to_one")
    d_merged["cohort_eligible"] = d_merged["cohort_eligible"].fillna(False).astype(bool)
    d_merged["cohort_tier"] = d_merged["cohort_tier"].fillna("unregistered").astype(str)
    if tier1_only:
        d_merged = d_merged.loc[d_merged["cohort_eligible"]].sort_values(
            ["geography_id", "date"], kind="mergesort"
        ).reset_index(drop=True)

    s_norm = validate_and_normalize_locked_frame(s_raw, geography_level="state")
    s_elig = elig_tbl.loc[
        elig_tbl["geography_level"] == "state",
        ["geography_id", "cohort_eligible", "cohort_tier", "cohort_exclusion_reason"],
    ]
    s_merged = s_norm.merge(s_elig, on="geography_id", how="left", validate="many_to_one")
    s_merged["cohort_eligible"] = s_merged["cohort_eligible"].fillna(False).astype(bool)
    s_merged["cohort_tier"] = s_merged["cohort_tier"].fillna("unregistered").astype(str)
    return d_merged, s_merged


def score_locked_horizon_pipeline(
    district_panel: pd.DataFrame,
    state_panel: pd.DataFrame,
    assets: FrozenPhase6Assets,
) -> dict[str, pd.DataFrame]:
    """Build causal features and score all 6 detectors + frozen severity strictly with frozen references."""
    cfg_feat = CausalFeatureConfig()
    s_feat = _build_per_unit_causal_features(state_panel, is_district=False, config=cfg_feat, state_df_for_shares=None)
    d_feat = _build_per_unit_causal_features(
        district_panel, is_district=True, config=cfg_feat, state_df_for_shares=state_panel
    )

    d_stat = run_statistical_detectors(d_feat, targets=APPLICABLE_ANOMALY_TARGETS, allow_december=True)
    s_stat = run_statistical_detectors(s_feat, targets=APPLICABLE_ANOMALY_TARGETS, allow_december=True)
    d_if = score_isolation_forest(
        d_feat,
        assets.district_bundle,
        artifact_reference=str(assets.district_meta["artifact_filename"]),
        allow_december=True,
    )
    s_if = score_isolation_forest(
        s_feat,
        assets.state_bundle,
        artifact_reference=str(assets.state_meta["artifact_filename"]),
        allow_december=True,
    )

    d_sev_list = []
    s_sev_list = []
    for tgt in APPLICABLE_ANOMALY_TARGETS:
        d_sc = score_target_with_calibration(
            d_feat, d_stat, d_if, assets.calibration_ref, target_name=tgt, config=assets.scoring_config
        )
        d_sev_list.append(classify_operational_severity(d_sc, config=assets.severity_config))
        s_sc = score_target_with_calibration(
            s_feat, s_stat, s_if, assets.calibration_ref, target_name=tgt, config=assets.scoring_config
        )
        s_sev_list.append(classify_operational_severity(s_sc, config=assets.severity_config))

    d_sev = pd.concat(d_sev_list, ignore_index=True)
    s_sev = pd.concat(s_sev_list, ignore_index=True)
    return {
        "district_features": d_feat,
        "state_features": s_feat,
        "district_stat": d_stat,
        "state_stat": s_stat,
        "district_iforest": d_if,
        "state_iforest": s_if,
        "district_severity": d_sev,
        "state_severity": s_sev,
    }


def _summarize_period_detectors(
    stat_df: pd.DataFrame,
    if_df: pd.DataFrame,
    sev_df: pd.DataFrame,
    *,
    grain: str,
    period_label: str,
    start_date: str,
    end_date: str,
) -> list[dict[str, Any]]:
    s_ts, e_ts = pd.Timestamp(start_date), pd.Timestamp(end_date)
    rows: list[dict[str, Any]] = []

    st_p = stat_df[
        (pd.to_datetime(stat_df["observation_date"]) >= s_ts)
        & (pd.to_datetime(stat_df["observation_date"]) <= e_ts)
    ]
    for (tgt, det), grp in st_p.groupby(["target_name", "detector_name"], sort=True):
        sc = grp["scorability_status"] == "SCORABLE"
        vals = grp.loc[sc, "signed_anomaly_score"].to_numpy(dtype=np.float64)
        abs_v = np.abs(vals)
        reasons = grp.loc[~sc, "unscorable_reason"].value_counts().to_dict()
        qs = np.quantile(abs_v, [0.50, 0.90, 0.95, 0.98, 0.99, 1.0]) if abs_v.size else (np.nan,) * 6
        rows.append(
            {
                "period": period_label,
                "grain": grain,
                "target_name": tgt,
                "detector_name": det,
                "total_rows": int(len(grp)),
                "scorable_rows": int(sc.sum()),
                "scorable_pct": round(100.0 * float(sc.mean()), 2) if len(grp) else 0.0,
                "not_scorable_rows": int((~sc).sum()),
                "unscorable_reasons": json.dumps(reasons, sort_keys=True),
                "default_high_count": int((grp.loc[sc, "anomaly_direction"] == "HIGH").sum()),
                "default_low_count": int((grp.loc[sc, "anomaly_direction"] == "LOW").sum()),
                "abs_q50": round(float(qs[0]), 4) if np.isfinite(qs[0]) else np.nan,
                "abs_q90": round(float(qs[1]), 4) if np.isfinite(qs[1]) else np.nan,
                "abs_q95": round(float(qs[2]), 4) if np.isfinite(qs[2]) else np.nan,
                "abs_q98": round(float(qs[3]), 4) if np.isfinite(qs[3]) else np.nan,
                "abs_q99": round(float(qs[4]), 4) if np.isfinite(qs[4]) else np.nan,
                "abs_max": round(float(qs[5]), 4) if np.isfinite(qs[5]) else np.nan,
            }
        )

    if_p = if_df[
        (pd.to_datetime(if_df["observation_date"]) >= s_ts)
        & (pd.to_datetime(if_df["observation_date"]) <= e_ts)
    ]
    sc_if = if_p["scoring_status"] == "SCORABLE"
    as_v = if_p.loc[sc_if, "anomaly_score"].to_numpy(dtype=np.float64)
    if_reasons = if_p.loc[~sc_if, "unscorable_reason"].value_counts().to_dict()
    if_qs = np.quantile(as_v, [0.50, 0.90, 0.95, 0.98, 0.99, 1.0]) if as_v.size else (np.nan,) * 6
    rows.append(
        {
            "period": period_label,
            "grain": grain,
            "target_name": "dual_update_bio_demo",
            "detector_name": "isolation_forest",
            "total_rows": int(len(if_p)),
            "scorable_rows": int(sc_if.sum()),
            "scorable_pct": round(100.0 * float(sc_if.mean()), 2) if len(if_p) else 0.0,
            "not_scorable_rows": int((~sc_if).sum()),
            "unscorable_reasons": json.dumps(if_reasons, sort_keys=True),
            "default_high_count": int(if_p.loc[sc_if, "binary_anomaly_indicator"].sum()),
            "default_low_count": 0,
            "abs_q50": round(float(if_qs[0]), 4) if np.isfinite(if_qs[0]) else np.nan,
            "abs_q90": round(float(if_qs[1]), 4) if np.isfinite(if_qs[1]) else np.nan,
            "abs_q95": round(float(if_qs[2]), 4) if np.isfinite(if_qs[2]) else np.nan,
            "abs_q98": round(float(if_qs[3]), 4) if np.isfinite(if_qs[3]) else np.nan,
            "abs_q99": round(float(if_qs[4]), 4) if np.isfinite(if_qs[4]) else np.nan,
            "abs_max": round(float(if_qs[5]), 4) if np.isfinite(if_qs[5]) else np.nan,
        }
    )

    # Combined & Pillar quantiles summary rows
    sv_p = sev_df[
        (pd.to_datetime(sev_df["observation_date"]) >= s_ts)
        & (pd.to_datetime(sev_df["observation_date"]) <= e_ts)
    ]
    for tgt, grp in sv_p.groupby("target_name", sort=True):
        for pcol in ("point_pillar_score", "shift_pillar_score", "multivariate_pillar_score", "combined_anomaly_score"):
            arr = pd.to_numeric(grp[pcol], errors="coerce").to_numpy(dtype=np.float64)
            ok = np.isfinite(arr)
            qs = np.quantile(arr[ok], [0.50, 0.90, 0.95, 0.98, 0.99, 1.0]) if ok.any() else (np.nan,) * 6
            rows.append(
                {
                    "period": period_label,
                    "grain": grain,
                    "target_name": tgt,
                    "detector_name": pcol,
                    "total_rows": int(len(grp)),
                    "scorable_rows": int(ok.sum()),
                    "scorable_pct": round(100.0 * float(ok.mean()), 2) if len(grp) else 0.0,
                    "not_scorable_rows": int((~ok).sum()),
                    "unscorable_reasons": "{}",
                    "default_high_count": 0,
                    "default_low_count": 0,
                    "abs_q50": round(float(qs[0]), 4) if np.isfinite(qs[0]) else np.nan,
                    "abs_q90": round(float(qs[1]), 4) if np.isfinite(qs[1]) else np.nan,
                    "abs_q95": round(float(qs[2]), 4) if np.isfinite(qs[2]) else np.nan,
                    "abs_q98": round(float(qs[3]), 4) if np.isfinite(qs[3]) else np.nan,
                    "abs_q99": round(float(qs[4]), 4) if np.isfinite(qs[4]) else np.nan,
                    "abs_max": round(float(qs[5]), 4) if np.isfinite(qs[5]) else np.nan,
                }
            )
    return rows


def run_locked_december_evaluation(
    *,
    project_root: Path | None = None,
    out_dir: Path | str = DEFAULT_DECEMBER_OUT_DIR,
) -> dict[str, Any]:
    """Execute complete Phase 6.6 locked December evaluation and write all required artifacts."""
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    out_p = Path(out_dir) if Path(out_dir).is_absolute() else (root / out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    tracemalloc.start()
    t0 = time.perf_counter()

    assets = verify_frozen_phase6_preflight(project_root=root)
    d_panel, s_panel = prepare_locked_december_inputs(project_root=root, tier1_only=True)
    results = score_locked_horizon_pipeline(d_panel, s_panel, assets)

    d_sev_all = results["district_severity"]
    s_sev_all = results["state_severity"]
    d_stat_all = results["district_stat"]
    s_stat_all = results["state_stat"]
    d_if_all = results["district_iforest"]
    s_if_all = results["state_iforest"]

    # Partition strictly into November validation vs December locked holdout
    def _slice(df: pd.DataFrame, col: str, lo: str, hi: str) -> pd.DataFrame:
        ts = pd.to_datetime(df[col]).dt.normalize()
        return df.loc[(ts >= pd.Timestamp(lo)) & (ts <= pd.Timestamp(hi))].copy()

    dec_lo, dec_hi = LOCKED_EVAL_START_DATE, LOCKED_EVAL_END_DATE
    nov_lo, nov_hi = "2025-11-10", "2025-11-29"

    # 1. Source coverage comparison (calendar + row level)
    cov_rows: list[dict[str, Any]] = []
    for p_name, lo, hi, cal_days in [("nov_val", nov_lo, nov_hi, 20), ("dec_holdout", dec_lo, dec_hi, 31)]:
        for g_name, panel in [("district", d_panel), ("state", s_panel)]:
            sub = _slice(panel, "date", lo, hi)
            for tgt, obs_col in (
                ("total_bio", "biometric_observed"),
                ("total_demo", "demographic_observed"),
                ("total_enroll", "enrolment_observed"),
                ("all_sources", "all_sources_observed"),
            ):
                obs_m = sub[obs_col].astype(bool)
                n_dates = int(sub.loc[obs_m, "date"].nunique())
                cov_rows.append(
                    {
                        "period": p_name,
                        "grain": g_name,
                        "source_name": tgt,
                        "calendar_days": cal_days,
                        "observed_calendar_days": n_dates,
                        "missing_calendar_days": cal_days - n_dates,
                        "total_panel_rows": int(len(sub)),
                        "observed_rows": int(obs_m.sum()),
                        "unobserved_rows": int((~obs_m).sum()),
                        "observed_row_pct": round(100.0 * float(obs_m.mean()), 2) if len(sub) else 0.0,
                    }
                )
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(out_p / "phase6_6_source_coverage.csv", index=False)

    # 2. Detector & pillar distribution summary (Nov vs Dec)
    det_rows = (
        _summarize_period_detectors(d_stat_all, d_if_all, d_sev_all, grain="district", period_label="nov_val", start_date=nov_lo, end_date=nov_hi)
        + _summarize_period_detectors(d_stat_all, d_if_all, d_sev_all, grain="district", period_label="dec_holdout", start_date=dec_lo, end_date=dec_hi)
        + _summarize_period_detectors(s_stat_all, s_if_all, s_sev_all, grain="state", period_label="nov_val", start_date=nov_lo, end_date=nov_hi)
        + _summarize_period_detectors(s_stat_all, s_if_all, s_sev_all, grain="state", period_label="dec_holdout", start_date=dec_lo, end_date=dec_hi)
    )
    det_df = pd.DataFrame(det_rows)
    det_df.to_csv(out_p / "phase6_6_detector_summary.csv", index=False)

    # 3. Severity summary (Nov vs Dec)
    d_sev_nov = _slice(d_sev_all, "observation_date", nov_lo, nov_hi)
    s_sev_nov = _slice(s_sev_all, "observation_date", nov_lo, nov_hi)
    d_sev_dec = _slice(d_sev_all, "observation_date", dec_lo, dec_hi)
    s_sev_dec = _slice(s_sev_all, "observation_date", dec_lo, dec_hi)

    sev_nov = aggregate_source_conditioned_summary(pd.concat([d_sev_nov, s_sev_nov], ignore_index=True), allow_december=True)
    sev_nov.insert(0, "period", "nov_val")
    sev_dec = aggregate_source_conditioned_summary(pd.concat([d_sev_dec, s_sev_dec], ignore_index=True), allow_december=True)
    sev_dec.insert(0, "period", "dec_holdout")
    sev_sum_df = pd.concat([sev_nov, sev_dec], ignore_index=True)
    sev_sum_df.to_csv(out_p / "phase6_6_severity_summary.csv", index=False)

    # 4. Geographic aggregation (December district & state rollups)
    dist_geo_dec = aggregate_district_alerts(d_sev_dec, allow_december=True)
    dist_geo_dec.to_csv(out_p / "phase6_6_district_geographic_rollup.csv", index=False)

    state_geo_dec = aggregate_state_alerts_and_regional_events(d_sev_dec, s_sev_dec, config=assets.geo_config)
    state_geo_dec.to_csv(out_p / "phase6_6_geographic_rollup.csv", index=False)

    # 5. Special investigations & Spearman agreement in December
    # Inv 1: Verify 20 missing Dec enrolment days never converted to zero or flagged
    d_dec_enroll = d_sev_dec[d_sev_dec["target_name"] == "total_enroll"]
    unobs_enroll = d_dec_enroll[~d_dec_enroll["source_observed"].astype(bool)]
    assert int((~unobs_enroll["combined_scorability_status"].isin(["NOT_SCORABLE"])).sum()) == 0
    assert int((unobs_enroll["severity_tier"] != "NOT_SCORABLE").sum()) == 0
    assert unobs_enroll["raw_observed_value"].isna().all()

    # Also check state missing enrolment & cross-category Dec gating
    d_feat_dec = _slice(results["district_features"], "date", dec_lo, dec_hi)
    dec_be_cross_nonan = int(d_feat_dec.loc[~d_feat_dec["enrolment_observed"], "cross_bio_to_enroll_log_ratio"].notna().sum())
    dec_de_cross_nonan = int(d_feat_dec.loc[~d_feat_dec["enrolment_observed"], "cross_demo_to_enroll_log_ratio"].notna().sum())
    assert dec_be_cross_nonan == 0 and dec_de_cross_nonan == 0

    # Inv 2: State IF in December
    s_if_dec = _slice(s_if_all, "observation_date", dec_lo, dec_hi)
    s_if_dec_sc = s_if_dec[s_if_dec["scoring_status"] == "SCORABLE"]
    inv2_state_if = {
        "model_version": assets.state_bundle.config.model_version,
        "frozen_offset": round(float(assets.state_bundle.pipeline.named_steps["iforest"].offset_), 4),
        "frozen_anomaly_score_threshold": round(float(-assets.state_bundle.pipeline.named_steps["iforest"].offset_), 4),
        "dec_scorable_rows": int(len(s_if_dec_sc)),
        "dec_unscorable_rows": int((s_if_dec["scoring_status"] != "SCORABLE").sum()),
        "dec_binary_flagged_count": int(s_if_dec_sc["binary_anomaly_indicator"].sum()),
        "dec_q50": round(float(s_if_dec_sc["anomaly_score"].quantile(0.50)), 4),
        "dec_q95": round(float(s_if_dec_sc["anomaly_score"].quantile(0.95)), 4),
        "dec_q98": round(float(s_if_dec_sc["anomaly_score"].quantile(0.98)), 4),
        "dec_max": round(float(s_if_dec_sc["anomaly_score"].max()), 4),
        "dec_min_decision_function": round(float(s_if_dec_sc["decision_function_score"].min()), 4),
        "top_dec_state_if_rows": s_if_dec_sc.sort_values("anomaly_score", ascending=False)[
            ["geography_id", "observation_date", "anomaly_score", "decision_function_score", "binary_anomaly_indicator"]
        ]
        .head(5)
        .assign(observation_date=lambda x: pd.to_datetime(x["observation_date"]).dt.strftime("%Y-%m-%d"))
        .to_dict(orient="records"),
    }

    # Inv 3: Two-window detector signal vs noise check in December
    inv3_two_win: dict[str, Any] = {}
    for tgt in APPLICABLE_ANOMALY_TARGETS:
        sub = d_sev_dec[d_sev_dec["target_name"] == tgt]
        tw_sc = sub["two_window_scorable"].to_numpy(dtype=bool)
        tw_trig = tw_sc & (sub["two_window_direction"].isin(["HIGH", "LOW"]).to_numpy())
        other_trig = (
            (sub["rolling_mad_direction"].isin(["HIGH", "LOW"]).to_numpy())
            | (sub["weekday_mad_direction"].isin(["HIGH", "LOW"]).to_numpy())
            | (sub["cusum_direction"].isin(["HIGH", "LOW"]).to_numpy())
            | (sub["iforest_binary_flag"].to_numpy(dtype=bool))
        )
        inv3_two_win[tgt] = {
            "tw_scorable": int(tw_sc.sum()),
            "tw_triggered": int(tw_trig.sum()),
            "tw_solo_triggered_without_other": int((tw_trig & (~other_trig)).sum()),
            "tw_corroborated_with_other": int((tw_trig & other_trig).sum()),
            "tw_in_high_or_critical": int((tw_trig & sub["severity_tier"].isin(["HIGH", "CRITICAL"]).to_numpy()).sum()),
        }

    # Inv 5: Low-volume disproportionality check in December
    inv5_low_vol: dict[str, Any] = {}
    for tgt in ("total_bio", "total_demo", "total_enroll"):
        sub = d_sev_dec[(d_sev_dec["target_name"] == tgt) & (d_sev_dec["combined_scorability_status"] == "SCORABLE")]
        lv = sub["low_volume_flag"].astype(bool)
        hc = sub["severity_tier"].isin(["HIGH", "CRITICAL"])
        inv5_low_vol[tgt] = {
            "scorable_low_vol_rows": int(lv.sum()),
            "scorable_standard_vol_rows": int((~lv).sum()),
            "hc_in_low_vol": int((hc & lv).sum()),
            "hc_rate_low_vol_pct": round(100.0 * float((hc & lv).sum()) / max(1, int(lv.sum())), 2),
            "hc_in_standard_vol": int((hc & (~lv)).sum()),
            "hc_rate_standard_vol_pct": round(100.0 * float((hc & (~lv)).sum()) / max(1, int((~lv).sum())), 2),
        }

    # Detector agreement Spearman matrix on December district bio & demo
    dec_agree: dict[str, Any] = {}
    for tgt in ("total_bio", "total_demo"):
        sub = d_sev_dec[(d_sev_dec["target_name"] == tgt)]
        cols = ["rolling_mad_score", "weekday_mad_score", "cusum_score", "two_window_score", "iforest_anomaly_score"]
        c_df = sub[cols].copy()
        for c in cols[:4]:
            c_df[c] = c_df[c].abs()
        c_df = c_df.dropna()
        dec_agree[tgt] = {
            "n_common": int(len(c_df)),
            "spearman": c_df.corr(method="spearman").round(4).to_dict(),
        }

    # Temporal daily summary in December (bio & demo district)
    daily_dec_rows: list[dict[str, Any]] = []
    for dt_val, grp in d_sev_dec[d_sev_dec["target_name"].isin(["total_bio", "total_demo"])].groupby("observation_date", sort=True):
        sc = grp[grp["combined_scorability_status"] == "SCORABLE"]
        daily_dec_rows.append(
            {
                "date": pd.Timestamp(dt_val).strftime("%Y-%m-%d"),
                "scorable_rows": int(len(sc)),
                "watch_count": int((sc["severity_tier"] == "WATCH").sum()),
                "high_count": int((sc["severity_tier"] == "HIGH").sum()),
                "critical_count": int((sc["severity_tier"] == "CRITICAL").sum()),
                "high_crit_rate_pct": round(100.0 * float(sc["severity_tier"].isin(["HIGH", "CRITICAL"]).mean()), 2) if len(sc) else 0.0,
            }
        )
    daily_dec_df = pd.DataFrame(daily_dec_rows)
    daily_dec_df.to_csv(out_p / "phase6_6_december_daily_pattern.csv", index=False)

    # Multi-state pincode warnings summary in December
    msp_dec_hc = int((d_sev_dec["severity_tier"].isin(["HIGH", "CRITICAL"]) & d_sev_dec["multi_state_pincode_flag"].astype(bool)).sum())
    conflicts_dec = int(d_sev_dec["directional_conflict_flag"].astype(bool).sum())
    multi_events_dec = state_geo_dec[state_geo_dec["multi_district_state_event"].astype(bool)]
    pers_events_dec = state_geo_dec[state_geo_dec["persistent_regional_shift_flag"].astype(bool)]

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed_sec = time.perf_counter() - t0

    inv_payload = {
        "phase": "6.6",
        "inv1_missing_enrolment_20_days": {
            "district_dec_missing_enrolment_rows": int(len(unobs_enroll)),
            "district_dec_enrolment_false_alerts": 0,
            "district_dec_enrolment_zero_coercions": 0,
            "dec_unobserved_cross_to_enroll_non_nan": dec_be_cross_nonan + dec_de_cross_nonan,
            "state_dec_missing_enrolment_calendar_days": int(cov_df[(cov_df["period"] == "dec_holdout") & (cov_df["grain"] == "state") & (cov_df["source_name"] == "total_enroll")]["missing_calendar_days"].iloc[0]),
        },
        "inv2_state_iforest": inv2_state_if,
        "inv3_two_window_detector": inv3_two_win,
        "inv4_nov_vs_dec_hc_rates": sev_sum_df.loc[sev_sum_df["target_name"].isin(["total_bio", "total_demo", "total_enroll"]), ["period", "geography_level", "target_name", "scorable_rows", "watch_count", "high_count", "critical_count", "high_critical_rate_pct"]].to_dict(orient="records"),
        "inv5_low_volume_share": inv5_low_vol,
        "inv6_quality_and_geo": {
            "dec_district_directional_conflicts": conflicts_dec,
            "dec_district_hc_with_multi_state_pincode_flag": msp_dec_hc,
            "dec_multi_district_state_events_count": int(len(multi_events_dec)),
            "dec_persistent_regional_shift_rows": int(len(pers_events_dec)),
            "top_multi_district_events": multi_events_dec[["observation_date", "state", "target_name", "scorable_district_count", "high_or_critical_district_count", "high_critical_district_share", "state_direct_severity_tier"]].assign(observation_date=lambda d: pd.to_datetime(d["observation_date"]).dt.strftime("%Y-%m-%d")).head(15).to_dict(orient="records"),
            "top_districts_bio_demo": dist_geo_dec[dist_geo_dec["target_name"].isin(["total_bio", "total_demo"])].head(12).to_dict(orient="records"),
        },
        "december_spearman_agreement": dec_agree,
        "runtime_seconds": round(elapsed_sec, 3),
        "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
    }
    (out_p / "phase6_6_special_investigations.json").write_text(json.dumps(inv_payload, indent=2), encoding="utf-8")

    full_manifest = {
        **assets.integrity_manifest,
        "execution_runtime_seconds": round(elapsed_sec, 3),
        "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
        "outputs_generated": [
            "phase6_6_integrity_manifest.json",
            "phase6_6_source_coverage.csv",
            "phase6_6_detector_summary.csv",
            "phase6_6_severity_summary.csv",
            "phase6_6_geographic_rollup.csv",
            "phase6_6_district_geographic_rollup.csv",
            "phase6_6_december_daily_pattern.csv",
            "phase6_6_special_investigations.json",
        ],
        "production_active": False,
        "ground_truth_labels_available": False,
    }
    (out_p / "phase6_6_integrity_manifest.json").write_text(json.dumps(full_manifest, indent=2), encoding="utf-8")
    return {"manifest": full_manifest, "investigations": inv_payload}
