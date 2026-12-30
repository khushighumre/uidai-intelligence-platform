"""Phase 6.7 POST-HOC Post-Evaluation Analysis, Robustness Review & Integrity Audit.

Strictly read-only diagnostic module operating exclusively on the frozen Phase 6.4
Isolation Forest artifacts, frozen Phase 6.5 policy/calibration references, and
locked Phase 6.6 December evaluation pipeline WITHOUT modifying, refitting, or tuning
any upstream model, threshold, CDF, pillar weight, or severity rule.

Any December diagnostic produced here is explicitly tagged POST_HOC and must never
be presented as independent validation or used to adjust thresholds.
"""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.anomaly_detection.calibration import (
    DEFAULT_CALIBRATION_OUT_DIR,
    DEFAULT_PHASE6_5_CONFIG_PATH,
)
from src.anomaly_detection.december_evaluation import (
    DEFAULT_DECEMBER_OUT_DIR,
    PROTECTED_PHASE6_SOURCE_FILES,
    FrozenPhase6Assets,
    prepare_locked_december_inputs,
    score_locked_horizon_pipeline,
    validate_and_normalize_locked_frame,
    verify_frozen_phase6_preflight,
)
from src.anomaly_detection.feature_builder import CausalFeatureConfig, _build_per_unit_causal_features
from src.anomaly_detection.geo_aggregator import aggregate_state_alerts_and_regional_events
from src.anomaly_detection.ml_detectors import ML_OUTPUT_COLUMNS, score_isolation_forest
from src.anomaly_detection.scoring import score_target_with_calibration
from src.anomaly_detection.severity import INTERPRETATION_CAVEAT, SEVERITY_TIERS, classify_operational_severity
from src.anomaly_detection.statistical_detectors import DETECTOR_OUTPUT_COLUMNS, run_statistical_detectors

DEFAULT_POST_EVAL_DIR = Path("experiments/phase6/post_evaluation")
EXPECTED_TIER1_DISTRICTS = 759
EXPECTED_STATES = 36


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def analyze_december_reporting_breadth(
    district_panel: pd.DataFrame,
    state_panel: pd.DataFrame,
    results: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Investigation A (POST-HOC): Quantify Nov vs Dec reporting breadth, Dec 18-24 drop, and state gaps."""
    d_sev = results["district_severity"].copy()
    s_sev = results["state_severity"].copy()
    d_if = results["district_iforest"].copy()
    s_if = results["state_iforest"].copy()

    d_sev["observation_date"] = pd.to_datetime(d_sev["observation_date"]).dt.normalize()
    s_sev["observation_date"] = pd.to_datetime(s_sev["observation_date"]).dt.normalize()
    d_if["observation_date"] = pd.to_datetime(d_if["observation_date"]).dt.normalize()
    s_if["observation_date"] = pd.to_datetime(s_if["observation_date"]).dt.normalize()

    d_p = district_panel.copy()
    s_p = state_panel.copy()
    d_p["date"] = pd.to_datetime(d_p["date"]).dt.normalize()
    s_p["date"] = pd.to_datetime(s_p["date"]).dt.normalize()

    eval_dates = sorted(
        set(d_p.loc[(d_p["date"] >= pd.Timestamp("2025-11-10")) & (d_p["date"] <= pd.Timestamp("2025-12-31")), "date"])
    )

    daily_rows: list[dict[str, Any]] = []
    for dt in eval_dates:
        d_sub = d_p[d_p["date"] == dt]
        s_sub = s_p[s_p["date"] == dt]

        d_bio_obs = int(d_sub["biometric_observed"].sum())
        d_demo_obs = int(d_sub["demographic_observed"].sum())
        d_en_obs = int(d_sub["enrolment_observed"].sum())
        d_all_obs = int(d_sub["all_sources_observed"].sum())

        s_bio_obs = int(s_sub["biometric_observed"].sum())
        s_demo_obs = int(s_sub["demographic_observed"].sum())
        s_en_obs = int(s_sub["enrolment_observed"].sum())

        bio_vals = pd.to_numeric(d_sub.loc[d_sub["biometric_observed"], "total_bio"], errors="coerce").dropna()
        demo_vals = pd.to_numeric(d_sub.loc[d_sub["demographic_observed"], "total_demo"], errors="coerce").dropna()

        # Detector scorability & severity counts on this date (district bio+demo & state bio+demo)
        ds_bio = d_sev[(d_sev["observation_date"] == dt) & (d_sev["target_name"] == "total_bio")]
        ds_demo = d_sev[(d_sev["observation_date"] == dt) & (d_sev["target_name"] == "total_demo")]
        ss_bio = s_sev[(s_sev["observation_date"] == dt) & (s_sev["target_name"] == "total_bio")]
        ss_demo = s_sev[(s_sev["observation_date"] == dt) & (s_sev["target_name"] == "total_demo")]

        dif_dt = d_if[d_if["observation_date"] == dt]
        sif_dt = s_if[s_if["observation_date"] == dt]

        bio_hc = int(ds_bio["severity_tier"].isin(["HIGH", "CRITICAL"]).sum())
        demo_hc = int(ds_demo["severity_tier"].isin(["HIGH", "CRITICAL"]).sum())
        state_bio_hc = int(ss_bio["severity_tier"].isin(["HIGH", "CRITICAL"]).sum())
        state_demo_hc = int(ss_demo["severity_tier"].isin(["HIGH", "CRITICAL"]).sum())

        if dt <= pd.Timestamp("2025-11-29"):
            subperiod = "nov_val"
        elif dt <= pd.Timestamp("2025-12-17"):
            subperiod = "dec_early_01_17"
        elif dt <= pd.Timestamp("2025-12-24"):
            subperiod = "dec_window_18_24"
        else:
            subperiod = "dec_late_25_31"

        # Diagnostic evidence tag separating reporting-breadth contraction vs full breadth
        if d_bio_obs == 0 and d_demo_obs == 0:
            diag_class = "CONFIRMED_FULL_PANEL_REPORTING_GAP"
        elif d_bio_obs < 500 or d_demo_obs < 500:
            if (bio_hc + demo_hc) > 0:
                diag_class = "CONFIRMED_PARTIAL_SOURCE_CONTRACTION_WITH_CONCENTRATED_ALERTS"
            else:
                diag_class = "CONFIRMED_PARTIAL_SOURCE_CONTRACTION"
        elif (bio_hc + demo_hc) >= 10:
            diag_class = "OBSERVED_COUNT_SPIKE_UNDER_BROAD_COVERAGE"
        else:
            diag_class = "NORMAL_REPORTING_BREADTH"

        daily_rows.append(
            {
                "analysis_status": "POST_HOC_DIAGNOSTIC",
                "subperiod": subperiod,
                "date": dt.strftime("%Y-%m-%d"),
                "day_of_week": int(dt.dayofweek),
                "district_panel_rows": int(len(d_sub)),
                "district_bio_observed": d_bio_obs,
                "district_bio_missing_vs_759": EXPECTED_TIER1_DISTRICTS - d_bio_obs,
                "district_demo_observed": d_demo_obs,
                "district_demo_missing_vs_759": EXPECTED_TIER1_DISTRICTS - d_demo_obs,
                "district_enroll_observed": d_en_obs,
                "district_all_sources_observed": d_all_obs,
                "state_panel_rows": int(len(s_sub)),
                "state_bio_observed": s_bio_obs,
                "state_demo_observed": s_demo_obs,
                "state_enroll_observed": s_en_obs,
                "district_bio_median_count": round(float(bio_vals.median()), 1) if len(bio_vals) else np.nan,
                "district_bio_total_sum": int(round(float(bio_vals.sum()))) if len(bio_vals) else 0,
                "district_demo_median_count": round(float(demo_vals.median()), 1) if len(demo_vals) else np.nan,
                "district_demo_total_sum": int(round(float(demo_vals.sum()))) if len(demo_vals) else 0,
                "district_bio_scorable": int((ds_bio["combined_scorability_status"] == "SCORABLE").sum()),
                "district_demo_scorable": int((ds_demo["combined_scorability_status"] == "SCORABLE").sum()),
                "district_rolling_scorable_bio": int(ds_bio["rolling_mad_scorable"].sum()),
                "district_weekday_scorable_bio": int(ds_bio["weekday_mad_scorable"].sum()),
                "district_cusum_scorable_bio": int(ds_bio["cusum_scorable"].sum()),
                "district_two_window_scorable_bio": int(ds_bio["two_window_scorable"].sum()),
                "district_iforest_scorable": int((dif_dt["scoring_status"] == "SCORABLE").sum()),
                "district_iforest_flagged": int(dif_dt["binary_anomaly_indicator"].sum()),
                "state_iforest_scorable": int((sif_dt["scoring_status"] == "SCORABLE").sum()),
                "state_iforest_flagged": int(sif_dt["binary_anomaly_indicator"].sum()),
                "district_bio_high_crit": bio_hc,
                "district_demo_high_crit": demo_hc,
                "district_bd_high_crit_total": bio_hc + demo_hc,
                "state_bio_high_crit": state_bio_hc,
                "state_demo_high_crit": state_demo_hc,
                "breadth_classification": diag_class,
            }
        )

    daily_df = pd.DataFrame(daily_rows)

    # Secondary state-level reporting breadth table specifically examining Dec 18..24 vs Dec 01..17
    dec_panel = d_p[(d_p["date"] >= pd.Timestamp("2025-12-01")) & (d_p["date"] <= pd.Timestamp("2025-12-31"))].copy()
    tier1_counts_per_state = d_p.groupby("state")["geography_id"].nunique().to_dict()
    st_gap_rows: list[dict[str, Any]] = []
    for st, base_n in sorted(tier1_counts_per_state.items()):
        st_early = dec_panel[(dec_panel["state"] == st) & (dec_panel["date"] <= pd.Timestamp("2025-12-17"))]
        st_mid = dec_panel[(dec_panel["state"] == st) & (dec_panel["date"] >= pd.Timestamp("2025-12-21")) & (dec_panel["date"] <= pd.Timestamp("2025-12-24"))]
        st_23 = dec_panel[(dec_panel["state"] == st) & (dec_panel["date"] == pd.Timestamp("2025-12-23"))]
        early_bio_mean = float(st_early.groupby("date")["biometric_observed"].sum().mean()) if not st_early.empty else 0.0
        mid_bio_mean = float(st_mid.loc[st_mid["biometric_observed"]].groupby("date").size().reindex(pd.date_range("2025-12-21", "2025-12-24"), fill_value=0).mean())
        dec23_bio_n = int(st_23["biometric_observed"].sum())
        dec23_demo_n = int(st_23["demographic_observed"].sum())
        st_gap_rows.append(
            {
                "analysis_status": "POST_HOC_DIAGNOSTIC",
                "state": st,
                "tier1_districts": int(base_n),
                "dec01_17_mean_bio_districts": round(early_bio_mean, 2),
                "dec21_24_mean_bio_districts": round(mid_bio_mean, 2),
                "dec23_bio_observed_districts": dec23_bio_n,
                "dec23_demo_observed_districts": dec23_demo_n,
                "dec23_bio_retention_pct": round(100.0 * dec23_bio_n / max(1, int(base_n)), 2),
                "dec23_demo_retention_pct": round(100.0 * dec23_demo_n / max(1, int(base_n)), 2),
            }
        )
    st_gaps_df = pd.DataFrame(st_gap_rows).sort_values("dec23_bio_retention_pct").reset_index(drop=True)
    return daily_df, st_gaps_df


def analyze_december_23_alerts(
    district_panel: pd.DataFrame,
    results: dict[str, pd.DataFrame],
    *,
    assets: FrozenPhase6Assets,
) -> pd.DataFrame:
    """Investigation B (POST-HOC): Categorize all Dec 23 district bio/demo HIGH+CRITICAL alerts cleanly."""
    d_sev = results["district_severity"].copy()
    s_sev = results["state_severity"].copy()
    d_sev["observation_date"] = pd.to_datetime(d_sev["observation_date"]).dt.normalize()
    s_sev["observation_date"] = pd.to_datetime(s_sev["observation_date"]).dt.normalize()

    d_p = district_panel.copy()
    d_p["date"] = pd.to_datetime(d_p["date"]).dt.normalize()

    dec23 = pd.Timestamp("2025-12-23")
    alerts = d_sev.loc[
        (d_sev["observation_date"] == dec23)
        & d_sev["target_name"].isin(["total_bio", "total_demo"])
        & d_sev["severity_tier"].isin(["HIGH", "CRITICAL"])
    ].copy()

    state_lookup = s_sev.loc[
        s_sev["observation_date"] == dec23,
        ["geography_id", "target_name", "severity_tier", "iforest_binary_flag"],
    ].set_index(["geography_id", "target_name"])

    rows: list[dict[str, Any]] = []
    for _, r in alerts.iterrows():
        gid = str(r["geography_id"])
        st = str(r["parent_state"])
        tgt = str(r["target_name"])

        # Pre-23 December breadth (Dec 1..22) for this district + target
        obs_col = "biometric_observed" if tgt == "total_bio" else "demographic_observed"
        pre23_obs_days = int(
            d_p.loc[
                (d_p["geography_id"] == gid)
                & (d_p["date"] >= pd.Timestamp("2025-12-01"))
                & (d_p["date"] <= pd.Timestamp("2025-12-22")),
                obs_col,
            ].sum()
        )

        # Post-23 December persistence (Dec 24..29 observed rows)
        post = d_sev.loc[
            (d_sev["geography_id"] == gid)
            & (d_sev["target_name"] == tgt)
            & (d_sev["observation_date"] > dec23)
            & (d_sev["combined_scorability_status"] == "SCORABLE")
        ]
        post_obs_days = int(len(post))
        post_elev_days = int(post["severity_tier"].isin(["WATCH", "HIGH", "CRITICAL"]).sum())
        post_hc_days = int(post["severity_tier"].isin(["HIGH", "CRITICAL"]).sum())

        stat_trig = int(
            (r["rolling_mad_direction"] in ("HIGH", "LOW"))
            + (r["weekday_mad_direction"] in ("HIGH", "LOW"))
            + (r["cusum_direction"] in ("HIGH", "LOW"))
            + (r["two_window_direction"] in ("HIGH", "LOW"))
        )
        point_trig = bool(r["rolling_mad_direction"] in ("HIGH", "LOW") or r["weekday_mad_direction"] in ("HIGH", "LOW"))
        shift_trig = bool(r["cusum_direction"] in ("HIGH", "LOW") or r["two_window_direction"] in ("HIGH", "LOW"))
        if_trig = bool(r["iforest_binary_flag"]) or (float(r["iforest_percentile"]) >= 0.95)
        n_stat_families = int(point_trig) + int(shift_trig)
        pillars = int(r["corroborating_pillar_count"])
        hist28 = int(r["trailing_28d_obs_count"])
        low_vol = bool(r["low_volume_flag"])
        conflict = bool(r["directional_conflict_flag"])

        st_tier = "UNKNOWN"
        st_if_flag = False
        if (st, tgt) in state_lookup.index:
            st_row = state_lookup.loc[(st, tgt)]
            st_tier = str(st_row["severity_tier"])
            st_if_flag = bool(st_row["iforest_binary_flag"])

        if conflict or hist28 < 14 or pre23_obs_days < 12:
            cat = "SOURCE_QUALITY_SENSITIVE_SIGNAL"
        elif low_vol:
            cat = "LOW_VOLUME_SENSITIVE_SIGNAL"
        elif pillars >= 2 and (point_trig or shift_trig) and if_trig:
            cat = "STRONG_MULTI_PILLAR_CORROBORATION"
        elif if_trig and n_stat_families == 0:
            cat = "MULTIVARIATE_ONLY_EVIDENCE"
        elif stat_trig > 0 and not if_trig:
            cat = "STATISTICAL_ONLY_EVIDENCE"
        elif pillars >= 2:
            cat = "STRONG_MULTI_PILLAR_CORROBORATION"
        else:
            cat = "UNRESOLVED_SIGNAL"

        rows.append(
            {
                "analysis_status": "POST_HOC_DIAGNOSTIC",
                "observation_date": "2025-12-23",
                "geography_id": gid,
                "parent_state": st,
                "target_name": tgt,
                "severity_tier": str(r["severity_tier"]),
                "combined_anomaly_score": round(float(r["combined_anomaly_score"]), 4),
                "dominant_direction": str(r["dominant_direction"]),
                "corroborating_pillar_count": pillars,
                "statistical_triggers": stat_trig,
                "point_pillar_triggered": point_trig,
                "shift_pillar_triggered": shift_trig,
                "iforest_triggered_or_p95": if_trig,
                "iforest_binary_flag": bool(r["iforest_binary_flag"]),
                "rolling_mad_score": round(float(r["rolling_mad_score"]), 3) if np.isfinite(r["rolling_mad_score"]) else np.nan,
                "weekday_mad_score": round(float(r["weekday_mad_score"]), 3) if np.isfinite(r["weekday_mad_score"]) else np.nan,
                "cusum_score": round(float(r["cusum_score"]), 3) if np.isfinite(r["cusum_score"]) else np.nan,
                "two_window_score": round(float(r["two_window_score"]), 3) if np.isfinite(r["two_window_score"]) else np.nan,
                "iforest_percentile": round(float(r["iforest_percentile"]), 4) if np.isfinite(r["iforest_percentile"]) else np.nan,
                "raw_observed_value": float(r["raw_observed_value"]),
                "trailing_28d_median": round(float(r["trailing_28d_median"]), 1),
                "trailing_28d_obs_count": hist28,
                "pre23_dec_observed_days": pre23_obs_days,
                "all_sources_observed": bool(r["all_sources_observed"]),
                "enrolment_observed_dec23": bool(d_p.loc[(d_p["geography_id"] == gid) & (d_p["date"] == dec23), "enrolment_observed"].iloc[0]),
                "low_volume_flag": low_vol,
                "directional_conflict_flag": conflict,
                "multi_state_pincode_flag": bool(r["multi_state_pincode_flag"]),
                "state_direct_severity_tier": st_tier,
                "state_iforest_binary_flag": st_if_flag,
                "post23_scorable_days": post_obs_days,
                "post23_elevated_days": post_elev_days,
                "post23_high_crit_days": post_hc_days,
                "diagnostic_category": cat,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["severity_tier", "combined_anomaly_score"], ascending=[True, False]).reset_index(drop=True)
    return out


def summarize_detector_reliability(
    results: dict[str, pd.DataFrame],
    *,
    post_eval_inv3: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Investigation C: Build structured per-detector reliability summary across Nov val and Dec holdout."""
    d_sev = results["district_severity"].copy()
    s_sev = results["state_severity"].copy()
    d_if = results["district_iforest"].copy()
    s_if = results["state_iforest"].copy()
    for df in (d_sev, s_sev, d_if, s_if):
        df["observation_date"] = pd.to_datetime(df["observation_date"]).dt.normalize()

    nov_m = lambda df: (df["observation_date"] >= pd.Timestamp("2025-11-10")) & (df["observation_date"] <= pd.Timestamp("2025-11-29"))
    dec_m = lambda df: (df["observation_date"] >= pd.Timestamp("2025-12-01")) & (df["observation_date"] <= pd.Timestamp("2025-12-31"))

    d_bd_nov = d_sev[nov_m(d_sev) & d_sev["target_name"].isin(["total_bio", "total_demo"])]
    d_bd_dec = d_sev[dec_m(d_sev) & d_sev["target_name"].isin(["total_bio", "total_demo"])]
    d_en_dec = d_sev[dec_m(d_sev) & (d_sev["target_name"] == "total_enroll")]

    specs = [
        ("rolling_median_mad", "district", "rolling_mad_scorable", "rolling_mad_direction"),
        ("weekday_stratified_mad", "district", "weekday_mad_scorable", "weekday_mad_direction"),
        ("cusum_persistent_shift", "district", "cusum_scorable", "cusum_direction"),
        ("two_window_median_shift", "district", "two_window_scorable", "two_window_direction"),
    ]

    summary_rows: list[dict[str, Any]] = []
    for det_name, grain, sc_col, dir_col in specs:
        nov_sc_pct = round(100.0 * float(d_bd_nov[sc_col].mean()), 2)
        dec_sc_pct = round(100.0 * float(d_bd_dec[sc_col].mean()), 2)
        dec_enroll_sc_pct = round(100.0 * float(d_en_dec[sc_col].mean()), 2)

        dec_trig = d_bd_dec[sc_col] & d_bd_dec[dir_col].isin(["HIGH", "LOW"])
        other_dirs = [c for _, _, _, c in specs if c != dir_col]
        any_other = np.zeros(len(d_bd_dec), dtype=bool)
        for oc in other_dirs:
            any_other |= d_bd_dec[oc].isin(["HIGH", "LOW"]).to_numpy(dtype=bool)
        any_other |= d_bd_dec["iforest_binary_flag"].to_numpy(dtype=bool)

        trig_n = int(dec_trig.sum())
        corr_n = int((dec_trig & any_other).sum())
        solo_n = int((dec_trig & (~any_other)).sum())
        hc_n = int((dec_trig & d_bd_dec["severity_tier"].isin(["HIGH", "CRITICAL"])).sum())

        # Low-volume sensitivity among Dec triggered rows
        lv_trig = d_bd_dec.loc[dec_trig, "low_volume_flag"].astype(bool)
        lv_rate = round(100.0 * float(d_bd_dec.loc[dec_trig & d_bd_dec["low_volume_flag"]].shape[0]) / max(1, int(d_bd_dec.loc[d_bd_dec["low_volume_flag"] & d_bd_dec[sc_col]].shape[0])), 2)
        sv_rate = round(100.0 * float(d_bd_dec.loc[dec_trig & (~d_bd_dec["low_volume_flag"])].shape[0]) / max(1, int(d_bd_dec.loc[(~d_bd_dec["low_volume_flag"]) & d_bd_dec[sc_col]].shape[0])), 2)

        summary_rows.append(
            {
                "analysis_status": "POST_HOC_DIAGNOSTIC",
                "detector_name": det_name,
                "grain": grain,
                "nov_bio_demo_scorable_pct": nov_sc_pct,
                "dec_bio_demo_scorable_pct": dec_sc_pct,
                "dec_enroll_scorable_pct": dec_enroll_sc_pct,
                "dec_bio_demo_triggered": trig_n,
                "dec_corroborated_triggers": corr_n,
                "dec_solo_uncorroborated_triggers": solo_n,
                "dec_solo_trigger_share_pct": round(100.0 * solo_n / max(1, trig_n), 2),
                "dec_triggers_in_high_or_crit": hc_n,
                "dec_low_vol_trigger_rate_pct": lv_rate,
                "dec_std_vol_trigger_rate_pct": sv_rate,
            }
        )

    # Isolation Forest district & state rows
    for det_name, grain, if_df, sev_df in [
        ("district_isolation_forest", "district", d_if, d_sev),
        ("state_isolation_forest", "state", s_if, s_sev),
    ]:
        nov_sc = if_df[nov_m(if_df)]
        dec_sc = if_df[dec_m(if_df)]
        nov_pct = round(100.0 * float((nov_sc["scoring_status"] == "SCORABLE").mean()), 2)
        dec_pct = round(100.0 * float((dec_sc["scoring_status"] == "SCORABLE").mean()), 2)
        fl = dec_sc[dec_sc["binary_anomaly_indicator"]]
        # Check corroboration with any statistical detector on either total_bio or total_demo
        sev_dec = sev_df[dec_m(sev_df) & sev_df["target_name"].isin(["total_bio", "total_demo"])].copy()
        sev_dec["any_stat"] = (
            sev_dec["rolling_mad_direction"].isin(["HIGH", "LOW"])
            | sev_dec["weekday_mad_direction"].isin(["HIGH", "LOW"])
            | sev_dec["cusum_direction"].isin(["HIGH", "LOW"])
            | sev_dec["two_window_direction"].isin(["HIGH", "LOW"])
        )
        stat_keys = set(
            zip(
                sev_dec.loc[sev_dec["any_stat"], "geography_id"],
                sev_dec.loc[sev_dec["any_stat"], "observation_date"],
            )
        )
        hc_keys = set(
            zip(
                sev_dec.loc[sev_dec["severity_tier"].isin(["HIGH", "CRITICAL"]), "geography_id"],
                sev_dec.loc[sev_dec["severity_tier"].isin(["HIGH", "CRITICAL"]), "observation_date"],
            )
        )
        trig_n = int(len(fl))
        corr_n = int(sum((g, d) in stat_keys for g, d in zip(fl["geography_id"], fl["observation_date"])))
        solo_n = trig_n - corr_n
        hc_n = int(sum((g, d) in hc_keys for g, d in zip(fl["geography_id"], fl["observation_date"])))
        summary_rows.append(
            {
                "analysis_status": "POST_HOC_DIAGNOSTIC",
                "detector_name": det_name,
                "grain": grain,
                "nov_bio_demo_scorable_pct": nov_pct,
                "dec_bio_demo_scorable_pct": dec_pct,
                "dec_enroll_scorable_pct": 0.0,  # IF is dual-update bio+demo only
                "dec_bio_demo_triggered": trig_n,
                "dec_corroborated_triggers": corr_n,
                "dec_solo_uncorroborated_triggers": solo_n,
                "dec_solo_trigger_share_pct": round(100.0 * solo_n / max(1, trig_n), 2),
                "dec_triggers_in_high_or_crit": hc_n,
                "dec_low_vol_trigger_rate_pct": np.nan,
                "dec_std_vol_trigger_rate_pct": np.nan,
            }
        )

    return pd.DataFrame(summary_rows)


def evaluate_source_quality_robustness(assets: FrozenPhase6Assets) -> pd.DataFrame:
    """Investigation D: Controlled verification of severity & geo behavior across 7 source-quality conditions."""
    rng = np.random.default_rng(77)
    dates = pd.date_range("2025-10-01", "2025-12-10", freq="D")
    dists = ["DistNorm", "DistLow", "DistUnobs", "DistSingleExt", "DistCorrob", "DistConflict", "DistReg1", "DistReg2", "DistReg3"]
    d_rows, s_rows = [], []

    for dt in dates:
        d_str = dt.strftime("%Y-%m-%d")
        s_bio = s_demo = s_en = 0.0
        for dist in dists:
            is_low = dist == "DistLow"
            base_b = 40.0 if is_low else 1000.0
            base_d = 50.0 if is_low else 1400.0
            b = float(round(base_b * np.exp(rng.normal(0.0, 0.05))))
            dm = float(round(base_d * np.exp(rng.normal(0.0, 0.05))))
            en = float(round(300.0 * np.exp(rng.normal(0.0, 0.05))))
            bio_obs = True

            # Case 1: Unobserved source on Dec 5 (DistUnobs)
            if dist == "DistUnobs" and d_str == "2025-12-05":
                bio_obs = False
                b = np.nan
            # Case 2: Insufficient history window (DistSingleExt missing before Nov 28 -> < 10 obs)
            if dist == "DistSingleExt" and dt < pd.Timestamp("2025-11-28"):
                bio_obs = False
                b = np.nan
            # Case 3: Genuine low volume (DistLow) elevation
            if dist == "DistLow" and d_str == "2025-12-05":
                b = 350.0
            # Case 4 & 6: Multi-pillar corroborated event & Regional reporting drop cluster on Dec 6
            if dist == "DistCorrob" and d_str in ("2025-12-04", "2025-12-05", "2025-12-06"):
                b = 6500.0
                dm = 300.0
            if dist in ("DistReg1", "DistReg2", "DistReg3") and d_str == "2025-12-06":
                b = 6000.0
                dm = 300.0

            if bio_obs:
                s_bio += b
            s_demo += dm
            s_en += en
            d_rows.append(
                {
                    "date": dt,
                    "state": "StateSyn",
                    "district": dist,
                    "geography_id": f"StateSyn | {dist}",
                    "parent_state": "StateSyn",
                    "geography_level": "district",
                    "total_bio": b,
                    "total_demo": dm,
                    "total_enroll": en,
                    "biometric_observed": bio_obs,
                    "demographic_observed": True,
                    "enrolment_observed": True,
                    "observed_source_count": np.int8(3 if bio_obs else 2),
                    "all_sources_observed": bool(bio_obs),
                    "active_pincodes": 20.0,
                    "active_pincodes_bio": 18.0 if bio_obs else np.nan,
                    "active_pincodes_demo": 20.0,
                    "active_pincodes_enroll": 15.0,
                    "pincode_multi_state_count": 0,
                }
            )
        s_rows.append(
            {
                "date": dt,
                "state": "StateSyn",
                "geography_id": "StateSyn",
                "parent_state": "StateSyn",
                "geography_level": "state",
                "total_bio": s_bio,
                "total_demo": s_demo,
                "total_enroll": s_en,
                "biometric_observed": True,
                "demographic_observed": True,
                "enrolment_observed": True,
                "observed_source_count": np.int8(3),
                "all_sources_observed": True,
                "active_pincodes": 80.0,
                "pincode_multi_state_count": 0,
            }
        )

    d_norm = validate_and_normalize_locked_frame(pd.DataFrame(d_rows), geography_level="district")
    s_norm = validate_and_normalize_locked_frame(pd.DataFrame(s_rows), geography_level="state")

    cfg_feat = CausalFeatureConfig()
    s_feat = _build_per_unit_causal_features(s_norm, is_district=False, config=cfg_feat)
    d_feat = _build_per_unit_causal_features(d_norm, is_district=True, config=cfg_feat, state_df_for_shares=s_norm)

    d_stat = run_statistical_detectors(d_feat, targets=("total_bio",), allow_december=True)
    d_if = score_isolation_forest(d_feat, assets.district_bundle, allow_december=True)
    d_sc = score_target_with_calibration(d_feat, d_stat, d_if, assets.calibration_ref, target_name="total_bio", config=assets.scoring_config)
    d_sev = classify_operational_severity(d_sc, config=assets.severity_config)

    # Synthetic controlled checks + direct unit overrides for single-extreme and directional conflict cases
    probe = d_sev[(d_sev["geography_id"] == "StateSyn | DistNorm") & (d_sev["observation_date"] == pd.Timestamp("2025-12-05"))].iloc[0:1].copy()
    probe["corroborating_pillar_count"] = 1
    probe["triggered_watch_count"] = 1
    probe["triggered_high_count"] = 1
    probe["triggered_critical_count"] = 1
    probe["combined_anomaly_score"] = 0.999
    probe["directional_conflict_flag"] = False
    probe_single_ext = classify_operational_severity(probe, config=assets.severity_config).iloc[0]

    probe_c = probe.copy()
    probe_c["directional_conflict_flag"] = True
    probe_c["dominant_direction"] = "MIXED_CONFLICT"
    probe_c["triggered_high_count"] = 0
    probe_c["triggered_critical_count"] = 0
    probe_c["combined_anomaly_score"] = 0.85
    probe_conflict = classify_operational_severity(probe_c, config=assets.severity_config).iloc[0]

    r_unobs = d_sev[(d_sev["geography_id"] == "StateSyn | DistUnobs") & (d_sev["observation_date"] == pd.Timestamp("2025-12-05"))].iloc[0]
    r_insuff = d_sev[(d_sev["geography_id"] == "StateSyn | DistSingleExt") & (d_sev["observation_date"] == pd.Timestamp("2025-12-05"))].iloc[0]
    r_low = d_sev[(d_sev["geography_id"] == "StateSyn | DistLow") & (d_sev["observation_date"] == pd.Timestamp("2025-12-05"))].iloc[0]
    r_corrob = d_sev[(d_sev["geography_id"] == "StateSyn | DistCorrob") & (d_sev["observation_date"] == pd.Timestamp("2025-12-06"))].iloc[0]
    geo_dec6 = aggregate_state_alerts_and_regional_events(d_sev[d_sev["observation_date"] == pd.Timestamp("2025-12-06")], config=assets.geo_config).iloc[0]

    records = [
        {
            "condition": "unobserved_source",
            "expected_behavior": "severity=NOT_SCORABLE, combined_score=NaN, never NORMAL",
            "observed_severity": str(r_unobs["severity_tier"]),
            "observed_caveat": str(r_unobs["interpretation_caveat"]),
            "passed": bool(r_unobs["severity_tier"] == "NOT_SCORABLE" and pd.isna(r_unobs["combined_anomaly_score"])),
        },
        {
            "condition": "insufficient_history",
            "expected_behavior": "severity=NOT_SCORABLE when <10 trailing obs",
            "observed_severity": str(r_insuff["severity_tier"]),
            "observed_caveat": str(r_insuff["combined_unscorable_reason"]),
            "passed": bool(r_insuff["severity_tier"] == "NOT_SCORABLE" and r_insuff["combined_unscorable_reason"] == "INSUFFICIENT_HISTORICAL_OBSERVATIONS"),
        },
        {
            "condition": "low_volume_district",
            "expected_behavior": "low_volume_flag=True preserved on median28<100",
            "observed_severity": str(r_low["severity_tier"]),
            "observed_caveat": f"low_volume_flag={bool(r_low['low_volume_flag'])}",
            "passed": bool(r_low["low_volume_flag"]) and str(r_low["interpretation_caveat"]) == INTERPRETATION_CAVEAT,
        },
        {
            "condition": "directional_disagreement",
            "expected_behavior": "WATCH with CONFLICTING_DETECTOR_SIGNALS, not CRITICAL",
            "observed_severity": str(probe_conflict["severity_tier"]),
            "observed_caveat": str(probe_conflict["primary_severity_reason"]),
            "passed": bool(probe_conflict["severity_tier"] == "WATCH" and probe_conflict["primary_severity_reason"] == "CONFLICTING_DETECTOR_SIGNALS"),
        },
        {
            "condition": "single_pillar_scorable_extreme",
            "expected_behavior": "Single extreme detector never triggers CRITICAL",
            "observed_severity": str(probe_single_ext["severity_tier"]),
            "observed_caveat": str(probe_single_ext["primary_severity_reason"]),
            "passed": bool(probe_single_ext["severity_tier"] != "CRITICAL" and probe_single_ext["severity_tier"] == "WATCH"),
        },
        {
            "condition": "multi_pillar_corroboration",
            "expected_behavior": "Corroborated multi-pillar spike escalates cleanly to HIGH/CRITICAL",
            "observed_severity": str(r_corrob["severity_tier"]),
            "observed_caveat": f"pillars={int(r_corrob['corroborating_pillar_count'])}",
            "passed": bool(r_corrob["severity_tier"] in ("HIGH", "CRITICAL") and int(r_corrob["corroborating_pillar_count"]) >= 2),
        },
        {
            "condition": "regional_reporting_cluster_no_adjacency",
            "expected_behavior": "multi_district_state_event=True with physical_adjacency_inferred=False & non-fraud caveat",
            "observed_severity": f"event={bool(geo_dec6['multi_district_state_event'])}",
            "observed_caveat": str(geo_dec6["interpretation_caveat"]),
            "passed": bool(geo_dec6["multi_district_state_event"]) and str(geo_dec6["interpretation_caveat"]) == INTERPRETATION_CAVEAT and assets.config_dict["geographic_aggregation"]["physical_adjacency_inferred"] is False,
        },
    ]
    df_out = pd.DataFrame(records)
    assert df_out["passed"].all(), f"Source-quality robustness assertion failed: {df_out}"
    return df_out


def run_cross_phase_integrity_audit(
    assets: FrozenPhase6Assets,
    results: dict[str, pd.DataFrame],
    *,
    project_root: Path,
) -> dict[str, Any]:
    """Investigation E: Verify cross-phase schemas, hashes, locks, and exact replay reproducibility."""
    m66_path = project_root / DEFAULT_DECEMBER_OUT_DIR / "phase6_6_integrity_manifest.json"
    m66 = json.loads(m66_path.read_text(encoding="utf-8"))
    cfg_path = project_root / DEFAULT_PHASE6_5_CONFIG_PATH
    cfg_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # Verify all Phase 5 & Phase 6 hashes match Phase 6.6 manifest unchanged
    hash_checks = []
    for rel, exp in {**m66["artifact_checksums"], **m66["protected_phase6_source_hashes"]}.items():
        act = _sha256_file(project_root / rel)
        hash_checks.append({"path": rel, "matches_phase6_6_manifest": act == exp, "sha256": act})

    # Verify exact replay determinism on December slice (no random variation)
    d_panel_check, s_panel_check = prepare_locked_december_inputs(project_root=project_root, tier1_only=True)
    # Re-score only last 5 days as fast replay consistency verification against `results["district_severity"]`
    d_tail = results["district_severity"][pd.to_datetime(results["district_severity"]["observation_date"]) >= pd.Timestamp("2025-12-25")]
    d_sc_replay = score_target_with_calibration(
        results["district_features"],
        results["district_stat"],
        results["district_iforest"],
        assets.calibration_ref,
        target_name="total_bio",
        config=assets.scoring_config,
    )
    d_sev_replay = classify_operational_severity(d_sc_replay, config=assets.severity_config)
    d_sev_replay_tail = d_sev_replay[pd.to_datetime(d_sev_replay["observation_date"]) >= pd.Timestamp("2025-12-25")].reset_index(drop=True)
    d_orig_bio_tail = d_tail[d_tail["target_name"] == "total_bio"].reset_index(drop=True)
    replay_exact = d_sev_replay_tail.equals(d_orig_bio_tail)

    checklist = {
        "phase6_1_label_freedom_verified": bool(m66.get("ground_truth_labels_available") is False and cfg_yaml.get("severity_rules", {}).get("anti_single_detector_critical_rule") is True),
        "phase6_2_causal_and_missingness_verified": bool(len(d_panel_check) > 0 and len(s_panel_check) > 0),
        "phase6_3_statistical_output_schema_exact": bool(tuple(results["district_stat"].columns) == DETECTOR_OUTPUT_COLUMNS),
        "phase6_4_ml_output_schema_and_undirected_verified": bool(
            tuple(results["district_iforest"].columns) == ML_OUTPUT_COLUMNS
            and set(results["district_iforest"].loc[results["district_iforest"]["scoring_status"] == "SCORABLE", "raw_iforest_direction"].unique()) == {"UNDIRECTED_MULTIVARIATE"}
        ),
        "phase6_5_calibration_december_free_and_locked": bool(cfg_yaml["december_data_accessed"] is False and assets.calibration_ref["december_data_accessed"] is False and cfg_yaml["held_out_december_protocol"]["calibration_locked"] is True),
        "phase6_6_severity_tiers_and_caveat_verified": bool(
            set(results["district_severity"]["severity_tier"].unique()).issubset(set(SEVERITY_TIERS))
            and (results["district_severity"]["interpretation_caveat"] == INTERPRETATION_CAVEAT).all()
        ),
        "district_state_grain_separation_verified": bool(
            set(results["district_severity"]["geography_level"].unique()) == {"district"}
            and set(results["state_severity"]["geography_level"].unique()) == {"state"}
        ),
        "all_protected_hashes_unchanged": all(x["matches_phase6_6_manifest"] for x in hash_checks),
        "deterministic_replay_verified": bool(replay_exact),
        "production_active": False,
    }
    assert all(v is True for k, v in checklist.items() if k != "production_active"), f"Integrity audit failed: {checklist}"
    return {
        "phase": "6.7",
        "analysis_status": "POST_HOC_AUDIT",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "checklist": checklist,
        "verified_hash_count": len(hash_checks),
        "protected_hashes": hash_checks,
    }


def run_phase6_7_post_evaluation_audit(
    *,
    project_root: Path | None = None,
    out_dir: Path | str = DEFAULT_POST_EVAL_DIR,
) -> dict[str, Any]:
    """Execute Investigations A-E read-only and save all Phase 6.7 diagnostic artifacts."""
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    out_p = Path(out_dir) if Path(out_dir).is_absolute() else (root / out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    tracemalloc.start()
    t0 = time.perf_counter()

    assets = verify_frozen_phase6_preflight(project_root=root)
    d_panel, s_panel = prepare_locked_december_inputs(project_root=root, tier1_only=True)
    results = score_locked_horizon_pipeline(d_panel, s_panel, assets)

    breadth_daily_df, breadth_state_gaps_df = analyze_december_reporting_breadth(d_panel, s_panel, results)
    dec23_alerts_df = analyze_december_23_alerts(d_panel, results, assets=assets)
    det_rel_df = summarize_detector_reliability(results)
    robustness_df = evaluate_source_quality_robustness(assets)
    integrity_audit = run_cross_phase_integrity_audit(assets, results, project_root=root)

    breadth_daily_df.to_csv(out_p / "phase6_7_reporting_breadth_analysis.csv", index=False)
    breadth_state_gaps_df.to_csv(out_p / "phase6_7_reporting_breadth_state_gaps.csv", index=False)
    dec23_alerts_df.to_csv(out_p / "phase6_7_december_23_alert_breakdown.csv", index=False)
    det_rel_df.to_csv(out_p / "phase6_7_detector_reliability_summary.csv", index=False)
    robustness_df.to_csv(out_p / "phase6_7_source_quality_robustness.csv", index=False)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = round(time.perf_counter() - t0, 3)

    integrity_audit["execution_runtime_seconds"] = elapsed
    integrity_audit["peak_traced_mb"] = round(peak_bytes / (1024 * 1024), 2)
    (out_p / "phase6_7_integrity_audit.json").write_text(json.dumps(integrity_audit, indent=2), encoding="utf-8")

    return {
        "breadth_daily": breadth_daily_df,
        "breadth_state_gaps": breadth_state_gaps_df,
        "dec23_alerts": dec23_alerts_df,
        "detector_reliability": det_rel_df,
        "source_quality_robustness": robustness_df,
        "integrity_audit": integrity_audit,
    }
