"""Artifact-backed Anomaly Detection service (Phase 8.3)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

from ..core.errors import DashboardApiError, ErrorCode
from ..schemas.anomalies import (
    AnomalyAlertRecord,
    AnomalyAlertsResponse,
    AnomalyMetadataResponse,
    AnomalySeriesPoint,
    AnomalySeriesResponse,
    AnomalySummaryResponse,
    DecemberDailyPatternRow,
    DetectorReliabilityRow,
    DetectorSpecItem,
    DetectorSummaryRow,
    SeveritySummaryRow,
)
from .data_access import (
    BoundedLRUCache,
    ReadOnlyArtifactStore,
    clean_bool,
    clean_float,
    clean_int,
    paginate_items,
)

CATEGORY_TO_TARGET = {
    "biometric": "total_bio",
    "demographic": "total_demo",
    "enrolment": "total_enroll",
}
TARGET_TO_CATEGORY = {v: k for k, v in CATEGORY_TO_TARGET.items()}
SEVERITY_ORDER = {"CRITICAL": 3, "HIGH": 2, "WATCH": 1, "NORMAL": 0, "NOT_SCORABLE": -1}
INTERPRETATION_CAVEAT = "OPERATIONAL_ANOMALY_INDICATOR_NOT_FRAUD_OR_DEMAND"


class AnomalyService:
    """Serves Phase 6 anomaly summaries, alerts, and cached single-unit causal series."""

    def __init__(self, store: ReadOnlyArtifactStore) -> None:
        self._store = store
        self._frozen_assets: Any = None
        self._unit_series_cache = BoundedLRUCache(maxsize=64)
        self._metadata_cache: AnomalyMetadataResponse | None = None

    def _ensure_repo_on_sys_path(self) -> Path:
        root = self._store.settings.repo_root.resolve()
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        return root

    def _get_or_load_frozen_assets(self) -> Any:
        if self._frozen_assets is not None:
            return self._frozen_assets
        root = self._ensure_repo_on_sys_path()
        from src.anomaly_detection.december_evaluation import verify_frozen_phase6_preflight

        self._frozen_assets = verify_frozen_phase6_preflight(
            project_root=root,
            config_path=self._store.resolve_path("phase6_5_anomaly_calibration"),
            calibration_json_path=self._store.resolve_path("phase6_5_calibration_reference"),
            district_model_path=self._store.resolve_path("district_iforest_model"),
            state_model_path=self._store.resolve_path("state_iforest_model"),
        )
        return self._frozen_assets

    def _score_single_unit_lazy(self, geography_level: str, geography_id: str) -> pd.DataFrame:
        """Lazily score ONE requested state or district using frozen Phase 6 pipeline without refitting."""
        cache_key = (geography_level, geography_id)
        cached_unit = self._unit_series_cache.get(cache_key)
        if cached_unit is not None:
            return cached_unit

        root = self._ensure_repo_on_sys_path()
        from src.anomaly_detection.data_prep import DISTRICT_SELECT_COLUMNS, STATE_SELECT_COLUMNS
        from src.anomaly_detection.december_evaluation import validate_and_normalize_locked_frame
        from src.anomaly_detection.feature_builder import (
            APPLICABLE_ANOMALY_TARGETS,
            CausalFeatureConfig,
            _build_per_unit_causal_features,
        )
        from src.anomaly_detection.ml_detectors import score_isolation_forest
        from src.anomaly_detection.scoring import score_target_with_calibration
        from src.anomaly_detection.severity import classify_operational_severity
        from src.anomaly_detection.statistical_detectors import run_statistical_detectors

        assets = self._get_or_load_frozen_assets()
        start_ts = pd.Timestamp("2025-09-01")
        end_ts = pd.Timestamp("2025-12-31")

        parent_state = geography_id.split(" | ", 1)[0] if geography_level == "district" else geography_id
        s_raw = self._store.read_parquet_projected(
            "state_daily_features",
            columns=list(STATE_SELECT_COLUMNS),
            filters=[
                ("state", "=", parent_state),
                ("date", ">=", start_ts),
                ("date", "<=", end_ts),
            ],
        )
        if s_raw.empty:
            raise DashboardApiError(
                status_code=404,
                code=ErrorCode.RESOURCE_NOT_FOUND,
                message=f"No Sep-Dec state operational history found for '{parent_state}'.",
            )
        s_norm = validate_and_normalize_locked_frame(s_raw, geography_level="state")
        s_norm["cohort_eligible"] = True
        s_norm["cohort_tier"] = "eligible_state_pooled"

        cfg_feat = CausalFeatureConfig()
        if geography_level == "state":
            unit_feat = _build_per_unit_causal_features(
                s_norm, is_district=False, config=cfg_feat, state_df_for_shares=None
            )
            bundle = assets.state_bundle
            artifact_ref = str(assets.state_meta["artifact_filename"])
        else:
            dist_name = geography_id.split(" | ", 1)[1]
            d_raw = self._store.read_parquet_projected(
                "district_daily_features",
                columns=list(DISTRICT_SELECT_COLUMNS),
                filters=[
                    ("state", "=", parent_state),
                    ("district", "=", dist_name),
                    ("date", ">=", start_ts),
                    ("date", "<=", end_ts),
                ],
            )
            if d_raw.empty:
                raise DashboardApiError(
                    status_code=404,
                    code=ErrorCode.RESOURCE_NOT_FOUND,
                    message=f"No Sep-Dec district history found for '{geography_id}'.",
                )
            d_norm = validate_and_normalize_locked_frame(d_raw, geography_level="district")
            d_norm["cohort_eligible"] = True
            d_norm["cohort_tier"] = "sufficiently_observed"
            unit_feat = _build_per_unit_causal_features(
                d_norm, is_district=True, config=cfg_feat, state_df_for_shares=s_norm
            )
            bundle = assets.district_bundle
            artifact_ref = str(assets.district_meta["artifact_filename"])

        stat_df = run_statistical_detectors(
            unit_feat, targets=APPLICABLE_ANOMALY_TARGETS, allow_december=True
        )
        if_df = score_isolation_forest(
            unit_feat, bundle, artifact_reference=artifact_ref, allow_december=True
        )
        sev_frames = []
        for tgt in APPLICABLE_ANOMALY_TARGETS:
            sc = score_target_with_calibration(
                unit_feat,
                stat_df,
                if_df,
                assets.calibration_ref,
                target_name=tgt,
                config=assets.scoring_config,
            )
            sev_frames.append(classify_operational_severity(sc, config=assets.severity_config))
        combined = pd.concat(sev_frames, ignore_index=True)
        self._unit_series_cache.set(cache_key, combined)
        return combined

    def get_metadata(self) -> AnomalyMetadataResponse:
        if self._metadata_cache is not None:
            return self._metadata_cache
        cfg = self._store.read_yaml("phase6_5_anomaly_calibration") or {}
        p66_man = self._store.read_json("phase6_6_integrity_manifest")
        p66_spec = self._store.read_json("phase6_6_special_investigations")
        elig_df = self._store.read_csv("forecast_eligibility_summary")

        states = sorted(
            elig_df[elig_df["geography_level"] == "state"]["geography_id"].astype(str).tolist()
        )
        dist_df = elig_df[
            (elig_df["geography_level"] == "district") & (elig_df["cohort_eligible"].astype(bool))
        ]
        by_state: dict[str, list[str]] = {st: [] for st in states}
        for gid in sorted(dist_df["geography_id"].astype(str).tolist()):
            if " | " in gid:
                st, _ = gid.split(" | ", 1)
                by_state.setdefault(st, []).append(gid)

        dt = cfg.get("detector_thresholds", {})
        watch_f = dt.get("watch_min_abs_floors", {})
        high_f = dt.get("high_min_abs_floors", {})
        crit_f = dt.get("critical_min_abs_floors", {})
        pf = cfg.get("pillar_fusion", {})
        weights = {str(k): float(v) for k, v in pf.get("weights", {}).items()}
        splits = cfg.get("chronological_splits", {})

        detectors = [
            DetectorSpecItem(
                detector_id="rolling_median_mad",
                detector_type="statistical",
                pillar="point",
                description="Modified Z-score over strictly causal trailing 28-day median & MAD (min 10 obs; zero-MAD masked NOT_SCORABLE).",
                watch_floor=clean_float(watch_f.get("rolling_median_mad")),
                high_floor=clean_float(high_f.get("rolling_median_mad")),
                critical_floor=clean_float(crit_f.get("rolling_median_mad")),
            ),
            DetectorSpecItem(
                detector_id="weekday_stratified_mad",
                detector_type="statistical",
                pillar="point",
                description="Modified Z-score against strictly prior same-weekday history ([t-56, t-7]), neutralizing weekly operational cycles.",
                watch_floor=clean_float(watch_f.get("weekday_stratified_mad")),
                high_floor=clean_float(high_f.get("weekday_stratified_mad")),
                critical_floor=clean_float(crit_f.get("weekday_stratified_mad")),
            ),
            DetectorSpecItem(
                detector_id="cusum_persistent_shift",
                detector_type="statistical",
                pillar="shift",
                description="Two-sided standardized log1p CUSUM with gap decay (2-3d) and reset (>=4d).",
                watch_floor=clean_float(watch_f.get("cusum_persistent_shift")),
                high_floor=clean_float(high_f.get("cusum_persistent_shift")),
                critical_floor=clean_float(crit_f.get("cusum_persistent_shift")),
            ),
            DetectorSpecItem(
                detector_id="two_window_median_shift",
                detector_type="statistical",
                pillar="shift",
                description="Compares trailing 7-day median against trailing 28-day baseline excluding current observation y_t.",
                watch_floor=clean_float(watch_f.get("two_window_median_shift")),
                high_floor=clean_float(high_f.get("two_window_median_shift")),
                critical_floor=clean_float(crit_f.get("two_window_median_shift")),
            ),
            DetectorSpecItem(
                detector_id="district_isolation_forest",
                detector_type="ml_multivariate",
                pillar="multivariate",
                description="Pooled district dual_update_core Isolation Forest (9 scale-invariant predictors, contamination=0.02, fit Sep 1-Nov 9).",
                watch_floor=None,
                high_floor=None,
                critical_floor=None,
            ),
            DetectorSpecItem(
                detector_id="state_isolation_forest",
                detector_type="ml_multivariate",
                pillar="multivariate",
                description="Separate state_dual_update Isolation Forest (10 predictors across 36 states, contamination=0.02, fit Sep 1-Nov 9).",
                watch_floor=None,
                high_floor=None,
                critical_floor=None,
            ),
        ]

        self._metadata_cache = AnomalyMetadataResponse(
            categories=["biometric", "demographic", "enrolment"],
            target_names=["total_bio", "total_demo", "total_enroll"],
            severity_tiers=["CRITICAL", "HIGH", "WATCH", "NORMAL", "NOT_SCORABLE"],
            periods=["all", "dec_holdout", "nov_val"],
            source_views=["state_daily", "district_rollup", "dec23_posthoc"],
            states=states,
            districts_by_state=by_state,
            detectors=detectors,
            pillar_weights=weights,
            calibration_window=" to ".join(splits.get("calibration_train", ["2025-09-01", "2025-11-09"])),
            validation_window=" to ".join(splits.get("validation", ["2025-11-10", "2025-11-29"])),
            heldout_window=" to ".join(splits.get("held_out_locked", ["2025-12-01", "2025-12-31"])),
            calibration_locked=bool(
                cfg.get("held_out_december_protocol", {}).get("calibration_locked", True)
            ),
            no_refit_verified=bool(p66_man.get("no_refit_verified", True)),
            ground_truth_labels_available=bool(p66_man.get("ground_truth_labels_available", False)),
            missing_december_enrolment_days=int(
                p66_spec.get("inv1_missing_enrolment_20_days", {}).get(
                    "state_dec_missing_enrolment_calendar_days", 20
                )
            ),
            governance_caveats=[
                "Zero verified fraud or operational incident labels exist in this repository.",
                "Anomaly flags indicate statistical/multivariate operational deviations, never confirmed fraud.",
                "Unobserved source days (including 20 missing Dec enrolment days) remain NOT_SCORABLE, never 0.",
                "Single-detector extremes are capped at WATCH; CRITICAL requires >=2 corroborating pillars and >=14d history.",
                "Persisted row-level district-day rollups are aggregated per district/target; full daily detector signals for a single geography are scored lazily on demand from frozen Phase 6 artifacts.",
            ],
        )
        return self._metadata_cache

    def get_summary(
        self,
        *,
        period: str = "all",
        geography_level: str = "all",
        target_name: str = "all",
    ) -> AnomalySummaryResponse:
        sev_dec = self._store.read_csv("phase6_6_severity_summary")
        det_df = self._store.read_csv("phase6_6_detector_summary")
        daily_df = self._store.read_csv("phase6_6_december_daily_pattern")
        rel_df = self._store.read_csv("phase6_7_detector_reliability_summary")
        p66_man = self._store.read_json("phase6_6_integrity_manifest")

        if period != "all":
            sev_dec = sev_dec[sev_dec["period"] == period]
            det_df = det_df[det_df["period"] == period]
        if geography_level != "all":
            sev_dec = sev_dec[sev_dec["geography_level"] == geography_level]
            det_df = det_df[det_df["grain"] == geography_level]
        if target_name != "all":
            sev_dec = sev_dec[sev_dec["target_name"] == target_name]
            det_df = det_df[det_df["target_name"] == target_name]

        severity_rows = [
            SeveritySummaryRow(
                period=str(r["period"]),
                geography_level=str(r["geography_level"]),
                target_name=str(r["target_name"]),
                total_rows=int(r["total_rows"]),
                scorable_rows=int(r["scorable_rows"]),
                scorable_pct=round(float(r["scorable_pct"]), 2),
                not_scorable_rows=int(r["not_scorable_rows"]),
                normal_count=int(r["normal_count"]),
                watch_count=int(r["watch_count"]),
                high_count=int(r["high_count"]),
                critical_count=int(r["critical_count"]),
                high_critical_combined_count=int(r["high_critical_combined_count"]),
                high_critical_rate_pct=round(float(r["high_critical_rate_pct"]), 2),
            )
            for _, r in sev_dec.iterrows()
        ]

        detector_rows = [
            DetectorSummaryRow(
                period=str(r["period"]),
                grain=str(r["grain"]),
                target_name=str(r["target_name"]),
                detector_name=str(r["detector_name"]),
                total_rows=int(r["total_rows"]),
                scorable_rows=int(r["scorable_rows"]),
                scorable_pct=round(float(r["scorable_pct"]), 2),
                not_scorable_rows=int(r["not_scorable_rows"]),
                default_high_count=int(r["default_high_count"]),
                default_low_count=int(r["default_low_count"]),
                abs_q50=clean_float(r["abs_q50"], 4),
                abs_q95=clean_float(r["abs_q95"], 4),
                abs_q98=clean_float(r["abs_q98"], 4),
                abs_max=clean_float(r["abs_max"], 4),
            )
            for _, r in det_df.iterrows()
        ]

        daily_pattern = [
            DecemberDailyPatternRow(
                date=str(r["date"]),
                scorable_rows=int(r["scorable_rows"]),
                watch_count=int(r["watch_count"]),
                high_count=int(r["high_count"]),
                critical_count=int(r["critical_count"]),
                high_crit_rate_pct=round(float(r["high_crit_rate_pct"]), 2),
            )
            for _, r in daily_df.sort_values("date").iterrows()
        ]

        rel_rows = [
            DetectorReliabilityRow(
                detector_name=str(r["detector_name"]),
                grain=str(r["grain"]),
                nov_bio_demo_scorable_pct=round(float(r["nov_bio_demo_scorable_pct"]), 2),
                dec_bio_demo_scorable_pct=round(float(r["dec_bio_demo_scorable_pct"]), 2),
                dec_enroll_scorable_pct=round(float(r["dec_enroll_scorable_pct"]), 2),
                dec_bio_demo_triggered=int(r["dec_bio_demo_triggered"]),
                dec_corroborated_triggers=int(r["dec_corroborated_triggers"]),
                dec_solo_uncorroborated_triggers=int(r["dec_solo_uncorroborated_triggers"]),
                dec_solo_trigger_share_pct=round(float(r["dec_solo_trigger_share_pct"]), 2),
                dec_triggers_in_high_or_crit=int(r["dec_triggers_in_high_or_crit"]),
            )
            for _, r in rel_df.iterrows()
        ]

        return AnomalySummaryResponse(
            ground_truth_labels_available=bool(p66_man.get("ground_truth_labels_available", False)),
            calibration_locked=True,
            severity_rows=severity_rows,
            detector_rows=detector_rows,
            daily_december_pattern=daily_pattern,
            reliability_rows=rel_rows,
        )

    def get_alerts(
        self,
        *,
        source_view: str = "state_daily",
        period: str = "dec_holdout",
        state: str | None = None,
        district: str | None = None,
        target_name: str | None = None,
        category: str | None = None,
        min_severity: str | None = None,
        multi_district_only: bool = False,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> AnomalyAlertsResponse:
        if source_view not in ("state_daily", "district_rollup", "dec23_posthoc"):
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported source_view '{source_view}'.",
            )
        if category:
            if category not in CATEGORY_TO_TARGET:
                raise DashboardApiError(
                    status_code=422,
                    code=ErrorCode.VALIDATION_ERROR,
                    message=f"Unsupported category '{category}'. Expected biometric, demographic, or enrolment.",
                )
            target_name = CATEGORY_TO_TARGET[category]

        min_rank = SEVERITY_ORDER.get(min_severity, -1) if min_severity else -1
        records: list[AnomalyAlertRecord] = []

        if source_view == "state_daily":
            frames = []
            if period in ("dec_holdout", "all"):
                f_dec = self._store.read_csv("phase6_6_geographic_rollup").copy()
                f_dec["__period"] = "dec_holdout"
                frames.append(f_dec)
            if period in ("nov_val", "all"):
                f_val = self._store.read_csv("phase6_5_validation_state_geo_rollup").copy()
                f_val["__period"] = "nov_val"
                frames.append(f_val)
            df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            if not df.empty:
                if state:
                    df = df[df["state"] == state]
                if target_name:
                    df = df[df["target_name"] == target_name]
                if multi_district_only:
                    df = df[df["multi_district_state_event"].astype(bool)]
                if start_date:
                    df = df[df["observation_date"].astype(str) >= start_date]
                if end_date:
                    df = df[df["observation_date"].astype(str) <= end_date]

                df["__sev_rank"] = df["state_direct_severity_tier"].astype(str).map(SEVERITY_ORDER).fillna(-1)
                if min_severity:
                    df = df[
                        (df["__sev_rank"] >= min_rank)
                        | (df["high_or_critical_district_count"] > 0 if min_rank >= 2 else False)
                    ]
                df = df.sort_values(
                    ["__sev_rank", "high_or_critical_district_count", "state_direct_combined_score", "observation_date"],
                    ascending=[False, False, False, False],
                )
                for _, r in df.iterrows():
                    tgt = str(r["target_name"])
                    tier = str(r["state_direct_severity_tier"])
                    md_event = clean_bool(r["multi_district_state_event"])
                    hc_dist = int(r["high_or_critical_district_count"])
                    sc_dist = int(r["scorable_district_count"])
                    tot_dist = int(r["total_cohort_districts"])
                    records.append(
                        AnomalyAlertRecord(
                            source_view="state_daily",
                            analysis_status=f"FROZEN_{str(r['__period']).upper()}",
                            observation_date=str(r["observation_date"]),
                            geography_level="state",
                            geography_id=str(r["state"]),
                            parent_state=str(r["state"]),
                            target_name=tgt,
                            category=TARGET_TO_CATEGORY.get(tgt, tgt),
                            severity_tier=tier,
                            combined_score=clean_float(r["state_direct_combined_score"], 4),
                            corroborating_pillar_count=None,
                            dominant_direction=None,
                            detector_evidence={
                                "state_iforest_binary_flag": clean_bool(r["state_iforest_binary_flag"]),
                                "high_or_critical_district_count": hc_dist,
                                "scorable_district_count": sc_dist,
                                "total_cohort_districts": tot_dist,
                                "high_critical_district_share": clean_float(r["high_critical_district_share"], 4),
                                "state_persistence_streak_days": int(r["state_persistence_streak_days"]),
                                "persistent_regional_shift_flag": clean_bool(r["persistent_regional_shift_flag"]),
                            },
                            low_volume_flag=False,
                            multi_district_state_event=md_event,
                            interpretation_caveat=str(r["interpretation_caveat"]),
                            explanation=(
                                f"State tier={tier}; {hc_dist}/{sc_dist} scorable Tier-1 districts flagged HIGH/CRITICAL"
                                + (" (multi-district cluster threshold met)." if md_event else ".")
                            ),
                        )
                    )
            disclaimer = (
                "Persisted state-day & district-rollup severity ledger from locked Phase 6.5/6.6 outputs (no December refit)."
            )
        elif source_view == "district_rollup":
            df = self._store.read_csv("phase6_6_district_geographic_rollup")
            if state:
                df = df[df["parent_state"] == state]
            if district:
                df = df[df["geography_id"] == district]
            if target_name:
                df = df[df["target_name"] == target_name]
            if min_severity:
                if min_severity == "CRITICAL":
                    df = df[df["critical_count"] > 0]
                elif min_severity == "HIGH":
                    df = df[(df["high_count"] > 0) | (df["critical_count"] > 0)]
                elif min_severity == "WATCH":
                    df = df[(df["watch_count"] > 0) | (df["high_or_critical_count"] > 0)]
            df = df.sort_values(
                ["high_or_critical_count", "max_combined_score", "watch_count"],
                ascending=[False, False, False],
            )
            for _, r in df.iterrows():
                tgt = str(r["target_name"])
                crit_c = int(r["critical_count"])
                high_c = int(r["high_count"])
                watch_c = int(r["watch_count"])
                sc_c = int(r["scorable_rows"])
                tier = "CRITICAL" if crit_c > 0 else ("HIGH" if high_c > 0 else ("WATCH" if watch_c > 0 else ("NOT_SCORABLE" if sc_c == 0 else "NORMAL")))
                records.append(
                    AnomalyAlertRecord(
                        source_view="district_rollup",
                        analysis_status="FROZEN_DEC_DISTRICT_ROLLUP",
                        observation_date=None,
                        geography_level="district",
                        geography_id=str(r["geography_id"]),
                        parent_state=str(r["parent_state"]),
                        target_name=tgt,
                        category=TARGET_TO_CATEGORY.get(tgt, tgt),
                        severity_tier=tier,
                        combined_score=clean_float(r["max_combined_score"], 4),
                        corroborating_pillar_count=None,
                        dominant_direction=None,
                        detector_evidence={
                            "scorable_rows": sc_c,
                            "not_scorable_rows": int(r["not_scorable_rows"]),
                            "watch_count": watch_c,
                            "high_count": high_c,
                            "critical_count": crit_c,
                            "high_or_critical_count": int(r["high_or_critical_count"]),
                            "high_critical_rate_pct": clean_float(r["high_critical_rate_pct"], 2),
                            "max_persistence_streak_days": int(r["max_persistence_streak_days"]),
                        },
                        low_volume_flag=clean_bool(r["low_volume_district"]),
                        multi_district_state_event=False,
                        interpretation_caveat=INTERPRETATION_CAVEAT,
                        explanation=(
                            f"Dec summary across {sc_c}/29 scorable days: {crit_c} CRITICAL, {high_c} HIGH, {watch_c} WATCH."
                        ),
                    )
                )
            disclaimer = (
                "District-level December rollup across 759 Tier-1 districts. Click any district to inspect lazy single-district daily detector scores."
            )
        else:
            df = self._store.read_csv("phase6_7_december_23_alert_breakdown")
            if state:
                df = df[df["parent_state"] == state]
            if district:
                df = df[df["geography_id"] == district]
            if target_name:
                df = df[df["target_name"] == target_name]
            if min_severity:
                df = df[df["severity_tier"].astype(str).map(SEVERITY_ORDER).fillna(-1) >= min_rank]
            df = df.sort_values(["combined_anomaly_score", "severity_tier"], ascending=[False, False])
            for _, r in df.iterrows():
                tgt = str(r["target_name"])
                diag_cat = str(r["diagnostic_category"])
                records.append(
                    AnomalyAlertRecord(
                        source_view="dec23_posthoc",
                        analysis_status=str(r["analysis_status"]),
                        observation_date=str(r["observation_date"]),
                        geography_level="district",
                        geography_id=str(r["geography_id"]),
                        parent_state=str(r["parent_state"]),
                        target_name=tgt,
                        category=TARGET_TO_CATEGORY.get(tgt, tgt),
                        severity_tier=str(r["severity_tier"]),
                        combined_score=clean_float(r["combined_anomaly_score"], 4),
                        corroborating_pillar_count=clean_int(r["corroborating_pillar_count"]),
                        dominant_direction=str(r["dominant_direction"]),
                        detector_evidence={
                            "rolling_mad_score": clean_float(r["rolling_mad_score"], 3),
                            "weekday_mad_score": clean_float(r["weekday_mad_score"], 3),
                            "cusum_score": clean_float(r["cusum_score"], 3),
                            "two_window_score": clean_float(r["two_window_score"], 3),
                            "iforest_percentile": clean_float(r["iforest_percentile"], 4),
                            "iforest_binary_flag": clean_bool(r["iforest_binary_flag"]),
                            "raw_observed_value": clean_float(r["raw_observed_value"], 1),
                            "trailing_28d_median": clean_float(r["trailing_28d_median"], 1),
                            "diagnostic_category": diag_cat,
                        },
                        low_volume_flag=clean_bool(r["low_volume_flag"]),
                        multi_district_state_event=False,
                        interpretation_caveat=INTERPRETATION_CAVEAT,
                        explanation=f"POST-HOC Dec 23 forensic record ({diag_cat}); {int(r['corroborating_pillar_count'])} corroborated pillars.",
                    )
                )
            disclaimer = (
                "POST-HOC forensic breakdown of the 56 December 23 district alerts (40 bio + 16 demo during the Dec 21-24 biometric contraction)."
            )

        paged, pagination = paginate_items(records, limit=limit, offset=offset)
        return AnomalyAlertsResponse(
            source_view=source_view,
            data_disclaimer=disclaimer,
            ground_truth_labels_available=False,
            pagination=pagination,
            alerts=paged,
        )

    def get_series(
        self,
        *,
        geography_level: str,
        geography_id: str,
        target_name: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> AnomalySeriesResponse:
        if geography_level not in ("state", "district"):
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message="Anomaly series supports 'state' or 'district' geography_level.",
            )
        if target_name not in ("total_bio", "total_demo", "total_enroll"):
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported anomaly target '{target_name}'.",
            )
        if geography_level == "district" and " | " not in geography_id:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message="District geography_id must follow canonical '<State> | <District>' format.",
            )

        rollup_lookup: dict[str, Any] = {}
        if geography_level == "state":
            val_r = self._store.read_csv("phase6_5_validation_state_geo_rollup")
            dec_r = self._store.read_csv("phase6_6_geographic_rollup")
            both = pd.concat([val_r, dec_r], ignore_index=True)
            sub_r = both[(both["state"] == geography_id) & (both["target_name"] == target_name)]
            for _, rr in sub_r.iterrows():
                rollup_lookup[str(rr["observation_date"])] = rr

        scored_df = self._score_single_unit_lazy(geography_level, geography_id)
        sub = scored_df[scored_df["target_name"] == target_name].copy()
        sub["date_str"] = pd.to_datetime(sub["observation_date"]).dt.strftime("%Y-%m-%d")
        sub = sub.sort_values("date_str")
        if start_date:
            sub = sub[sub["date_str"] >= start_date]
        if end_date:
            sub = sub[sub["date_str"] <= end_date]

        points: list[AnomalySeriesPoint] = []
        for _, r in sub.iterrows():
            d_str = str(r["date_str"])
            rr = rollup_lookup.get(d_str)
            points.append(
                AnomalySeriesPoint(
                    date=d_str,
                    raw_value=clean_float(r.get("raw_observed_value"), 1),
                    source_observed=clean_bool(r.get("source_observed")),
                    trailing_28d_median=clean_float(r.get("trailing_28d_median"), 1),
                    severity_tier=str(r.get("severity_tier", "NOT_SCORABLE")),
                    combined_anomaly_score=clean_float(r.get("combined_anomaly_score"), 4),
                    rolling_mad_score=clean_float(r.get("rolling_mad_score"), 3),
                    weekday_mad_score=clean_float(r.get("weekday_mad_score"), 3),
                    cusum_score=clean_float(r.get("cusum_score"), 3),
                    two_window_score=clean_float(r.get("two_window_score"), 3),
                    iforest_percentile=clean_float(r.get("iforest_percentile"), 4),
                    iforest_binary_flag=clean_bool(r.get("iforest_binary_flag"))
                    if r.get("iforest_binary_flag") is not None and not pd.isna(r.get("iforest_binary_flag"))
                    else None,
                    corroborating_pillar_count=clean_int(r.get("corroborating_pillar_count")),
                    dominant_direction=str(r["dominant_direction"])
                    if not pd.isna(r.get("dominant_direction"))
                    else None,
                    primary_severity_reason=str(r["primary_severity_reason"])
                    if not pd.isna(r.get("primary_severity_reason"))
                    else None,
                    source_quality_note=str(r["source_quality_note"])
                    if not pd.isna(r.get("source_quality_note"))
                    else None,
                    high_or_critical_district_count=int(rr["high_or_critical_district_count"])
                    if rr is not None
                    else None,
                    scorable_district_count=int(rr["scorable_district_count"])
                    if rr is not None
                    else None,
                    multi_district_state_event=clean_bool(rr["multi_district_state_event"])
                    if rr is not None
                    else None,
                )
            )

        tier_counts = {
            t: sum(1 for p in points if p.severity_tier == t)
            for t in ("CRITICAL", "HIGH", "WATCH", "NORMAL", "NOT_SCORABLE")
        }
        return AnomalySeriesResponse(
            geography_level=geography_level,
            geography_id=geography_id,
            target_name=target_name,
            category=TARGET_TO_CATEGORY.get(target_name, target_name),
            series_mode="lazy_single_entity_frozen_scoring",
            series_note=(
                "Daily detector scores computed on demand for this single geography using frozen Phase 6.4 Isolation Forest models and locked Phase 6.5 calibration CDFs (zero refit or modification)."
            ),
            ground_truth_labels_available=False,
            interpretation_caveat=INTERPRETATION_CAVEAT,
            summary_stats={
                "total_days": len(points),
                "critical_days": tier_counts["CRITICAL"],
                "high_days": tier_counts["HIGH"],
                "watch_days": tier_counts["WATCH"],
                "normal_days": tier_counts["NORMAL"],
                "not_scorable_days": tier_counts["NOT_SCORABLE"],
            },
            points=points,
        )
