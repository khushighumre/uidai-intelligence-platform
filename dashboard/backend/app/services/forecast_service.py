"""Artifact-backed Forecasting service (Phase 8.3)."""

from __future__ import annotations

import pandas as pd

from ..core.errors import DashboardApiError, ErrorCode
from ..schemas.forecasting import (
    CandidateModelComparisonRow,
    ForecastComparisonResponse,
    ForecastComparisonRow,
    ForecastGeographyOption,
    ForecastMetadataResponse,
    ForecastMetricDefinition,
    ForecastRoutingRuleSummary,
    ForecastSeriesPoint,
    ForecastSeriesResponse,
    ForecastSplitPurgeItem,
    ForecastSummaryResponse,
    ForecastSummaryRow,
)
from .data_access import (
    BoundedLRUCache,
    ReadOnlyArtifactStore,
    clean_bool,
    clean_float,
    clean_int,
    paginate_items,
)

SUPPORTED_TARGETS = ("total_bio", "total_demo")
SUPPORTED_HORIZONS = (1, 7)
SUPPORTED_LEVELS = ("district", "state", "national")
SUPPORTED_SPLITS = ("heldout_december", "validation")

METRIC_DEFINITIONS = [
    ForecastMetricDefinition(
        metric="WAPE (%)",
        definition="Weighted Absolute Percentage Error: 100 * sum(|y - y_hat|) / sum(|y|) over observed targets.",
    ),
    ForecastMetricDefinition(
        metric="MAE",
        definition="Mean Absolute Error across scored target dates in operational event counts.",
    ),
    ForecastMetricDefinition(
        metric="RMSE",
        definition="Root Mean Squared Error penalizing large single-day deviations.",
    ),
    ForecastMetricDefinition(
        metric="Mean Bias",
        definition="mean(y_hat - y); positive values indicate systematic over-prediction.",
    ),
    ForecastMetricDefinition(
        metric="WAPE Delta (pp)",
        definition="ml_wape - baseline_wape in percentage points (negative values indicate ML beat baseline).",
    ),
]


class ForecastService:
    """Serves verified Phase 5 forecasting outputs via selective PyArrow scans."""

    def __init__(self, store: ReadOnlyArtifactStore) -> None:
        self._store = store
        self._eligibility_map: dict[tuple[str, str], dict[str, object]] | None = None
        self._metadata_cache: ForecastMetadataResponse | None = None
        self._series_cache = BoundedLRUCache(maxsize=64)

    def _get_eligibility_map(self) -> dict[tuple[str, str], dict[str, object]]:
        if self._eligibility_map is not None:
            return self._eligibility_map
        df = self._store.read_csv("forecast_eligibility_summary")
        mapping: dict[tuple[str, str], dict[str, object]] = {}
        for _, r in df.iterrows():
            lvl = str(r["geography_level"])
            gid = str(r["geography_id"])
            mapping[(lvl, gid)] = {
                "cohort_eligible": clean_bool(r["cohort_eligible"]),
                "cohort_tier": str(r["cohort_tier"]),
                "sep_dec_union_days": int(r["sep_dec_union_days"]),
                "sep_dec_bio_days": int(r["sep_dec_bio_days"]),
                "sep_dec_demo_days": int(r["sep_dec_demo_days"]),
            }
        self._eligibility_map = mapping
        return mapping

    def _get_routing_map(self) -> dict[tuple[str, str, int], dict[str, str]]:
        df = self._store.read_csv("phase5_5_1_routing_matrix")
        out: dict[tuple[str, str, int], dict[str, str]] = {}
        for _, r in df.iterrows():
            key = (str(r["geography_level"]), str(r["target_name"]), int(r["forecast_horizon"]))
            out[key] = {
                "routing_status": str(r["routing_status"]),
                "active_routed_model": str(r["active_routed_model"]),
                "frozen_ml_config_id": str(r["frozen_ml_config_id"]),
                "frozen_baseline_winner": str(r["frozen_baseline_winner"]),
            }
        return out

    def get_metadata(self) -> ForecastMetadataResponse:
        if self._metadata_cache is not None:
            return self._metadata_cache
        elig_df = self._store.read_csv("forecast_eligibility_summary")
        routing_df = self._store.read_csv("phase5_5_1_routing_matrix")
        split_df = self._store.read_csv("forecast_split_summary")
        base_sel_df = self._store.read_csv("baseline_validation_selection")
        policy = self._store.read_yaml("phase5_5_decision_policy") or {}
        policy_meta = policy.get("metadata", {})

        states = sorted(
            elig_df[elig_df["geography_level"] == "state"]["geography_id"].astype(str).tolist()
        )
        geographies: list[ForecastGeographyOption] = []
        for _, r in elig_df.iterrows():
            lvl = str(r["geography_level"])
            gid = str(r["geography_id"])
            if lvl == "district" and " | " in gid:
                parent_state, dist_name = gid.split(" | ", 1)
            elif lvl == "state":
                parent_state, dist_name = gid, None
            else:
                parent_state, dist_name = "ALL_INDIA", None
            geographies.append(
                ForecastGeographyOption(
                    geography_level=lvl,
                    geography_id=gid,
                    parent_state=parent_state,
                    district_name=dist_name,
                    cohort_eligible=clean_bool(r["cohort_eligible"]),
                    cohort_tier=str(r["cohort_tier"]),
                    sep_dec_union_days=int(r["sep_dec_union_days"]),
                    sep_dec_bio_days=int(r["sep_dec_bio_days"]),
                    sep_dec_demo_days=int(r["sep_dec_demo_days"]),
                )
            )

        routing_matrix = [
            ForecastRoutingRuleSummary(
                combination_key=str(r["combination_key"]),
                geography_level=str(r["geography_level"]),
                target_name=str(r["target_name"]),
                forecast_horizon=int(r["forecast_horizon"]),
                frozen_ml_config_id=str(r["frozen_ml_config_id"]),
                frozen_ml_model_family=str(r["frozen_ml_model_family"]),
                frozen_ml_cutoff=str(r["frozen_ml_cutoff"]),
                frozen_baseline_winner=str(r["frozen_baseline_winner"]),
                routing_status=str(r["routing_status"]),
                active_routed_method=str(r["active_routed_method"]),
                active_routed_model=str(r["active_routed_model"]),
                evidence_strength=str(r["evidence_strength"]),
                key_limitations=str(r["key_limitations"]),
            )
            for _, r in routing_df.iterrows()
        ]

        split_items = [
            ForecastSplitPurgeItem(
                target_name=str(r["target_name"]),
                forecast_horizon=int(r["forecast_horizon"]),
                geography_level=str(r["geography_level"]),
                origin_split=str(r["origin_split"]),
                total_rows=int(r["total_rows"]),
                eligible_origin_rows=int(r["eligible_origin_rows"]),
                purged_validation_dec_overlap_rows=int(r["purged_validation_dec_overlap_rows"]),
                scorable_observed_targets=int(r["scorable_observed_targets"]),
                min_origin_date=None if pd.isna(r["min_origin_date"]) else str(r["min_origin_date"]),
                max_origin_date=None if pd.isna(r["max_origin_date"]) else str(r["max_origin_date"]),
                min_target_date=None if pd.isna(r["min_target_date"]) else str(r["min_target_date"]),
                max_target_date=None if pd.isna(r["max_target_date"]) else str(r["max_target_date"]),
            )
            for _, r in split_df.iterrows()
        ]

        test_metrics_df = self._store.read_csv("baseline_test_metrics")
        baselines = sorted(test_metrics_df["baseline_name"].astype(str).unique().tolist())

        self._metadata_cache = ForecastMetadataResponse(
            targets=list(SUPPORTED_TARGETS),
            horizons=list(SUPPORTED_HORIZONS),
            geography_levels=list(SUPPORTED_LEVELS),
            splits=list(SUPPORTED_SPLITS),
            baseline_models=baselines if baselines else sorted(base_sel_df["selected_baseline"].astype(str).unique().tolist()),
            states=states,
            geographies=geographies,
            routing_matrix=routing_matrix,
            split_purge_summary=split_items,
            decision_policy_status=str(policy_meta.get("status", "proposed_design_only")),
            production_active=bool(policy_meta.get("is_production_active", False)),
            uncertainty_status="UNAVAILABLE_NOT_CALIBRATED",
            important_limitations=[
                "Validation (Nov 10-29; h=7 purged after Nov 23) and held-out December 2025 results are shown separately; no future forecasts beyond December 2025 are generated.",
                "Frozen ML models outperformed frozen baselines in 4/8 matched December scopes and trailed adaptive baselines in 4/8 scopes.",
                "All 8 frozen ML combinations exhibited positive December prediction bias (+7.69 to +1,139.71).",
                "National grain runs baseline-only (standalone national ML disallowed due to small sample size).",
                "Prediction intervals remain null (UNAVAILABLE_NOT_CALIBRATED).",
            ],
        )
        return self._metadata_cache

    def get_summary(
        self,
        *,
        split: str = "heldout_december",
        target_name: str | None = None,
        forecast_horizon: int | None = None,
        geography_level: str | None = None,
    ) -> ForecastSummaryResponse:
        if split not in SUPPORTED_SPLITS:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported split '{split}'. Expected one of {SUPPORTED_SPLITS}.",
            )
        if forecast_horizon is not None and forecast_horizon not in SUPPORTED_HORIZONS:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported forecast_horizon '{forecast_horizon}'. Expected one of {SUPPORTED_HORIZONS}.",
            )
        routing_map = self._get_routing_map()
        rows: list[ForecastSummaryRow] = []

        if split == "heldout_december":
            comp_df = self._store.read_csv("phase5_ml_vs_baseline_comparison")
            base_test = self._store.read_csv("baseline_test_metrics")
            base_map = {
                (
                    str(r["geography_level"]),
                    str(r["target_name"]),
                    int(r["forecast_horizon"]),
                    str(r["baseline_name"]),
                ): r
                for _, r in base_test.iterrows()
            }
            for _, r in comp_df.iterrows():
                g = str(r["geography_level"])
                t = str(r["target_name"])
                h = int(r["forecast_horizon"])
                bname = str(r["baseline_name"])
                brow = base_map.get((g, t, h, bname))
                route = routing_map.get((g, t, h), {}).get("routing_status")
                rows.append(
                    ForecastSummaryRow(
                        combination_key=str(r["combination_key"]),
                        split="heldout_december",
                        geography_level=g,
                        target_name=t,
                        forecast_horizon=h,
                        ml_config_id=str(r["ml_config_id"]),
                        ml_model_family=str(r["ml_model_family"]),
                        loaded_cutoff=str(r["loaded_cutoff"]),
                        baseline_name=bname,
                        scored_rows=int(r["scored_rows"]),
                        prediction_coverage_pct=round(float(r["prediction_coverage_pct"]), 2),
                        ml_wape=clean_float(r["ml_test_wape"], 2),
                        baseline_wape=round(float(r["baseline_test_wape"]), 2),
                        wape_delta_pp=clean_float(r["wape_delta_pp"], 2),
                        ml_mae=clean_float(r["ml_test_mae"], 2),
                        baseline_mae=round(float(r["baseline_test_mae"]), 2),
                        ml_rmse=clean_float(r["ml_test_rmse"], 2),
                        baseline_rmse=round(float(r["baseline_test_rmse"]), 2),
                        ml_bias=clean_float(r["ml_test_bias"], 2),
                        baseline_bias=clean_float(brow["mean_bias"], 2) if brow is not None else None,
                        ml_beats_baseline=bool(r["ml_beats_baseline_on_test_wape"]),
                        active_policy_route=route,
                    )
                )
        else:
            b2_df = self._store.read_csv("phase5_4_2_batch2_model_comparison")
            sel_b2 = b2_df[b2_df["is_selected_ml_model"].astype(bool)]
            base_val = self._store.read_csv("baseline_validation_metrics")
            base_map = {
                (
                    str(r["geography_level"]),
                    str(r["target_name"]),
                    int(r["forecast_horizon"]),
                    str(r["baseline_name"]),
                ): r
                for _, r in base_val.iterrows()
            }
            for _, r in sel_b2.iterrows():
                g = str(r["geography_level"])
                t = str(r["target_name"])
                h = int(r["forecast_horizon"])
                bname = str(r["baseline_selected_model"])
                brow = base_map.get((g, t, h, bname))
                route = routing_map.get((g, t, h), {}).get("routing_status")
                rows.append(
                    ForecastSummaryRow(
                        combination_key=f"{t}__h{h}__{g}",
                        split="validation",
                        geography_level=g,
                        target_name=t,
                        forecast_horizon=h,
                        ml_config_id=str(r["config_id"]),
                        ml_model_family=str(r["model_family"]),
                        loaded_cutoff="2025-11-23" if h == 1 else "2025-11-16",
                        baseline_name=bname,
                        scored_rows=int(r["val_rows"]),
                        prediction_coverage_pct=round(float(r["prediction_coverage_pct"]), 2),
                        ml_wape=clean_float(r["ml_val_wape"], 2),
                        baseline_wape=round(float(r["baseline_val_wape"]), 2),
                        wape_delta_pp=clean_float(r["ml_vs_baseline_wape_delta_pp"], 2),
                        ml_mae=clean_float(r["ml_val_mae"], 2),
                        baseline_mae=round(float(r["baseline_val_mae"]), 2),
                        ml_rmse=clean_float(r["ml_val_rmse"], 2),
                        baseline_rmse=clean_float(brow["micro_rmse"], 2) if brow is not None else round(float(r["ml_val_rmse"]), 2),
                        ml_bias=clean_float(r["ml_val_bias"], 2),
                        baseline_bias=clean_float(brow["mean_bias"], 2) if brow is not None else None,
                        ml_beats_baseline=bool(r["beats_baseline_on_val_wape"]),
                        active_policy_route=route,
                    )
                )

        # National baseline-only reference rows
        nat_rows: list[ForecastSummaryRow] = []
        base_sel = self._store.read_csv("baseline_validation_selection")
        nat_sel = base_sel[base_sel["geography_level"] == "national"]
        selected_nat = {
            (str(r["target_name"]), int(r["forecast_horizon"])): str(r["selected_baseline"])
            for _, r in nat_sel.iterrows()
        }
        nat_metrics_df = self._store.read_csv(
            "baseline_test_metrics" if split == "heldout_december" else "baseline_validation_metrics"
        )
        nat_subset = nat_metrics_df[nat_metrics_df["geography_level"] == "national"]
        for (t, h), bname in sorted(selected_nat.items()):
            hit = nat_subset[
                (nat_subset["target_name"] == t)
                & (nat_subset["forecast_horizon"] == h)
                & (nat_subset["baseline_name"] == bname)
            ]
            if hit.empty:
                continue
            nr = hit.iloc[0]
            nat_rows.append(
                ForecastSummaryRow(
                    combination_key=f"{t}__h{h}__national",
                    split=split,
                    geography_level="national",
                    target_name=t,
                    forecast_horizon=h,
                    ml_config_id=None,
                    ml_model_family=None,
                    loaded_cutoff=None,
                    baseline_name=bname,
                    scored_rows=int(nr["scored_rows"]),
                    prediction_coverage_pct=round(float(nr["prediction_coverage_pct"]), 2),
                    ml_wape=None,
                    baseline_wape=round(float(nr["micro_wape"]), 2),
                    wape_delta_pp=None,
                    ml_mae=None,
                    baseline_mae=round(float(nr["micro_mae"]), 2),
                    ml_rmse=None,
                    baseline_rmse=round(float(nr["micro_rmse"]), 2),
                    ml_bias=None,
                    baseline_bias=clean_float(nr["mean_bias"], 2),
                    ml_beats_baseline=None,
                    active_policy_route="BASELINE_ONLY",
                )
            )

        def _matches(item: ForecastSummaryRow) -> bool:
            if target_name and item.target_name != target_name:
                return False
            if forecast_horizon and item.forecast_horizon != forecast_horizon:
                return False
            if geography_level and item.geography_level != geography_level:
                return False
            return True

        filtered_rows = [r for r in rows if _matches(r)]
        filtered_nat = [r for r in nat_rows if _matches(r)]
        ml_wins = sum(1 for r in filtered_rows if r.ml_beats_baseline is True)

        return ForecastSummaryResponse(
            split=split,
            total_rows=len(filtered_rows),
            ml_wins_count=ml_wins,
            ml_comparisons_count=len(filtered_rows),
            production_active=self._store.settings.production_active,
            metric_definitions=METRIC_DEFINITIONS,
            rows=filtered_rows,
            national_baseline_rows=filtered_nat,
        )

    def get_series(
        self,
        *,
        geography_level: str,
        geography_id: str,
        target_name: str,
        forecast_horizon: int,
        split: str = "heldout_december",
    ) -> ForecastSeriesResponse:
        if geography_level not in SUPPORTED_LEVELS:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported geography_level '{geography_level}'.",
            )
        if target_name not in SUPPORTED_TARGETS:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported target_name '{target_name}'.",
            )
        if forecast_horizon not in SUPPORTED_HORIZONS:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported forecast_horizon '{forecast_horizon}'.",
            )
        if split not in SUPPORTED_SPLITS:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported split '{split}'.",
            )

        elig_map = self._get_eligibility_map()
        elig_info = elig_map.get((geography_level, geography_id))
        if elig_info is None:
            raise DashboardApiError(
                status_code=404,
                code=ErrorCode.RESOURCE_NOT_FOUND,
                message=f"Geography '{geography_id}' at level '{geography_level}' was not found.",
            )
        if not bool(elig_info["cohort_eligible"]):
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=(
                    f"Geography '{geography_id}' is excluded from Phase 5 forecasting "
                    f"(tier={elig_info['cohort_tier']})."
                ),
            )

        cache_key = (geography_level, geography_id, target_name, forecast_horizon, split)
        cached = self._series_cache.get(cache_key)
        if cached is not None:
            return cached

        cohort_tier = str(elig_info["cohort_tier"])
        routing_map = self._get_routing_map()

        if geography_level == "national":
            base_sel = self._store.read_csv("baseline_validation_selection")
            sel_row = base_sel[
                (base_sel["geography_level"] == "national")
                & (base_sel["target_name"] == target_name)
                & (base_sel["forecast_horizon"] == forecast_horizon)
            ]
            bname = str(sel_row.iloc[0]["selected_baseline"]) if not sel_row.empty else "expanding_mean"
            pq_id = (
                "baseline_test_predictions"
                if split == "heldout_december"
                else "baseline_validation_predictions"
            )
            df = self._store.read_parquet_projected(
                pq_id,
                columns=[
                    "forecast_origin_date",
                    "target_date",
                    "actual_value",
                    "predicted_value",
                    "target_observed",
                    "prediction_available",
                ],
                filters=[
                    ("geography_level", "=", geography_level),
                    ("geography_id", "=", geography_id),
                    ("target_name", "=", target_name),
                    ("forecast_horizon", "=", forecast_horizon),
                    ("baseline_name", "=", bname),
                ],
            )
            df = df.sort_values("target_date")
            points = [
                ForecastSeriesPoint(
                    forecast_origin_date=pd.Timestamp(r["forecast_origin_date"]).strftime("%Y-%m-%d"),
                    target_date=pd.Timestamp(r["target_date"]).strftime("%Y-%m-%d"),
                    actual_value=clean_float(r["actual_value"], 2),
                    ml_predicted=None,
                    baseline_predicted=clean_float(r["predicted_value"], 2)
                    if clean_bool(r["prediction_available"])
                    else None,
                    ml_abs_error=None,
                    baseline_abs_error=(
                        clean_float(abs(float(r["actual_value"]) - float(r["predicted_value"])), 2)
                        if clean_bool(r["target_observed"])
                        and clean_bool(r["prediction_available"])
                        and clean_float(r["actual_value"]) is not None
                        and clean_float(r["predicted_value"]) is not None
                        else None
                    ),
                    ml_config_id=None,
                    baseline_name=bname,
                    target_observed=clean_bool(r["target_observed"]),
                    loaded_cutoff=None,
                )
                for _, r in df.iterrows()
            ]
            obs_pts = [p for p in points if p.actual_value is not None and p.baseline_predicted is not None]
            base_mae = (
                round(sum(abs(p.actual_value - p.baseline_predicted) for p in obs_pts) / len(obs_pts), 2)
                if obs_pts
                else None
            )
            base_wape = (
                round(
                    100.0
                    * sum(abs(p.actual_value - p.baseline_predicted) for p in obs_pts)
                    / max(sum(abs(p.actual_value) for p in obs_pts), 1e-9),
                    2,
                )
                if obs_pts and sum(abs(p.actual_value) for p in obs_pts) > 0
                else None
            )
            return ForecastSeriesResponse(
                geography_level=geography_level,
                geography_id=geography_id,
                cohort_tier=cohort_tier,
                target_name=target_name,
                forecast_horizon=forecast_horizon,
                split=split,
                active_policy_route="BASELINE_ONLY",
                ml_config_id=None,
                baseline_name=bname,
                uncertainty_status="UNAVAILABLE_NOT_CALIBRATED",
                production_active=self._store.settings.production_active,
                ml_available_for_scope=False,
                note="National geography is baseline-only in Phase 5; no standalone ML model is trained.",
                summary_metrics={
                    "scored_points": len(obs_pts),
                    "baseline_mae": base_mae,
                    "baseline_wape_pct": base_wape,
                },
                points=points,
            )

        # District or State scope
        route_info = routing_map.get((geography_level, target_name, forecast_horizon), {})
        active_route = route_info.get("routing_status", "ML_CANDIDATE")
        ml_config_id = route_info.get("frozen_ml_config_id")
        bname = route_info.get("frozen_baseline_winner")

        if split == "heldout_december":
            df = self._store.read_parquet_projected(
                "ml_heldout_december_predictions",
                columns=[
                    "forecast_origin_date",
                    "target_date",
                    "actual_value",
                    "ml_predicted",
                    "baseline_predicted",
                    "target_observed",
                    "ml_config_id",
                    "baseline_name",
                    "loaded_cutoff",
                ],
                filters=[
                    ("geography_level", "=", geography_level),
                    ("geography_id", "=", geography_id),
                    ("target_name", "=", target_name),
                    ("forecast_horizon", "=", forecast_horizon),
                ],
            ).sort_values("target_date")

            points = []
            for _, r in df.iterrows():
                actual = clean_float(r["actual_value"], 2)
                ml_p = clean_float(r["ml_predicted"], 2)
                b_p = clean_float(r["baseline_predicted"], 2)
                obs = clean_bool(r["target_observed"])
                points.append(
                    ForecastSeriesPoint(
                        forecast_origin_date=pd.Timestamp(r["forecast_origin_date"]).strftime("%Y-%m-%d"),
                        target_date=pd.Timestamp(r["target_date"]).strftime("%Y-%m-%d"),
                        actual_value=actual,
                        ml_predicted=ml_p,
                        baseline_predicted=b_p,
                        ml_abs_error=round(abs(actual - ml_p), 2)
                        if (obs and actual is not None and ml_p is not None)
                        else None,
                        baseline_abs_error=round(abs(actual - b_p), 2)
                        if (obs and actual is not None and b_p is not None)
                        else None,
                        ml_config_id=str(r["ml_config_id"]),
                        baseline_name=str(r["baseline_name"]),
                        target_observed=obs,
                        loaded_cutoff=str(r["loaded_cutoff"]),
                    )
                )
        else:
            val_cutoff = "2025-11-23" if forecast_horizon == 1 else "2025-11-16"
            ml_df = self._store.read_parquet_projected(
                "ml_validation_predictions",
                columns=[
                    "forecast_origin_date",
                    "target_date",
                    "actual_value",
                    "predicted_value",
                    "target_observed",
                    "validation_cutoff",
                    "effective_split",
                ],
                filters=[
                    ("geography_level", "=", geography_level),
                    ("geography_id", "=", geography_id),
                    ("target_name", "=", target_name),
                    ("forecast_horizon", "=", forecast_horizon),
                    ("config_id", "=", ml_config_id),
                ],
            )
            ml_df = ml_df[ml_df["effective_split"] == "validation"]
            # Deduplicate across rolling validation cutoffs cleanly by taking the matched cutoff
            if not ml_df.empty:
                ml_df = ml_df.sort_values(["target_date", "validation_cutoff"]).drop_duplicates(
                    subset=["forecast_origin_date", "target_date"], keep="last"
                )
            base_df = self._store.read_parquet_projected(
                "baseline_validation_predictions",
                columns=[
                    "forecast_origin_date",
                    "target_date",
                    "predicted_value",
                    "prediction_available",
                ],
                filters=[
                    ("geography_level", "=", geography_level),
                    ("geography_id", "=", geography_id),
                    ("target_name", "=", target_name),
                    ("forecast_horizon", "=", forecast_horizon),
                    ("baseline_name", "=", bname),
                ],
            )
            merged = ml_df.merge(
                base_df,
                on=["forecast_origin_date", "target_date"],
                how="left",
                suffixes=("_ml", "_base"),
            ).sort_values("target_date")
            points = []
            for _, r in merged.iterrows():
                actual = clean_float(r["actual_value"], 2)
                ml_p = clean_float(r["predicted_value_ml"], 2)
                b_p = (
                    clean_float(r["predicted_value_base"], 2)
                    if clean_bool(r["prediction_available"])
                    else None
                )
                obs = clean_bool(r["target_observed"])
                points.append(
                    ForecastSeriesPoint(
                        forecast_origin_date=pd.Timestamp(r["forecast_origin_date"]).strftime("%Y-%m-%d"),
                        target_date=pd.Timestamp(r["target_date"]).strftime("%Y-%m-%d"),
                        actual_value=actual,
                        ml_predicted=ml_p,
                        baseline_predicted=b_p,
                        ml_abs_error=round(abs(actual - ml_p), 2)
                        if (obs and actual is not None and ml_p is not None)
                        else None,
                        baseline_abs_error=round(abs(actual - b_p), 2)
                        if (obs and actual is not None and b_p is not None)
                        else None,
                        ml_config_id=ml_config_id,
                        baseline_name=bname,
                        target_observed=obs,
                        loaded_cutoff=str(r.get("validation_cutoff", val_cutoff)),
                    )
                )

        scored = [p for p in points if p.target_observed and p.actual_value is not None and p.ml_predicted is not None]
        sum_actual = sum(abs(p.actual_value or 0.0) for p in scored)
        ml_mae = round(sum(p.ml_abs_error or 0.0 for p in scored) / len(scored), 2) if scored else None
        ml_wape = round(100.0 * sum(p.ml_abs_error or 0.0 for p in scored) / sum_actual, 2) if (scored and sum_actual > 0) else None
        scored_b = [p for p in scored if p.baseline_abs_error is not None]
        base_mae = round(sum(p.baseline_abs_error or 0.0 for p in scored_b) / len(scored_b), 2) if scored_b else None
        sum_actual_b = sum(abs(p.actual_value or 0.0) for p in scored_b)
        base_wape = round(100.0 * sum(p.baseline_abs_error or 0.0 for p in scored_b) / sum_actual_b, 2) if (scored_b and sum_actual_b > 0) else None

        res = ForecastSeriesResponse(
            geography_level=geography_level,
            geography_id=geography_id,
            cohort_tier=cohort_tier,
            target_name=target_name,
            forecast_horizon=forecast_horizon,
            split=split,
            active_policy_route=active_route,
            ml_config_id=ml_config_id,
            baseline_name=bname,
            uncertainty_status="UNAVAILABLE_NOT_CALIBRATED",
            production_active=self._store.settings.production_active,
            ml_available_for_scope=True,
            note=(
                "Held-out December 2025 out-of-sample evaluation (frozen pre-Dec checkpoints)."
                if split == "heldout_december"
                else "Pre-December validation window (Nov 10-29; h=7 origins after Nov 23 purged)."
            ),
            summary_metrics={
                "scored_points": len(scored),
                "ml_mae": ml_mae,
                "ml_wape_pct": ml_wape,
                "baseline_mae": base_mae,
                "baseline_wape_pct": base_wape,
            },
            points=points,
        )
        self._series_cache.set(cache_key, res)
        return res

    def get_comparison(
        self,
        *,
        geography_level: str | None = None,
        target_name: str | None = None,
        forecast_horizon: int | None = None,
        parent_state: str | None = None,
        search: str | None = None,
        sort_by: str = "error_volume_rank",
        order: str = "asc",
        limit: int = 50,
        offset: int = 0,
    ) -> ForecastComparisonResponse:
        if forecast_horizon is not None and forecast_horizon not in SUPPORTED_HORIZONS:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message=f"Unsupported forecast_horizon '{forecast_horizon}'. Expected one of {SUPPORTED_HORIZONS}.",
            )
        geo_df = self._store.read_csv("phase5_4_2_batch3_geography_error_analysis")
        b2_df = self._store.read_csv("phase5_4_2_batch2_model_comparison")

        if geography_level:
            geo_df = geo_df[geo_df["geography_level"] == geography_level]
        if target_name:
            geo_df = geo_df[geo_df["target_name"] == target_name]
        if forecast_horizon:
            geo_df = geo_df[geo_df["forecast_horizon"] == forecast_horizon]
        if parent_state:
            geo_df = geo_df[geo_df["parent_state"] == parent_state]
        if search:
            q = search.strip().lower()
            geo_df = geo_df[geo_df["geography_id"].astype(str).str.lower().str.contains(q, regex=False)]

        valid_sort = {
            "error_volume_rank": "error_volume_rank",
            "ml_wape": "ml_wape",
            "ml_mae": "ml_mae",
            "actual_sum": "actual_sum",
            "wape_delta_pp": "ml_vs_baseline_wape_delta_pp",
        }
        sort_col = valid_sort.get(sort_by, "error_volume_rank")
        geo_df = geo_df.sort_values(sort_col, ascending=(order == "asc"), na_position="last")

        all_geo_rows = [
            ForecastComparisonRow(
                geography_level=str(r["geography_level"]),
                target_name=str(r["target_name"]),
                forecast_horizon=int(r["forecast_horizon"]),
                geography_id=str(r["geography_id"]),
                parent_state=str(r["parent_state"]),
                error_volume_rank=int(r["error_volume_rank"]),
                scored_rows=int(r["scored_rows"]),
                actual_sum=round(float(r["actual_sum"]), 2),
                ml_mae=round(float(r["ml_mae"]), 2),
                ml_wape=clean_float(r["ml_wape"], 2),
                ml_bias=round(float(r["ml_bias"]), 2),
                baseline_mae=round(float(r["baseline_mae"]), 2),
                baseline_wape=clean_float(r["baseline_wape"], 2),
                wape_delta_pp=clean_float(r["ml_vs_baseline_wape_delta_pp"], 2),
                share_of_combo_actual_pct=round(float(r["share_of_combo_actual_pct"]), 3),
                low_volume_warning=(float(r["actual_sum"]) / max(int(r["scored_rows"]), 1)) < 100.0,
            )
            for _, r in geo_df.iterrows()
        ]
        paged_geo, pagination = paginate_items(all_geo_rows, limit=limit, offset=offset)

        cand_df = b2_df.copy()
        if geography_level and geography_level != "national":
            cand_df = cand_df[cand_df["geography_level"] == geography_level]
        if target_name:
            cand_df = cand_df[cand_df["target_name"] == target_name]
        if forecast_horizon:
            cand_df = cand_df[cand_df["forecast_horizon"] == forecast_horizon]
        cand_df = cand_df.sort_values(["target_name", "forecast_horizon", "geography_level", "ml_rank_in_combo"])

        candidates = [
            CandidateModelComparisonRow(
                target_name=str(r["target_name"]),
                forecast_horizon=int(r["forecast_horizon"]),
                geography_level=str(r["geography_level"]),
                ml_rank_in_combo=int(r["ml_rank_in_combo"]),
                is_selected_ml_model=clean_bool(r["is_selected_ml_model"]),
                config_id=str(r["config_id"]),
                model_family=str(r["model_family"]),
                val_rows=int(r["val_rows"]),
                ml_val_wape=clean_float(r["ml_val_wape"], 2),
                baseline_selected_model=str(r["baseline_selected_model"]),
                baseline_val_wape=clean_float(r["baseline_val_wape"], 2),
                ml_vs_baseline_wape_delta_pp=clean_float(r["ml_vs_baseline_wape_delta_pp"], 2),
                beats_baseline_on_val_wape=clean_bool(r["beats_baseline_on_val_wape"]),
            )
            for _, r in cand_df.iterrows()
        ]

        return ForecastComparisonResponse(
            pagination=pagination,
            geography_rows=paged_geo,
            candidate_models=candidates,
        )
