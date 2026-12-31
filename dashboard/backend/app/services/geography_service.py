"""Artifact-backed Geographic Intelligence service (Phase 8.3)."""

from __future__ import annotations

from datetime import date

import pandas as pd

from ..core.errors import DashboardApiError, ErrorCode
from ..schemas.geography import (
    DistrictGeographyRow,
    GeographyDistrictsResponse,
    GeographyStatesResponse,
    GeographySummaryResponse,
    MapBoundaryStatus,
    StateGeographyRow,
)
from .data_access import (
    BoundedLRUCache,
    ReadOnlyArtifactStore,
    clean_bool,
    clean_float,
    clean_int,
    paginate_items,
)


class GeographyService:
    """Serves canonical 36-state & 807-district operational and anomaly concentrations."""

    def __init__(self, store: ReadOnlyArtifactStore) -> None:
        self._store = store
        self._summary_cache: GeographySummaryResponse | None = None
        self._state_date_agg_cache = BoundedLRUCache(maxsize=16)
        self._district_date_agg_cache = BoundedLRUCache(maxsize=16)

    def get_summary(self) -> GeographySummaryResponse:
        if self._summary_cache is not None:
            return self._summary_cache
        state_df = self._store.read_csv("state_descriptive_statistics")
        elig_df = self._store.read_csv("forecast_eligibility_summary")
        dist_elig = elig_df[elig_df["geography_level"] == "district"]
        tier1 = int(dist_elig["cohort_eligible"].astype(bool).sum())
        total_dist = int(len(dist_elig))

        self._summary_cache = GeographySummaryResponse(
            canonical_states=int(len(state_df)),
            canonical_districts=total_dist,
            tier1_forecast_districts=tier1,
            excluded_districts=total_dist - tier1,
            date_start="2025-03-01",
            date_end="2025-12-31",
            total_operations=int(state_df["total_operations"].sum()),
            total_bio=int(state_df["total_bio"].sum()),
            total_demo=int(state_df["total_demo"].sum()),
            total_enroll=int(state_df["total_enroll"].sum()),
            map_boundary_status=MapBoundaryStatus(
                geojson_available=False,
                leaflet_map_enabled=False,
                canonical_states_count=int(len(state_df)),
                canonical_districts_count=total_dist,
                provenance_note=(
                    "No verified India boundary GeoJSON/TopoJSON exists inside the repository. "
                    "External 2011 Census open GeoJSON layers (35 states, ~640 districts) do not "
                    "align with post-2019 Ladakh, 2020 merged Dadra & Nagar Haveli and Daman & Diu, "
                    "or the 807 canonical project districts. Ranked comparative charts and tables are "
                    "displayed without fabricated coordinates."
                ),
            ),
        )
        return self._summary_cache

    def get_states(
        self,
        *,
        category: str = "all",
        start_date: date | None = None,
        end_date: date | None = None,
        sort_by: str = "total_operations",
        order: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> GeographyStatesResponse:
        if start_date and end_date and start_date > end_date:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message="'start_date' must be <= 'end_date'.",
            )

        state_df = self._store.read_csv("state_descriptive_statistics")
        geo_dec = self._store.read_csv("phase6_6_geographic_rollup")

        # Precompute December anomaly summaries per state
        dec_bd = geo_dec[geo_dec["target_name"].isin(["total_bio", "total_demo"])]
        dec_agg = (
            dec_bd.groupby("state", as_index=False)
            .agg(
                dec_hc_dist=("high_or_critical_district_count", "sum"),
                dec_md_events=("multi_district_state_event", lambda s: int(s.astype(bool).sum())),
                dec_if_days=("state_iforest_binary_flag", lambda s: int(s.astype(bool).sum())),
            )
            .set_index("state")
        )

        date_filtered = bool(start_date or end_date)
        eff_start = start_date.isoformat() if start_date else "2025-03-01"
        eff_end = end_date.isoformat() if end_date else "2025-12-31"

        daily_agg = None
        if date_filtered:
            agg_key = (eff_start, eff_end)
            daily_agg = self._state_date_agg_cache.get(agg_key)
            if daily_agg is None:
                filters = []
                if start_date:
                    filters.append(("date", ">=", pd.Timestamp(start_date)))
                if end_date:
                    filters.append(("date", "<=", pd.Timestamp(end_date)))
                sd = self._store.read_parquet_projected(
                    "state_daily_features",
                    columns=["date", "state", "total_bio", "total_demo", "total_enroll", "total_operations"],
                    filters=filters,
                )
                daily_agg = (
                    sd.groupby("state", as_index=False)
                    .agg(
                        days=("date", "nunique"),
                        bio=("total_bio", "sum"),
                        demo=("total_demo", "sum"),
                        enroll=("total_enroll", "sum"),
                        ops=("total_operations", "sum"),
                    )
                    .set_index("state")
                )
                self._state_date_agg_cache.set(agg_key, daily_agg)

        rows: list[StateGeographyRow] = []
        for _, r in state_df.iterrows():
            st = str(r["state"])
            if daily_agg is not None:
                if st in daily_agg.index:
                    dr = daily_agg.loc[st]
                    days = int(dr["days"])
                    bio = int(dr["bio"])
                    demo = int(dr["demo"])
                    enroll = int(dr["enroll"])
                    ops = int(dr["ops"])
                else:
                    days = bio = demo = enroll = ops = 0
                mean_daily = round(ops / days, 2) if days > 0 else None
                denom = max(ops, 1)
                bio_pct = round(100.0 * bio / denom, 2) if ops > 0 else 0.0
                demo_pct = round(100.0 * demo / denom, 2) if ops > 0 else 0.0
                enroll_pct = round(100.0 * enroll / denom, 2) if ops > 0 else 0.0
            else:
                days = int(r["observed_reporting_days"])
                ops = int(r["total_operations"])
                bio = int(r["total_bio"])
                demo = int(r["total_demo"])
                enroll = int(r["total_enroll"])
                mean_daily = clean_float(r["mean_daily_operations"], 2)
                bio_pct = round(float(r["bio_share_pct"]), 2)
                demo_pct = round(float(r["demo_share_pct"]), 2)
                enroll_pct = round(float(r["enroll_share_pct"]), 2)

            anom_r = dec_agg.loc[st] if st in dec_agg.index else None
            rows.append(
                StateGeographyRow(
                    state=st,
                    rank_total_operations=int(r["rank_total_operations"]),
                    total_canonical_districts=int(r["total_canonical_districts"]),
                    observed_reporting_days=days,
                    total_operations=ops,
                    total_bio=bio,
                    total_demo=demo,
                    total_enroll=enroll,
                    mean_daily_operations=mean_daily,
                    bio_share_pct=bio_pct,
                    demo_share_pct=demo_pct,
                    enroll_share_pct=enroll_pct,
                    dec_bio_demo_high_crit_district_events=int(anom_r["dec_hc_dist"]) if anom_r is not None else 0,
                    dec_multi_district_state_events=int(anom_r["dec_md_events"]) if anom_r is not None else 0,
                    dec_state_iforest_flagged_days=int(anom_r["dec_if_days"]) // 2 if anom_r is not None else 0,
                )
            )

        sort_key_map = {
            "total_operations": lambda x: (
                x.total_bio if category == "biometric" else x.total_demo if category == "demographic" else x.total_enroll if category == "enrolment" else x.total_operations
            ),
            "total_bio": lambda x: x.total_bio,
            "total_demo": lambda x: x.total_demo,
            "total_enroll": lambda x: x.total_enroll,
            "reporting_days": lambda x: x.observed_reporting_days,
            "anomaly_events": lambda x: x.dec_bio_demo_high_crit_district_events,
            "state": lambda x: x.state,
        }
        key_fn = sort_key_map.get(sort_by, sort_key_map["total_operations"])
        rows.sort(key=key_fn, reverse=(order == "desc"))

        paged, pagination = paginate_items(rows, limit=limit, offset=offset)
        return GeographyStatesResponse(
            date_filtered=date_filtered,
            date_start=eff_start,
            date_end=eff_end,
            pagination=pagination,
            states=paged,
        )

    def get_districts(
        self,
        *,
        state: str | None = None,
        cohort_tier: str | None = None,
        category: str = "all",
        search: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        sort_by: str = "total_operations",
        order: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> GeographyDistrictsResponse:
        if start_date and end_date and start_date > end_date:
            raise DashboardApiError(
                status_code=422,
                code=ErrorCode.VALIDATION_ERROR,
                message="'start_date' must be <= 'end_date'.",
            )

        dist_df = self._store.read_csv("district_descriptive_statistics")
        elig_df = self._store.read_csv("forecast_eligibility_summary")
        elig_dist = elig_df[elig_df["geography_level"] == "district"].set_index("geography_id")
        anom_dist = self._store.read_csv("phase6_6_district_geographic_rollup")
        anom_bd = anom_dist[anom_dist["target_name"].isin(["total_bio", "total_demo"])]
        anom_agg = (
            anom_bd.groupby("geography_id", as_index=False)
            .agg(
                hc=("high_or_critical_count", "sum"),
                low_vol=("low_volume_district", lambda s: bool(s.astype(bool).any())),
            )
            .set_index("geography_id")
        )

        if state:
            dist_df = dist_df[dist_df["state"] == state]
        if search:
            q = search.strip().lower()
            dist_df = dist_df[
                dist_df["district"].astype(str).str.lower().str.contains(q, regex=False)
                | dist_df["state"].astype(str).str.lower().str.contains(q, regex=False)
            ]

        date_filtered = bool(start_date or end_date)
        eff_start = start_date.isoformat() if start_date else "2025-03-01"
        eff_end = end_date.isoformat() if end_date else "2025-12-31"

        daily_agg = None
        if date_filtered:
            agg_key = (state or "", eff_start, eff_end)
            daily_agg = self._district_date_agg_cache.get(agg_key)
            if daily_agg is None:
                filters = []
                if state:
                    filters.append(("state", "=", state))
                if start_date:
                    filters.append(("date", ">=", pd.Timestamp(start_date)))
                if end_date:
                    filters.append(("date", "<=", pd.Timestamp(end_date)))
                dd = self._store.read_parquet_projected(
                    "district_daily_features",
                    columns=["date", "state", "district", "total_bio", "total_demo", "total_enroll", "total_operations"],
                    filters=filters,
                )
                if not dd.empty:
                    daily_agg = (
                        dd.groupby(["state", "district"], as_index=False)
                        .agg(
                            days=("date", "nunique"),
                            bio=("total_bio", "sum"),
                            demo=("total_demo", "sum"),
                            enroll=("total_enroll", "sum"),
                            ops=("total_operations", "sum"),
                        )
                        .set_index(["state", "district"])
                    )
                    self._district_date_agg_cache.set(agg_key, daily_agg)

        rows: list[DistrictGeographyRow] = []
        for _, r in dist_df.iterrows():
            st = str(r["state"])
            dt = str(r["district"])
            gid = f"{st} | {dt}"
            el = elig_dist.loc[gid] if gid in elig_dist.index else None
            c_tier = str(el["cohort_tier"]) if el is not None else "unknown"
            c_elig = clean_bool(el["cohort_eligible"]) if el is not None else False
            if cohort_tier and c_tier != cohort_tier:
                continue

            if daily_agg is not None:
                if (st, dt) in daily_agg.index:
                    dr = daily_agg.loc[(st, dt)]
                    days = int(dr["days"])
                    bio = int(dr["bio"])
                    demo = int(dr["demo"])
                    enroll = int(dr["enroll"])
                    ops = int(dr["ops"])
                else:
                    days = bio = demo = enroll = ops = 0
                cov_pct = round(float(r["reporting_coverage_pct"]), 2)
                denom = max(ops, 1)
                bio_pct = round(100.0 * bio / denom, 2) if ops > 0 else 0.0
                demo_pct = round(100.0 * demo / denom, 2) if ops > 0 else 0.0
                enroll_pct = round(100.0 * enroll / denom, 2) if ops > 0 else 0.0
            else:
                days = int(r["active_reporting_days"])
                cov_pct = round(float(r["reporting_coverage_pct"]), 2)
                ops = clean_int(r["total_operations_sum"]) or 0
                bio = clean_int(r["total_bio_sum"])
                demo = clean_int(r["total_demo_sum"])
                enroll = clean_int(r["total_enroll_sum"])
                bio_pct = clean_float(r["bio_share_pct"], 2)
                demo_pct = clean_float(r["demo_share_pct"], 2)
                enroll_pct = clean_float(r["enroll_share_pct"], 2)

            ar = anom_agg.loc[gid] if gid in anom_agg.index else None
            rows.append(
                DistrictGeographyRow(
                    geography_id=gid,
                    state=st,
                    district=dt,
                    cohort_tier=c_tier,
                    cohort_eligible=c_elig,
                    active_reporting_days=days,
                    reporting_coverage_pct=cov_pct,
                    total_operations=ops,
                    total_bio=bio,
                    total_demo=demo,
                    total_enroll=enroll,
                    bio_share_pct=bio_pct,
                    demo_share_pct=demo_pct,
                    enroll_share_pct=enroll_pct,
                    dec_high_crit_bio_demo_count=int(ar["hc"]) if ar is not None else 0,
                    low_volume_district=bool(ar["low_vol"]) if ar is not None else None,
                )
            )

        sort_key_map = {
            "total_operations": lambda x: (
                (x.total_bio if x.total_bio is not None else -1)
                if category == "biometric"
                else (x.total_demo if x.total_demo is not None else -1)
                if category == "demographic"
                else (x.total_enroll if x.total_enroll is not None else -1)
                if category == "enrolment"
                else x.total_operations
            ),
            "total_bio": lambda x: x.total_bio if x.total_bio is not None else -1,
            "total_demo": lambda x: x.total_demo if x.total_demo is not None else -1,
            "total_enroll": lambda x: x.total_enroll if x.total_enroll is not None else -1,
            "reporting_coverage_pct": lambda x: x.reporting_coverage_pct,
            "anomaly_events": lambda x: x.dec_high_crit_bio_demo_count,
            "district": lambda x: x.geography_id,
        }
        key_fn = sort_key_map.get(sort_by, sort_key_map["total_operations"])
        rows.sort(key=key_fn, reverse=(order == "desc"))

        paged, pagination = paginate_items(rows, limit=limit, offset=offset)
        return GeographyDistrictsResponse(
            date_filtered=date_filtered,
            date_start=eff_start,
            date_end=eff_end,
            pagination=pagination,
            districts=paged,
        )
