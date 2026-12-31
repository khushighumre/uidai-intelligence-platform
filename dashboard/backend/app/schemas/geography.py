"""Pydantic v2 response schemas for Phase 8.3 Geographic Intelligence endpoints."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .common import PaginationMeta


class MapBoundaryStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    geojson_available: bool
    leaflet_map_enabled: bool
    canonical_states_count: int
    canonical_districts_count: int
    provenance_note: str


class GeographySummaryResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    canonical_states: int
    canonical_districts: int
    tier1_forecast_districts: int
    excluded_districts: int
    date_start: str
    date_end: str
    total_operations: int
    total_bio: int
    total_demo: int
    total_enroll: int
    map_boundary_status: MapBoundaryStatus


class StateGeographyRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    state: str
    rank_total_operations: int
    total_canonical_districts: int
    observed_reporting_days: int
    total_operations: int
    total_bio: int
    total_demo: int
    total_enroll: int
    mean_daily_operations: float | None
    bio_share_pct: float
    demo_share_pct: float
    enroll_share_pct: float
    dec_bio_demo_high_crit_district_events: int
    dec_multi_district_state_events: int
    dec_state_iforest_flagged_days: int


class GeographyStatesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    date_filtered: bool
    date_start: str
    date_end: str
    pagination: PaginationMeta
    states: list[StateGeographyRow]


class DistrictGeographyRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    geography_id: str
    state: str
    district: str
    cohort_tier: str
    cohort_eligible: bool
    active_reporting_days: int
    reporting_coverage_pct: float
    total_operations: int
    total_bio: int | None
    total_demo: int | None
    total_enroll: int | None
    bio_share_pct: float | None
    demo_share_pct: float | None
    enroll_share_pct: float | None
    dec_high_crit_bio_demo_count: int
    low_volume_district: bool | None


class GeographyDistrictsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    date_filtered: bool
    date_start: str
    date_end: str
    pagination: PaginationMeta
    districts: list[DistrictGeographyRow]
