import React, { useEffect, useState } from "react";
import { Map, MapPin, Search, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/ui/KpiCard";
import { EmptyState, ErrorState, LoadingSkeleton } from "../components/ui/StateFeedback";
import { useTheme } from "../context/ThemeContext";
import {
  DashboardApiClientError,
  fetchGeographyDistricts,
  fetchGeographyStates,
  fetchGeographySummary,
} from "../services/apiClient";
import type {
  GeographyDistrictsResponse,
  GeographyStatesResponse,
  GeographySummaryResponse,
} from "../types/api";
import { formatCompact, formatInteger } from "../utils/formatters";

export const GeographyPage: React.FC = () => {
  const { chartPalette } = useTheme();

  const [summary, setSummary] = useState<GeographySummaryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [category, setCategory] = useState<"all" | "biometric" | "demographic" | "enrolment">("all");
  const [dateWindow, setDateWindow] = useState<"all" | "dense" | "december">("all");
  const [selectedState, setSelectedState] = useState<string>("");
  const [cohortTier, setCohortTier] = useState<string>("");
  const [search, setSearch] = useState<string>("");
  const [districtOffset, setDistrictOffset] = useState<number>(0);

  const [statesResp, setStatesResp] = useState<GeographyStatesResponse | null>(null);
  const [districtsResp, setDistrictsResp] = useState<GeographyDistrictsResponse | null>(null);

  const dateRange =
    dateWindow === "dense"
      ? { startDate: "2025-09-01", endDate: "2025-12-31" }
      : dateWindow === "december"
      ? { startDate: "2025-12-01", endDate: "2025-12-31" }
      : {};

  useEffect(() => {
    const controller = new AbortController();
    fetchGeographySummary(controller.signal)
      .then(setSummary)
      .catch((err) => {
        if ((err as Error)?.name !== "AbortError") {
          setError(err instanceof DashboardApiClientError ? err.message : "Failed to load geography summary.");
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    fetchGeographyStates(
      { category, ...dateRange, sortBy: "total_operations", order: "desc", limit: 36, offset: 0 },
      controller.signal
    )
      .then(setStatesResp)
      .catch(() => {});
    return () => controller.abort();
  }, [category, dateWindow]);

  useEffect(() => {
    const controller = new AbortController();
    fetchGeographyDistricts(
      {
        state: selectedState || undefined,
        cohortTier: cohortTier || undefined,
        category,
        search: search || undefined,
        ...dateRange,
        sortBy: "total_operations",
        order: "desc",
        limit: 20,
        offset: districtOffset,
      },
      controller.signal
    )
      .then(setDistrictsResp)
      .catch(() => {});
    return () => controller.abort();
  }, [selectedState, cohortTier, category, search, dateWindow, districtOffset]);

  if (error) {
    return <ErrorState message={error} />;
  }
  if (!summary) {
    return <LoadingSkeleton />;
  }

  const topStates = (statesResp?.states ?? []).slice(0, 12);

  return (
    <div className="space-y-6">
      {/* A. KPI Overview + Map Boundary Provenance */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="Canonical States / UTs"
          value={formatInteger(summary.canonical_states)}
          subtitle="Unified post-2020 UT/State schema"
          icon={Map}
          tone="accent"
        />
        <KpiCard
          label="Canonical Districts"
          value={formatInteger(summary.canonical_districts)}
          subtitle={`${summary.tier1_forecast_districts} Tier-1 · ${summary.excluded_districts} sparse/excluded`}
          icon={MapPin}
          tone="accent"
        />
        <KpiCard
          label="Total Operational Events"
          value={formatCompact(summary.total_operations)}
          subtitle={`Bio ${formatCompact(summary.total_bio)} · Demo ${formatCompact(summary.total_demo)} · Enroll ${formatCompact(summary.total_enroll)}`}
          icon={Map}
          tone="success"
        />
        <KpiCard
          label="Polygon Boundary GeoJSON"
          value={summary.map_boundary_status.geojson_available ? "Loaded" : "Unavailable"}
          subtitle="Ranked tables active (no invented polygons)"
          icon={ShieldAlert}
          tone="warning"
        />
      </section>

      <div className="rounded-xl border border-status-warning/35 bg-amber-500/10 px-4 py-3 text-xs text-text-primary">
        <strong className="text-status-warning">Geographic Boundary Provenance Note: </strong>
        {summary.map_boundary_status.provenance_note}
      </div>

      {/* B. Filters */}
      <section className="rounded-xl border border-border-subtle bg-surface p-4 shadow-sm">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Activity Category</span>
            <select
              value={category}
              onChange={(e) => {
                setCategory(e.target.value as "all" | "biometric" | "demographic" | "enrolment");
                setDistrictOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="all">All Operations Combined</option>
              <option value="biometric">Biometric Updates</option>
              <option value="demographic">Demographic Updates</option>
              <option value="enrolment">New Enrolment</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Date Range</span>
            <select
              value={dateWindow}
              onChange={(e) => {
                setDateWindow(e.target.value as "all" | "dense" | "december");
                setDistrictOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="all">Full Study (Mar–Dec 2025)</option>
              <option value="dense">Dense Window (Sep–Dec 2025)</option>
              <option value="december">December 2025 Only</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">State Filter</span>
            <select
              value={selectedState}
              onChange={(e) => {
                setSelectedState(e.target.value);
                setDistrictOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="">All 36 States / UTs</option>
              {(statesResp?.states ?? [])
                .slice()
                .sort((a, b) => a.state.localeCompare(b.state))
                .map((s) => (
                  <option key={s.state} value={s.state}>
                    {s.state}
                  </option>
                ))}
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">District Eligibility Tier</span>
            <select
              value={cohortTier}
              onChange={(e) => {
                setCohortTier(e.target.value);
                setDistrictOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="">All 807 Districts</option>
              <option value="sufficiently_observed">Tier-1 (759 Eligible)</option>
              <option value="excluded_insufficient_history">Excluded / Sparse (48)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Search District</span>
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-text-muted absolute left-2.5 top-2.5" />
              <input
                type="text"
                placeholder="e.g. Pune, Thane..."
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setDistrictOffset(0);
                }}
                className="w-full rounded-lg border border-border-strong bg-elevated pl-8 pr-2.5 py-2 text-xs text-text-primary"
              />
            </div>
          </label>
        </div>
      </section>

      {/* C. Visualizations: Top States Category Composition + Dec Anomaly Concentration */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm xl:col-span-7">
          <h3 className="text-sm font-semibold text-text-primary">
            Top 12 States by Operational Volume &amp; Category Mix
          </h3>
          <p className="mb-3 text-xs text-text-secondary">
            Window: {statesResp?.date_start ?? summary.date_start} to {statesResp?.date_end ?? summary.date_end}
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={topStates} margin={{ top: 8, right: 12, left: 0, bottom: 24 }}>
                <CartesianGrid stroke={chartPalette.grid} strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="state"
                  tick={{ fill: chartPalette.axisTick, fontSize: 10 }}
                  angle={-25}
                  textAnchor="end"
                  height={56}
                />
                <YAxis
                  tick={{ fill: chartPalette.axisTick, fontSize: 11 }}
                  tickFormatter={(v: number) => formatCompact(v)}
                  width={52}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: chartPalette.tooltipBg,
                    borderColor: chartPalette.tooltipBorder,
                    color: chartPalette.tooltipText,
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                  }}
                  formatter={(val: unknown, name: string) => [
                    typeof val === "number" ? formatInteger(val) : "N/A",
                    name,
                  ]}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="total_bio" name="Biometric" fill={chartPalette.biometric} stackId="ops" />
                <Bar dataKey="total_demo" name="Demographic" fill={chartPalette.demographic} stackId="ops" />
                <Bar dataKey="total_enroll" name="Enrolment" fill={chartPalette.enrolment} stackId="ops" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm xl:col-span-5">
          <h3 className="text-sm font-semibold text-text-primary">
            December District HIGH+CRITICAL Alert Concentration (Top States)
          </h3>
          <p className="mb-3 text-xs text-text-secondary">
            Sum of Dec district-day HIGH/CRITICAL biometric + demographic alerts
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={(statesResp?.states ?? [])
                  .slice()
                  .sort((a, b) => b.dec_bio_demo_high_crit_district_events - a.dec_bio_demo_high_crit_district_events)
                  .slice(0, 10)}
                layout="vertical"
                margin={{ top: 4, right: 16, left: 20, bottom: 4 }}
              >
                <CartesianGrid stroke={chartPalette.grid} strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fill: chartPalette.axisTick, fontSize: 11 }} />
                <YAxis
                  dataKey="state"
                  type="category"
                  width={120}
                  tick={{ fill: chartPalette.axisTick, fontSize: 10 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: chartPalette.tooltipBg,
                    borderColor: chartPalette.tooltipBorder,
                    color: chartPalette.tooltipText,
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                  }}
                />
                <Bar
                  dataKey="dec_bio_demo_high_crit_district_events"
                  name="Dec H+C District Events"
                  fill="#EA580C"
                  radius={[0, 4, 4, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Paginated District Ranking Table */}
      <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-base font-semibold text-text-primary">
              Canonical District Intelligence Table
            </h3>
            <p className="text-xs text-text-secondary">
              Shows operational counts, bio/demo/enroll category shares, reporting coverage, and Dec anomaly counts.
            </p>
          </div>
          <span className="text-xs text-text-muted tabular-nums">
            {districtsResp?.pagination.total ?? 0} matching districts
          </span>
        </div>

        {!districtsResp || districtsResp.districts.length === 0 ? (
          <EmptyState
            title="No districts match filter criteria"
            message="Clear the district search or cohort filter to inspect all 807 canonical districts."
          />
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-border-subtle text-text-muted">
                    <th className="py-2 pr-2 font-medium">District (State | District)</th>
                    <th className="py-2 px-2 font-medium">Cohort Tier</th>
                    <th className="py-2 px-2 font-medium text-right">Days</th>
                    <th className="py-2 px-2 font-medium text-right">Total Ops</th>
                    <th className="py-2 px-2 font-medium text-right">Bio %</th>
                    <th className="py-2 px-2 font-medium text-right">Demo %</th>
                    <th className="py-2 px-2 font-medium text-right">Enroll %</th>
                    <th className="py-2 pl-2 font-medium text-right">Dec H+C</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle tabular-nums">
                  {districtsResp.districts.map((d) => (
                    <tr key={d.geography_id} className="hover:bg-elevated/60">
                      <td className="py-2 pr-2 font-medium text-text-primary">
                        {d.geography_id}
                        {d.low_volume_district ? (
                          <span className="ml-1.5 rounded bg-amber-500/15 px-1 py-0.5 text-[10px] text-status-warning">
                            low-vol
                          </span>
                        ) : null}
                      </td>
                      <td className="py-2 px-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                            d.cohort_eligible
                              ? "bg-emerald-500/15 text-status-success"
                              : "bg-elevated text-text-muted"
                          }`}
                        >
                          {d.cohort_eligible ? "Tier-1" : "Excluded"}
                        </span>
                      </td>
                      <td className="py-2 px-2 text-right">{d.active_reporting_days}</td>
                      <td className="py-2 px-2 text-right font-semibold">{formatInteger(d.total_operations)}</td>
                      <td className="py-2 px-2 text-right">
                        {d.bio_share_pct !== null ? `${d.bio_share_pct.toFixed(1)}%` : "N/A"}
                      </td>
                      <td className="py-2 px-2 text-right">
                        {d.demo_share_pct !== null ? `${d.demo_share_pct.toFixed(1)}%` : "N/A"}
                      </td>
                      <td className="py-2 px-2 text-right">
                        {d.enroll_share_pct !== null ? `${d.enroll_share_pct.toFixed(1)}%` : "N/A"}
                      </td>
                      <td className="py-2 pl-2 text-right font-medium text-status-warning">
                        {d.dec_high_crit_bio_demo_count}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-3 flex items-center justify-between text-xs text-text-muted">
              <span>
                Showing {districtsResp.pagination.offset + 1}–
                {districtsResp.pagination.offset + districtsResp.districts.length} of{" "}
                {districtsResp.pagination.total}
              </span>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={districtOffset === 0}
                  onClick={() => setDistrictOffset((o) => Math.max(0, o - 20))}
                  className="rounded border border-border-subtle px-2.5 py-1 disabled:opacity-40 hover:bg-elevated"
                >
                  Prev
                </button>
                <button
                  type="button"
                  disabled={!districtsResp.pagination.has_more}
                  onClick={() => setDistrictOffset((o) => o + 20)}
                  className="rounded border border-border-subtle px-2.5 py-1 disabled:opacity-40 hover:bg-elevated"
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
};
