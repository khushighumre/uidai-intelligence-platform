import React, { useEffect, useMemo, useState } from "react";
import { AlertTriangle, Info, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { EmptyState, ErrorState, LoadingSkeleton } from "../components/ui/StateFeedback";
import { useTheme } from "../context/ThemeContext";
import {
  DashboardApiClientError,
  fetchAnomalyAlerts,
  fetchAnomalyMetadata,
  fetchAnomalySeries,
  fetchAnomalySummary,
} from "../services/apiClient";
import type {
  AnomalyAlertRecord,
  AnomalyAlertsResponse,
  AnomalyMetadataResponse,
  AnomalySeriesResponse,
  AnomalySummaryResponse,
} from "../types/api";
import { formatCompact, formatInteger } from "../utils/formatters";

const SEVERITY_BADGE: Record<string, string> = {
  CRITICAL: "bg-red-500/15 text-status-danger border-status-danger/40",
  HIGH: "bg-orange-500/15 text-orange-600 dark:text-orange-400 border-orange-500/40",
  WATCH: "bg-amber-500/15 text-status-warning border-status-warning/40",
  NORMAL: "bg-emerald-500/15 text-status-success border-status-success/40",
  NOT_SCORABLE: "bg-elevated text-text-muted border-border-subtle",
};

export const AnomaliesPage: React.FC = () => {
  const { chartPalette } = useTheme();

  const [meta, setMeta] = useState<AnomalyMetadataResponse | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [summary, setSummary] = useState<AnomalySummaryResponse | null>(null);

  // Shared explorer/table filters
  const [sourceView, setSourceView] = useState<"state_daily" | "district_rollup" | "dec23_posthoc">("state_daily");
  const [period, setPeriod] = useState<"dec_holdout" | "nov_val" | "all">("dec_holdout");
  const [selectedState, setSelectedState] = useState<string>("Maharashtra");
  const [selectedDistrict, setSelectedDistrict] = useState<string>("Maharashtra | Thane");
  const [category, setCategory] = useState<"biometric" | "demographic" | "enrolment">("biometric");
  const [minSeverity, setMinSeverity] = useState<string>("HIGH");
  const [multiDistrictOnly, setMultiDistrictOnly] = useState<boolean>(false);
  const [alertOffset, setAlertOffset] = useState<number>(0);

  const [alertsResp, setAlertsResp] = useState<AnomalyAlertsResponse | null>(null);
  const [selectedAlert, setSelectedAlert] = useState<AnomalyAlertRecord | null>(null);

  // Single-entity lazy daily series scope
  const [seriesGrain, setSeriesGrain] = useState<"district" | "state">("district");
  const [seriesResp, setSeriesResp] = useState<AnomalySeriesResponse | null>(null);
  const [seriesLoading, setSeriesLoading] = useState(false);

  const targetName =
    category === "biometric" ? "total_bio" : category === "demographic" ? "total_demo" : "total_enroll";

  useEffect(() => {
    const controller = new AbortController();
    fetchAnomalyMetadata(controller.signal)
      .then(setMeta)
      .catch((err) => {
        if ((err as Error)?.name !== "AbortError") {
          setMetaError(err instanceof DashboardApiClientError ? err.message : "Failed to load anomaly metadata.");
        }
      });
    fetchAnomalySummary({ period: "all" }, controller.signal)
      .then(setSummary)
      .catch(() => {});
    return () => controller.abort();
  }, []);

  const districtsForSelectedState = useMemo(() => {
    if (!meta) return [];
    return meta.districts_by_state[selectedState] ?? [];
  }, [meta, selectedState]);

  useEffect(() => {
    if (districtsForSelectedState.length > 0 && !districtsForSelectedState.includes(selectedDistrict)) {
      setSelectedDistrict(districtsForSelectedState[0]);
    }
  }, [districtsForSelectedState, selectedDistrict]);

  useEffect(() => {
    const controller = new AbortController();
    fetchAnomalyAlerts(
      {
        sourceView,
        period,
        state: selectedState || undefined,
        category,
        minSeverity: minSeverity || undefined,
        multiDistrictOnly,
        limit: 20,
        offset: alertOffset,
      },
      controller.signal
    )
      .then((res) => {
        setAlertsResp(res);
        setSelectedAlert(res.alerts[0] ?? null);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [sourceView, period, selectedState, category, minSeverity, multiDistrictOnly, alertOffset]);

  useEffect(() => {
    const effectiveState = selectedState || "Maharashtra";
    const geoId = seriesGrain === "state" ? effectiveState : selectedDistrict;
    if (!geoId) return;
    if (seriesGrain === "district" && !geoId.includes(" | ")) return;
    const controller = new AbortController();
    setSeriesLoading(true);
    fetchAnomalySeries(
      {
        geographyLevel: seriesGrain,
        geographyId: geoId,
        targetName,
        startDate: period === "nov_val" ? "2025-11-10" : period === "dec_holdout" ? "2025-12-01" : "2025-09-01",
        endDate: period === "nov_val" ? "2025-11-29" : "2025-12-31",
      },
      controller.signal
    )
      .then(setSeriesResp)
      .catch(() => setSeriesResp(null))
      .finally(() => setSeriesLoading(false));
    return () => controller.abort();
  }, [seriesGrain, selectedState, selectedDistrict, targetName, period]);

  if (metaError) {
    return <ErrorState message={metaError} onRetry={() => window.location.reload()} />;
  }
  if (!meta) {
    return <LoadingSkeleton />;
  }

  return (
    <div className="space-y-6">
      {/* A & F. Header + Mandatory Non-Fraud & Label Disclosure */}
      <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <ShieldAlert className="h-5 w-5 text-accent-primary" />
              <h2 className="text-xl font-bold text-text-primary">Causal Anomaly Detection Monitor</h2>
              <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-semibold text-status-success">
                Calibration Locked · No Dec Refit
              </span>
            </div>
            <p className="mt-1 text-xs text-text-secondary">
              4 causal statistical detectors (Rolling MAD, Weekday MAD, CUSUM, Two-Window Shift) +
              District &amp; State Isolation Forests fused across 3 calibrated pillars (0.40 / 0.30 / 0.30).
            </p>
          </div>
          <span className="rounded border border-status-warning/40 bg-amber-500/10 px-2.5 py-1 text-xs font-semibold text-status-warning">
            Ground-Truth Labels: Unavailable ({String(meta.ground_truth_labels_available)})
          </span>
        </div>

        <div className="mt-3 rounded-lg border border-status-warning/35 bg-amber-500/10 px-3.5 py-2.5 text-xs text-text-primary flex items-start gap-2">
          <AlertTriangle className="h-4 w-4 text-status-warning shrink-0 mt-0.5" />
          <div>
            <strong>Important Research Governance:</strong> Detected alerts indicate operational
            distribution deviations—never confirmed fraud or synthetic ground truth. Missing
            sources (including <strong>{meta.missing_december_enrolment_days}</strong> missing Dec
            enrolment days) remain strictly <span className="font-mono">NOT_SCORABLE</span>, never 0.
          </div>
        </div>
      </section>

      {/* B. Controls */}
      <section className="rounded-xl border border-border-subtle bg-surface p-4 shadow-sm">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Alert Source View</span>
            <select
              value={sourceView}
              onChange={(e) => {
                setSourceView(e.target.value as "state_daily" | "district_rollup" | "dec23_posthoc");
                setAlertOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="state_daily">State Daily Rollups</option>
              <option value="district_rollup">District Dec Summaries (759)</option>
              <option value="dec23_posthoc">Dec 23 Forensics (POST-HOC)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Evaluation Period</span>
            <select
              value={period}
              onChange={(e) => {
                setPeriod(e.target.value as "dec_holdout" | "nov_val" | "all");
                setAlertOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="dec_holdout">Locked Dec 1–31 Holdout</option>
              <option value="nov_val">Pre-Dec Validation (Nov 10–29)</option>
              <option value="all">Sep–Dec Context</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Category</span>
            <select
              value={category}
              onChange={(e) => {
                setCategory(e.target.value as "biometric" | "demographic" | "enrolment");
                setAlertOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="biometric">Biometric (total_bio)</option>
              <option value="demographic">Demographic (total_demo)</option>
              <option value="enrolment">Enrolment (total_enroll)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">State</span>
            <select
              value={selectedState}
              onChange={(e) => {
                setSelectedState(e.target.value);
                setAlertOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="">All 36 States</option>
              {meta.states.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">District (Single-Series View)</span>
            <select
              value={selectedDistrict}
              disabled={!selectedState || districtsForSelectedState.length === 0}
              onChange={(e) => setSelectedDistrict(e.target.value)}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary disabled:opacity-50"
            >
              {districtsForSelectedState.map((d) => (
                <option key={d} value={d}>
                  {d.split(" | ")[1]}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Min Severity Filter</span>
            <select
              value={minSeverity}
              onChange={(e) => {
                setMinSeverity(e.target.value);
                setAlertOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="">All Severities</option>
              <option value="CRITICAL">CRITICAL only</option>
              <option value="HIGH">HIGH &amp; CRITICAL</option>
              <option value="WATCH">WATCH &amp; above</option>
            </select>
          </label>
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label className="inline-flex items-center gap-2 text-text-secondary cursor-pointer">
            <input
              type="checkbox"
              checked={multiDistrictOnly}
              onChange={(e) => {
                setMultiDistrictOnly(e.target.checked);
                setAlertOffset(0);
              }}
              className="rounded border-border-strong"
            />
            Show Multi-District Concurrent State Events only (`&gt;=3` districts &amp; `&gt;=25%` share)
          </label>
          <div className="flex items-center gap-2">
            <span className="text-text-muted">Daily Causal Series Grain:</span>
            <button
              type="button"
              onClick={() => setSeriesGrain("district")}
              className={`rounded px-2.5 py-1 font-medium ${
                seriesGrain === "district" ? "bg-accent-primary text-white" : "bg-elevated text-text-secondary"
              }`}
            >
              District
            </button>
            <button
              type="button"
              onClick={() => setSeriesGrain("state")}
              className={`rounded px-2.5 py-1 font-medium ${
                seriesGrain === "state" ? "bg-accent-primary text-white" : "bg-elevated text-text-secondary"
              }`}
            >
              State
            </button>
          </div>
        </div>
      </section>

      {/* D. Lazy Single-Geography Causal Series & December Daily Pattern */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm xl:col-span-7">
          <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-text-primary">
                Daily Activity vs. Causal Baseline — {seriesGrain === "state" ? selectedState || "Select state" : selectedDistrict}
              </h3>
              <p className="text-xs text-text-secondary">
                {seriesResp?.series_note ?? "On-demand scoring from frozen Phase 6 pipeline."}
              </p>
            </div>
            {seriesResp ? (
              <div className="flex flex-wrap gap-1.5 text-[11px] tabular-nums">
                <span className="rounded bg-red-500/15 px-2 py-0.5 text-status-danger font-medium">
                  CRIT: {seriesResp.summary_stats.critical_days}
                </span>
                <span className="rounded bg-orange-500/15 px-2 py-0.5 text-orange-600 dark:text-orange-400 font-medium">
                  HIGH: {seriesResp.summary_stats.high_days}
                </span>
                <span className="rounded bg-elevated px-2 py-0.5 text-text-muted font-medium">
                  NOT_SCORABLE: {seriesResp.summary_stats.not_scorable_days}
                </span>
              </div>
            ) : null}
          </div>

          {seriesLoading ? (
            <div className="h-72 animate-pulse rounded-lg bg-elevated" />
          ) : !seriesResp || seriesResp.points.length === 0 ? (
            <EmptyState
              title="No series available for selection"
              message="Choose a valid Tier-1 district or state to view its causal detector trace."
            />
          ) : (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={seriesResp.points} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke={chartPalette.grid} strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="date"
                    tick={{ fill: chartPalette.axisTick, fontSize: 11 }}
                    tickFormatter={(v: string) => v.slice(5)}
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
                      typeof val === "number" ? formatInteger(val) : "NOT_SCORABLE / Unobserved",
                      name,
                    ]}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Line
                    type="monotone"
                    dataKey="raw_value"
                    name={`Observed (${category})`}
                    stroke={chartPalette.biometric}
                    strokeWidth={2}
                    dot={{ r: 2 }}
                    connectNulls={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="trailing_28d_median"
                    name="Trailing 28d Median (Causal)"
                    stroke={chartPalette.baselineForecast}
                    strokeWidth={2}
                    strokeDasharray="4 3"
                    dot={false}
                    connectNulls={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </section>

        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm xl:col-span-5">
          <h3 className="text-sm font-semibold text-text-primary">
            December District Alert Distribution Timeline
          </h3>
          <p className="mb-3 text-xs text-text-secondary">
            Daily WATCH, HIGH &amp; CRITICAL district counts (peak Dec 23 during biometric contraction)
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={summary?.daily_december_pattern ?? []}
                margin={{ top: 8, right: 8, left: 0, bottom: 0 }}
              >
                <CartesianGrid stroke={chartPalette.grid} strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="date"
                  tick={{ fill: chartPalette.axisTick, fontSize: 10 }}
                  tickFormatter={(v: string) => v.slice(8)}
                />
                <YAxis tick={{ fill: chartPalette.axisTick, fontSize: 11 }} width={40} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: chartPalette.tooltipBg,
                    borderColor: chartPalette.tooltipBorder,
                    color: chartPalette.tooltipText,
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="watch_count" name="WATCH" fill="#F59E0B" stackId="a" />
                <Bar dataKey="high_count" name="HIGH" fill="#EA580C" stackId="a" />
                <Bar dataKey="critical_count" name="CRITICAL" fill="#DC2626" stackId="a" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* C & E. Paginated Alert Table + Selected Alert Forensic Detail Panel */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm xl:col-span-8">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-text-primary">
                Anomaly Alerts &amp; Geographic Rollups
              </h3>
              <p className="text-xs text-text-secondary">
                {alertsResp?.data_disclaimer ?? "Loading verified Phase 6 outputs..."}
              </p>
            </div>
          </div>

          {!alertsResp || alertsResp.alerts.length === 0 ? (
            <EmptyState
              title="No matching alert records"
              message="Relax severity filters or choose another state / category."
            />
          ) : (
            <>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-border-subtle text-text-muted">
                      <th className="py-2 pr-2 font-medium">Date / Scope</th>
                      <th className="py-2 px-2 font-medium">Geography</th>
                      <th className="py-2 px-2 font-medium">Category</th>
                      <th className="py-2 px-2 font-medium">Severity</th>
                      <th className="py-2 px-2 font-medium text-right">Combined</th>
                      <th className="py-2 pl-2 font-medium">Evidence Summary</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-subtle tabular-nums">
                    {alertsResp.alerts.map((al, i) => {
                      const active = selectedAlert === al;
                      return (
                        <tr
                          key={`${al.geography_id}-${al.observation_date ?? i}-${al.target_name}`}
                          onClick={() => setSelectedAlert(al)}
                          className={`cursor-pointer transition ${
                            active ? "bg-accent-soft/40 dark:bg-accent-soft/30" : "hover:bg-elevated/60"
                          }`}
                        >
                          <td className="py-2 pr-2 font-mono text-[11px] text-text-secondary">
                            {al.observation_date ?? "Dec Rollup"}
                          </td>
                          <td className="py-2 px-2 font-medium text-text-primary">
                            {al.geography_id}
                            {al.low_volume_flag ? (
                              <span className="ml-1.5 rounded bg-amber-500/15 px-1 py-0.5 text-[10px] text-status-warning">
                                low-vol
                              </span>
                            ) : null}
                          </td>
                          <td className="py-2 px-2 capitalize text-text-secondary">{al.category}</td>
                          <td className="py-2 px-2">
                            <span
                              className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                                SEVERITY_BADGE[al.severity_tier] ?? SEVERITY_BADGE.NOT_SCORABLE
                              }`}
                            >
                              {al.severity_tier}
                            </span>
                          </td>
                          <td className="py-2 px-2 text-right font-mono">
                            {al.combined_score !== null ? al.combined_score.toFixed(4) : "N/A"}
                          </td>
                          <td className="py-2 pl-2 text-text-secondary max-w-xs truncate">
                            {al.explanation}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="mt-3 flex items-center justify-between text-xs text-text-muted">
                <span>
                  Showing {alertsResp.pagination.offset + 1}–
                  {alertsResp.pagination.offset + alertsResp.alerts.length} of{" "}
                  {alertsResp.pagination.total}
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={alertOffset === 0}
                    onClick={() => setAlertOffset((o) => Math.max(0, o - 20))}
                    className="rounded border border-border-subtle px-2.5 py-1 disabled:opacity-40 hover:bg-elevated"
                  >
                    Prev
                  </button>
                  <button
                    type="button"
                    disabled={!alertsResp.pagination.has_more}
                    onClick={() => setAlertOffset((o) => o + 20)}
                    className="rounded border border-border-subtle px-2.5 py-1 disabled:opacity-40 hover:bg-elevated"
                  >
                    Next
                  </button>
                </div>
              </div>
            </>
          )}
        </section>

        {/* E. Alert Detail Inspector */}
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm xl:col-span-4">
          <div className="flex items-center gap-2 mb-3">
            <Info className="h-4.5 w-4.5 text-accent-primary" />
            <h3 className="text-base font-semibold text-text-primary">Alert Evidence Inspector</h3>
          </div>

          {!selectedAlert ? (
            <EmptyState
              title="Select an alert row"
              message="Click any row in the alert table to inspect detector scores and severity reasoning."
            />
          ) : (
            <div className="space-y-3 text-xs">
              <div className="rounded-lg border border-border-subtle bg-elevated/50 p-3">
                <p className="font-semibold text-text-primary">{selectedAlert.geography_id}</p>
                <p className="mt-0.5 text-text-secondary">
                  {selectedAlert.observation_date ?? "December Aggregate"} · {selectedAlert.target_name} ·{" "}
                  <span className="font-mono">{selectedAlert.analysis_status}</span>
                </p>
                <p className="mt-2 text-text-primary">{selectedAlert.explanation}</p>
              </div>

              <div className="rounded-lg border border-border-subtle bg-elevated/30 p-3">
                <p className="font-semibold text-text-muted uppercase text-[11px] mb-2">
                  Supporting Detector Signals &amp; Context
                </p>
                <dl className="space-y-1.5 tabular-nums">
                  {Object.entries(selectedAlert.detector_evidence).map(([k, v]) => (
                    <div key={k} className="flex justify-between gap-2 border-b border-border-subtle/50 pb-1">
                      <dt className="font-mono text-text-secondary">{k}</dt>
                      <dd className="font-mono font-medium text-text-primary">{String(v ?? "null")}</dd>
                    </div>
                  ))}
                </dl>
              </div>

              <p className="text-[11px] text-text-muted font-mono">
                Caveat: {selectedAlert.interpretation_caveat}
              </p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
