import React, { useEffect, useMemo, useState } from "react";
import { AlertCircle, ArrowUpDown, CheckCircle2, Info, Search, TrendingUp } from "lucide-react";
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
  fetchForecastComparison,
  fetchForecastMetadata,
  fetchForecastSeries,
  fetchForecastSummary,
} from "../services/apiClient";
import type {
  ForecastComparisonResponse,
  ForecastMetadataResponse,
  ForecastSeriesResponse,
  ForecastSummaryResponse,
} from "../types/api";
import { formatCompact, formatInteger } from "../utils/formatters";

export const ForecastingPage: React.FC = () => {
  const { chartPalette } = useTheme();

  const [meta, setMeta] = useState<ForecastMetadataResponse | null>(null);
  const [metaError, setMetaError] = useState<{ message: string; code?: string } | null>(null);

  const [split, setSplit] = useState<"heldout_december" | "validation">("heldout_december");
  const [geoLevel, setGeoLevel] = useState<"district" | "state" | "national">("district");
  const [selectedState, setSelectedState] = useState<string>("Maharashtra");
  const [selectedGeoId, setSelectedGeoId] = useState<string>("Maharashtra | Pune");
  const [target, setTarget] = useState<"total_bio" | "total_demo">("total_demo");
  const [horizon, setHorizon] = useState<1 | 7>(1);

  const [summary, setSummary] = useState<ForecastSummaryResponse | null>(null);
  const [series, setSeries] = useState<ForecastSeriesResponse | null>(null);
  const [seriesLoading, setSeriesLoading] = useState(false);
  const [seriesError, setSeriesError] = useState<string | null>(null);

  const [comparison, setComparison] = useState<ForecastComparisonResponse | null>(null);
  const [compSearch, setCompSearch] = useState("");
  const [compOffset, setCompOffset] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    fetchForecastMetadata(controller.signal)
      .then((res) => {
        setMeta(res);
        setMetaError(null);
      })
      .catch((err) => {
        if ((err as Error)?.name !== "AbortError") {
          setMetaError({
            message: err instanceof DashboardApiClientError ? err.message : "Failed to load forecasting metadata.",
            code: err instanceof DashboardApiClientError ? err.errorCode : undefined,
          });
        }
      });
    return () => controller.abort();
  }, []);

  // Derive selectable eligible geographies cleanly from metadata
  const districtOptionsForState = useMemo(() => {
    if (!meta) return [];
    return meta.geographies
      .filter(
        (g) =>
          g.geography_level === "district" &&
          g.cohort_eligible &&
          g.parent_state === selectedState
      )
      .sort((a, b) => a.geography_id.localeCompare(b.geography_id));
  }, [meta, selectedState]);

  useEffect(() => {
    if (!meta) return;
    if (geoLevel === "national") {
      setSelectedGeoId("ALL_INDIA");
    } else if (geoLevel === "state") {
      setSelectedGeoId(selectedState);
    } else {
      const exists = districtOptionsForState.some((d) => d.geography_id === selectedGeoId);
      if (!exists && districtOptionsForState.length > 0) {
        setSelectedGeoId(districtOptionsForState[0].geography_id);
      }
    }
  }, [geoLevel, selectedState, districtOptionsForState, meta, selectedGeoId]);

  useEffect(() => {
    const controller = new AbortController();
    fetchForecastSummary({ split }, controller.signal)
      .then(setSummary)
      .catch(() => {});
    return () => controller.abort();
  }, [split]);

  useEffect(() => {
    if (!selectedGeoId) return;
    if (geoLevel === "national" && selectedGeoId !== "ALL_INDIA") return;
    if (geoLevel === "state" && selectedGeoId !== selectedState) return;
    if (geoLevel === "district" && !selectedGeoId.startsWith(`${selectedState} | `)) return;

    const controller = new AbortController();
    setSeriesLoading(true);
    setSeriesError(null);
    fetchForecastSeries(
      {
        geographyLevel: geoLevel,
        geographyId: selectedGeoId,
        targetName: target,
        forecastHorizon: horizon,
        split,
      },
      controller.signal
    )
      .then((res) => {
        setSeries(res);
      })
      .catch((err) => {
        if ((err as Error)?.name !== "AbortError") {
          setSeries(null);
          setSeriesError(
            err instanceof DashboardApiClientError ? err.message : "Failed to load forecast trajectory."
          );
        }
      })
      .finally(() => setSeriesLoading(false));
    return () => controller.abort();
  }, [geoLevel, selectedGeoId, target, horizon, split]);

  useEffect(() => {
    const controller = new AbortController();
    fetchForecastComparison(
      {
        geographyLevel: geoLevel,
        targetName: target,
        forecastHorizon: horizon,
        parentState: geoLevel === "district" ? selectedState : undefined,
        search: compSearch || undefined,
        limit: 15,
        offset: compOffset,
      },
      controller.signal
    )
      .then(setComparison)
      .catch(() => {});
    return () => controller.abort();
  }, [geoLevel, target, horizon, selectedState, compSearch, compOffset]);

  if (metaError) {
    return (
      <ErrorState
        message={metaError.message}
        errorCode={metaError.code}
        onRetry={() => window.location.reload()}
      />
    );
  }
  if (!meta) {
    return <LoadingSkeleton />;
  }

  const barData =
    summary?.rows.map((r) => ({
      scope: `${r.geography_level === "district" ? "Dist" : "State"} ${r.target_name === "total_bio" ? "Bio" : "Demo"} h${r.forecast_horizon}`,
      ML: r.ml_wape,
      Baseline: r.baseline_wape,
    })) ?? [];

  return (
    <div className="space-y-6">
      {/* A. Header & Governance */}
      <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <TrendingUp className="h-5 w-5 text-accent-primary" />
              <h2 className="text-xl font-bold text-text-primary">Forecasting Intelligence</h2>
              <span className="rounded-full bg-accent-soft/80 dark:bg-accent-soft/50 px-2.5 py-0.5 text-xs font-semibold text-accent-primary">
                ML beats baseline: {summary ? `${summary.ml_wins_count} / ${summary.ml_comparisons_count}` : "4 / 8"} (Dec Holdout)
              </span>
            </div>
            <p className="mt-1 text-xs text-text-secondary">
              Targets: <span className="font-mono">{meta.targets.join(", ")}</span> · Horizons:{" "}
              <span className="font-mono">h=1, h=7</span> · Scopes: 759 Tier-1 districts, 36 states, 1 national reference
            </p>
          </div>
          <span className="rounded-md border border-status-warning/40 bg-amber-500/10 px-2.5 py-1 text-xs font-medium text-status-warning">
            Policy: {meta.decision_policy_status} · Intervals: {meta.uncertainty_status}
          </span>
        </div>

        <div className="mt-3 rounded-lg border border-border-subtle bg-elevated/50 px-3.5 py-2 text-xs text-text-secondary flex items-start gap-2">
          <Info className="h-4 w-4 text-accent-primary shrink-0 mt-0.5" />
          <span>
            Validation (<span className="font-mono">Nov 10–29; h=7 purged after Nov 23</span>) and Held-Out December (
            <span className="font-mono">Dec 1–31</span>, frozen checkpoints) are strictly isolated. Zero future forecasts beyond Dec 2025 are generated.
          </span>
        </div>
      </section>

      {/* B. Interactive Filters */}
      <section className="rounded-xl border border-border-subtle bg-surface p-4 shadow-sm">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Evaluation Period</span>
            <select
              value={split}
              onChange={(e) => setSplit(e.target.value as "heldout_december" | "validation")}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="heldout_december">Held-Out Dec 2025</option>
              <option value="validation">Validation (Nov 10–29)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Geographic Grain</span>
            <select
              value={geoLevel}
              onChange={(e) => setGeoLevel(e.target.value as "district" | "state" | "national")}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="district">District (759 Tier-1)</option>
              <option value="state">State (36 Pooled)</option>
              <option value="national">National (Baseline Only)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">State</span>
            <select
              disabled={geoLevel === "national"}
              value={selectedState}
              onChange={(e) => {
                setSelectedState(e.target.value);
                setCompOffset(0);
              }}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary disabled:opacity-50"
            >
              {meta.states.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">District / Entity</span>
            <select
              disabled={geoLevel !== "district"}
              value={selectedGeoId}
              onChange={(e) => setSelectedGeoId(e.target.value)}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary disabled:opacity-50"
            >
              {geoLevel === "district" ? (
                districtOptionsForState.map((d) => (
                  <option key={d.geography_id} value={d.geography_id}>
                    {d.district_name}
                  </option>
                ))
              ) : (
                <option value={selectedGeoId}>{selectedGeoId}</option>
              )}
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Target Metric</span>
            <select
              value={target}
              onChange={(e) => setTarget(e.target.value as "total_bio" | "total_demo")}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value="total_bio">Biometric (total_bio)</option>
              <option value="total_demo">Demographic (total_demo)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-text-muted">Horizon</span>
            <select
              value={horizon}
              onChange={(e) => setHorizon(Number(e.target.value) as 1 | 7)}
              className="rounded-lg border border-border-strong bg-elevated px-2.5 py-2 text-xs text-text-primary"
            >
              <option value={1}>h = 1 day ahead</option>
              <option value={7}>h = 7 days ahead</option>
            </select>
          </label>
        </div>
      </section>

      {/* C. Trajectory & Error Comparison Charts */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm xl:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-text-primary">
                Actual vs. Predicted Trajectory — {selectedGeoId}
              </h3>
              <p className="text-xs text-text-secondary">
                {series
                  ? `Route: ${series.active_policy_route} · ML: ${series.ml_config_id ?? "N/A (Baseline Only)"} · Baseline: ${series.baseline_name}`
                  : "Loading selected series..."}
              </p>
            </div>
            {series ? (
              <div className="flex flex-wrap gap-2 text-xs tabular-nums">
                {series.summary_metrics.ml_wape_pct !== undefined && series.summary_metrics.ml_wape_pct !== null ? (
                  <span className="rounded bg-elevated px-2 py-1 font-medium text-text-primary">
                    ML WAPE: {series.summary_metrics.ml_wape_pct}%
                  </span>
                ) : null}
                {series.summary_metrics.baseline_wape_pct !== undefined && series.summary_metrics.baseline_wape_pct !== null ? (
                  <span className="rounded bg-elevated px-2 py-1 font-medium text-text-secondary">
                    Baseline WAPE: {series.summary_metrics.baseline_wape_pct}%
                  </span>
                ) : null}
              </div>
            ) : null}
          </div>

          {seriesLoading ? (
            <div className="h-72 animate-pulse rounded-lg bg-elevated" />
          ) : seriesError ? (
            <ErrorState title="Forecast series unavailable" message={seriesError} />
          ) : !series || series.points.length === 0 ? (
            <EmptyState
              title="No scored predictions for selection"
              message="Try another district, target, or split window."
            />
          ) : (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={series.points} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke={chartPalette.grid} strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="target_date"
                    tick={{ fill: chartPalette.axisTick, fontSize: 11 }}
                    tickFormatter={(v: string) => v.slice(5)}
                  />
                  <YAxis
                    tick={{ fill: chartPalette.axisTick, fontSize: 11 }}
                    tickFormatter={(v: number) => formatCompact(v)}
                    width={54}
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
                      typeof val === "number" ? formatInteger(val) : "Not Observed",
                      name,
                    ]}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Line
                    type="monotone"
                    dataKey="actual_value"
                    name="Actual Observed"
                    stroke={chartPalette.actual}
                    strokeWidth={2}
                    dot={{ r: 2 }}
                    connectNulls={false}
                  />
                  {series.ml_available_for_scope ? (
                    <Line
                      type="monotone"
                      dataKey="ml_predicted"
                      name={`ML (${series.ml_config_id})`}
                      stroke={chartPalette.mlForecast}
                      strokeWidth={2}
                      dot={false}
                      connectNulls={false}
                    />
                  ) : null}
                  <Line
                    type="monotone"
                    dataKey="baseline_predicted"
                    name={`Baseline (${series.baseline_name})`}
                    stroke={chartPalette.baselineForecast}
                    strokeWidth={2}
                    strokeDasharray="5 4"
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
            ML vs. Frozen Baseline WAPE ({split === "heldout_december" ? "Held-Out Dec" : "Nov Validation"})
          </h3>
          <p className="mb-3 text-xs text-text-secondary">
            Lower WAPE is better. ML does not universally beat adaptive baselines.
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 8, right: 8, left: 0, bottom: 16 }}>
                <CartesianGrid stroke={chartPalette.grid} strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="scope"
                  tick={{ fill: chartPalette.axisTick, fontSize: 10 }}
                  angle={-20}
                  textAnchor="end"
                  height={48}
                />
                <YAxis
                  tick={{ fill: chartPalette.axisTick, fontSize: 11 }}
                  tickFormatter={(v: number) => `${v}%`}
                  width={44}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: chartPalette.tooltipBg,
                    borderColor: chartPalette.tooltipBorder,
                    color: chartPalette.tooltipText,
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                  }}
                  formatter={(v: unknown, name: string) => [
                    typeof v === "number" ? `${v.toFixed(2)}%` : "N/A",
                    name,
                  ]}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="ML" fill={chartPalette.mlForecast} radius={[3, 3, 0, 0]} />
                <Bar dataKey="Baseline" fill={chartPalette.baselineForecast} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* D. Complete 8-Combination Performance Table & National Baselines */}
      {summary ? (
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="text-base font-semibold text-text-primary">
                Matched Benchmark Table ({summary.split === "heldout_december" ? "Held-Out December" : "Nov Validation"})
              </h3>
              <p className="text-xs text-text-secondary">
                Negative WAPE delta indicates frozen ML outperformed the frozen Phase 5.3.2 baseline.
              </p>
            </div>
            <div className="flex flex-wrap gap-2 text-xs">
              {summary.metric_definitions.slice(0, 3).map((d) => (
                <span key={d.metric} className="rounded border border-border-subtle bg-elevated/60 px-2 py-1 text-[11px] text-text-secondary" title={d.definition}>
                  <strong>{d.metric}:</strong> {d.definition.split(":")[0]}
                </span>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-border-subtle text-text-muted">
                  <th className="py-2 pr-2 font-medium">Combination</th>
                  <th className="py-2 px-2 font-medium">Frozen ML</th>
                  <th className="py-2 px-2 font-medium">Baseline</th>
                  <th className="py-2 px-2 font-medium text-right">Rows</th>
                  <th className="py-2 px-2 font-medium text-right">ML WAPE</th>
                  <th className="py-2 px-2 font-medium text-right">Base WAPE</th>
                  <th className="py-2 px-2 font-medium text-right">Delta (pp)</th>
                  <th className="py-2 px-2 font-medium text-right">ML MAE</th>
                  <th className="py-2 px-2 font-medium text-right">ML Bias</th>
                  <th className="py-2 pl-2 font-medium">Phase 5.5 Route</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle tabular-nums">
                {summary.rows.map((row) => (
                  <tr key={row.combination_key} className="hover:bg-elevated/60">
                    <td className="py-2 pr-2 font-medium text-text-primary">
                      {row.geography_level} · {row.target_name} · h={row.forecast_horizon}
                    </td>
                    <td className="py-2 px-2 font-mono text-[11px] text-text-secondary">{row.ml_config_id}</td>
                    <td className="py-2 px-2 text-text-secondary">{row.baseline_name}</td>
                    <td className="py-2 px-2 text-right">{formatInteger(row.scored_rows)}</td>
                    <td className="py-2 px-2 text-right font-semibold">{row.ml_wape?.toFixed(2)}%</td>
                    <td className="py-2 px-2 text-right">{row.baseline_wape.toFixed(2)}%</td>
                    <td
                      className={`py-2 px-2 text-right font-semibold ${
                        row.ml_beats_baseline ? "text-status-success" : "text-status-danger"
                      }`}
                    >
                      <span className="inline-flex items-center gap-1">
                        {row.ml_beats_baseline ? (
                          <CheckCircle2 className="h-3.5 w-3.5" />
                        ) : (
                          <AlertCircle className="h-3.5 w-3.5" />
                        )}
                        {row.wape_delta_pp !== null && row.wape_delta_pp > 0
                          ? `+${row.wape_delta_pp.toFixed(2)}`
                          : row.wape_delta_pp?.toFixed(2)}
                      </span>
                    </td>
                    <td className="py-2 px-2 text-right">{row.ml_mae?.toFixed(2)}</td>
                    <td className="py-2 px-2 text-right">
                      {row.ml_bias !== null && row.ml_bias > 0 ? `+${row.ml_bias.toFixed(2)}` : row.ml_bias?.toFixed(2)}
                    </td>
                    <td className="py-2 pl-2">
                      <span className="rounded bg-elevated px-2 py-0.5 text-[11px] font-medium text-text-primary">
                        {row.active_policy_route}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      {/* E. Per-Geography Error Explorer (December Held-Out Breakdown) */}
      {comparison && geoLevel !== "national" ? (
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-text-primary flex items-center gap-2">
                <ArrowUpDown className="h-4 w-4 text-accent-primary" />
                Held-Out Geography Error Breakdown ({geoLevel} · {target} · h={horizon})
              </h3>
              <p className="text-xs text-text-secondary">
                Click any row to load its time-series chart above ({formatInteger(comparison.pagination.total)} matching entries).
              </p>
            </div>
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-text-muted absolute left-2.5 top-2.5" />
              <input
                type="text"
                placeholder="Filter geography..."
                value={compSearch}
                onChange={(e) => {
                  setCompSearch(e.target.value);
                  setCompOffset(0);
                }}
                className="rounded-lg border border-border-strong bg-elevated pl-8 pr-3 py-1.5 text-xs text-text-primary"
              />
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-border-subtle text-text-muted">
                  <th className="py-2 pr-2 font-medium">Rank</th>
                  <th className="py-2 px-2 font-medium">Geography</th>
                  <th className="py-2 px-2 font-medium text-right">Rows</th>
                  <th className="py-2 px-2 font-medium text-right">Actual Sum</th>
                  <th className="py-2 px-2 font-medium text-right">ML WAPE</th>
                  <th className="py-2 px-2 font-medium text-right">Base WAPE</th>
                  <th className="py-2 pl-2 font-medium text-right">ML MAE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle tabular-nums">
                {comparison.geography_rows.map((g) => (
                  <tr
                    key={g.geography_id}
                    onClick={() => {
                      if (g.geography_level === "district") {
                        setSelectedState(g.parent_state);
                        setSelectedGeoId(g.geography_id);
                      } else if (g.geography_level === "state") {
                        setSelectedState(g.geography_id);
                        setSelectedGeoId(g.geography_id);
                      }
                    }}
                    className="cursor-pointer hover:bg-elevated/70"
                  >
                    <td className="py-2 pr-2 text-text-muted">#{g.error_volume_rank}</td>
                    <td className="py-2 px-2 font-medium text-text-primary">
                      {g.geography_id}
                      {g.low_volume_warning ? (
                        <span className="ml-2 rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-status-warning">
                          low-vol
                        </span>
                      ) : null}
                    </td>
                    <td className="py-2 px-2 text-right">{g.scored_rows}</td>
                    <td className="py-2 px-2 text-right">{formatInteger(g.actual_sum)}</td>
                    <td className="py-2 px-2 text-right font-medium">{g.ml_wape !== null ? `${g.ml_wape.toFixed(2)}%` : "N/A"}</td>
                    <td className="py-2 px-2 text-right">{g.baseline_wape !== null ? `${g.baseline_wape.toFixed(2)}%` : "N/A"}</td>
                    <td className="py-2 pl-2 text-right">{g.ml_mae.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-3 flex items-center justify-between text-xs text-text-muted">
            <span>
              Showing {comparison.pagination.offset + 1}–
              {comparison.pagination.offset + comparison.geography_rows.length} of{" "}
              {comparison.pagination.total}
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={compOffset === 0}
                onClick={() => setCompOffset((o) => Math.max(0, o - 15))}
                className="rounded border border-border-subtle px-2.5 py-1 disabled:opacity-40 hover:bg-elevated"
              >
                Prev
              </button>
              <button
                type="button"
                disabled={!comparison.pagination.has_more}
                onClick={() => setCompOffset((o) => o + 15)}
                className="rounded border border-border-subtle px-2.5 py-1 disabled:opacity-40 hover:bg-elevated"
              >
                Next
              </button>
            </div>
          </div>
        </section>
      ) : null}
    </div>
  );
};
