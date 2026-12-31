import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Database,
  FileCheck2,
  Lock,
  Map,
  MapPin,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import { ArchitectureFlow } from "../components/overview/ArchitectureFlow";
import { OverviewCharts } from "../components/overview/OverviewCharts";
import { KpiCard } from "../components/ui/KpiCard";
import { EmptyState, ErrorState, LoadingSkeleton } from "../components/ui/StateFeedback";
import { DashboardApiClientError, fetchOverview } from "../services/apiClient";
import type { OverviewResponse } from "../types/api";
import { formatInteger } from "../utils/formatters";

type DateWindowPreset = "all" | "dense" | "december";

const WINDOW_PRESETS: Record<
  DateWindowPreset,
  { label: string; startDate?: string; endDate?: string }
> = {
  all: { label: "All Study (Mar–Dec 2025)" },
  dense: {
    label: "Dense Regime (Sep–Dec 2025)",
    startDate: "2025-09-01",
    endDate: "2025-12-31",
  },
  december: {
    label: "Held-Out Dec 2025",
    startDate: "2025-12-01",
    endDate: "2025-12-31",
  },
};

export const OverviewPage: React.FC = () => {
  const [preset, setPreset] = useState<DateWindowPreset>("all");
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ message: string; code?: string } | null>(null);

  const loadData = useCallback(async (selectedPreset: DateWindowPreset, signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    const range = WINDOW_PRESETS[selectedPreset];
    try {
      const res = await fetchOverview(
        { startDate: range.startDate, endDate: range.endDate },
        signal
      );
      setOverview(res);
    } catch (err) {
      if ((err as Error)?.name === "AbortError") {
        return;
      }
      if (err instanceof DashboardApiClientError) {
        setError({ message: err.message, code: err.errorCode });
      } else {
        setError({ message: "Unexpected error while loading overview data." });
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadData(preset, controller.signal);
    return () => controller.abort();
  }, [preset, loadData]);

  if (loading && !overview) {
    return <LoadingSkeleton />;
  }

  if (error && !overview) {
    return (
      <ErrorState
        message={error.message}
        errorCode={error.code}
        onRetry={() => void loadData(preset)}
      />
    );
  }

  if (!overview) {
    return (
      <EmptyState
        title="No overview artifacts available"
        message="Backend returned an empty response payload."
      />
    );
  }

  const { dataset, feature_store, forecasting, anomaly_detection, governance } = overview;

  return (
    <div className="space-y-6">
      {/* A. Welcome Section */}
      <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
          <div className="max-w-3xl">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-accent-soft/90 dark:bg-accent-soft/50 px-2.5 py-0.5 text-xs font-semibold text-accent-primary">
                Phase 8.2 Live Overview
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-status-success">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Backend: {overview.backend_status.toUpperCase()}
              </span>
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-status-warning">
                <Lock className="h-3 w-3" />
                production_active = {String(governance.production_active)}
              </span>
            </div>
            <h2 className="mt-2.5 text-xl font-bold tracking-tight text-text-primary sm:text-2xl">
              {overview.product_name}
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-text-secondary">
              {overview.platform_description}
            </p>
            <div className="mt-3 rounded-lg border border-status-warning/30 bg-amber-500/10 px-3.5 py-2 text-xs text-text-primary">
              <strong className="font-semibold text-status-warning">Research Governance Notice: </strong>
              {overview.research_only_notice}
            </div>
          </div>

          <div className="flex flex-col gap-2 shrink-0">
            <span className="text-xs font-medium text-text-muted">Trajectory Date Filter</span>
            <div className="inline-flex flex-wrap rounded-lg border border-border-subtle bg-elevated p-1">
              {(Object.keys(WINDOW_PRESETS) as DateWindowPreset[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setPreset(key)}
                  className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition ${
                    preset === key
                      ? "bg-surface text-accent-primary shadow-xs"
                      : "text-text-secondary hover:text-text-primary"
                  }`}
                >
                  {WINDOW_PRESETS[key].label}
                </button>
              ))}
            </div>
            <p className="text-[11px] text-text-muted tabular-nums">
              Feature Store: {formatInteger(feature_store.district_daily_rows)} district-day rows ·{" "}
              {formatInteger(feature_store.state_daily_rows)} state-day rows ·{" "}
              {formatInteger(feature_store.national_daily_rows)} national rows
            </p>
          </div>
        </div>
      </section>

      {/* B. KPI Cards (6 verified metrics) */}
      <section aria-label="Platform key metrics" className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
        <KpiCard
          label="Raw Records"
          value={formatInteger(dataset.raw_records)}
          subtitle={`12 CSVs (${dataset.date_start} to ${dataset.date_end})`}
          icon={Database}
          tone="accent"
        />
        <KpiCard
          label="Cleaned Records"
          value={formatInteger(dataset.cleaned_records)}
          subtitle={`${formatInteger(dataset.duplicates_removed)} duplicates removed · ${formatInteger(dataset.quarantined_records)} quarantined`}
          icon={FileCheck2}
          tone="success"
        />
        <KpiCard
          label="States / UTs"
          value={formatInteger(dataset.states_uts)}
          subtitle={`${formatInteger(forecasting.eligible_states)} pooled states in ML forecasting`}
          icon={Map}
          tone="accent"
        />
        <KpiCard
          label="Districts"
          value={formatInteger(dataset.districts)}
          subtitle={`${formatInteger(forecasting.tier1_districts)} Tier-1 districts · ${formatInteger(feature_store.district_summary_rows)} summary rows`}
          icon={MapPin}
          tone="accent"
        />
        <KpiCard
          label="Operational Events"
          value={formatInteger(dataset.operational_events)}
          subtitle={`${dataset.reconciliation_checks_passed}/${dataset.reconciliation_checks_total} reconciliation checks passed`}
          icon={Activity}
          tone="success"
        />
        <KpiCard
          label="Forecast Eval Observations"
          value={formatInteger(forecasting.december_heldout_observations)}
          subtitle={`ML wins ${forecasting.ml_wins_count}/${forecasting.total_comparisons} matched Dec scopes`}
          icon={TrendingUp}
          tone="warning"
        />
      </section>

      {/* C. Architecture Visualization */}
      <ArchitectureFlow stages={overview.architecture_stages} />

      {/* National Trend + Reporting Regimes Charts */}
      <OverviewCharts
        dailySeries={overview.national_daily_series}
        coverageRegimes={overview.coverage_regimes}
      />

      {/* D. Forecasting Snapshot & E. Anomaly Detection Snapshot */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        {/* D. Forecasting Snapshot */}
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <TrendingUp className="h-4.5 w-4.5 text-accent-primary" />
                <h2 className="text-base font-semibold text-text-primary">
                  Forecasting Snapshot (Phase 5)
                </h2>
              </div>
              <p className="mt-0.5 text-xs text-text-secondary">
                Targets: {forecasting.targets.join(", ")} · Horizons:{" "}
                {forecasting.horizons.map((h) => `h=${h}`).join(", ")} ·{" "}
                {formatInteger(forecasting.december_heldout_observations)} Dec observations
              </p>
            </div>
            <span className="rounded-full bg-accent-soft/80 dark:bg-accent-soft/50 px-2.5 py-1 text-xs font-semibold text-accent-primary tabular-nums">
              ML beats baseline: {forecasting.ml_wins_count} / {forecasting.total_comparisons}
            </span>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-border-subtle text-text-muted">
                  <th className="py-2 pr-2 font-medium">Scope</th>
                  <th className="py-2 px-2 font-medium">Winning ML</th>
                  <th className="py-2 px-2 font-medium">Baseline</th>
                  <th className="py-2 px-2 font-medium text-right">ML WAPE</th>
                  <th className="py-2 pl-2 font-medium text-right">Delta (pp)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-subtle tabular-nums">
                {forecasting.comparisons.map((row) => (
                  <tr key={row.combination_key} className="hover:bg-elevated/60">
                    <td className="py-2 pr-2 font-medium text-text-primary">
                      {row.geography_level} · {row.target_name} · h={row.forecast_horizon}
                    </td>
                    <td className="py-2 px-2 font-mono text-[11px] text-text-secondary">
                      {row.ml_config_id}
                    </td>
                    <td className="py-2 px-2 text-text-secondary">{row.baseline_name}</td>
                    <td className="py-2 px-2 text-right font-medium text-text-primary">
                      {row.ml_test_wape.toFixed(2)}%
                    </td>
                    <td
                      className={`py-2 pl-2 text-right font-semibold ${
                        row.ml_beats_baseline ? "text-status-success" : "text-status-warning"
                      }`}
                    >
                      {row.wape_delta_pp > 0 ? `+${row.wape_delta_pp.toFixed(2)}` : row.wape_delta_pp.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="mt-3 text-[11px] text-text-muted">
            Decision policy status: <span className="font-mono">{forecasting.decision_policy_status}</span> ·
            Excluded targets: <span className="font-mono">{forecasting.excluded_from_ml.join(", ")}</span>
          </p>
        </section>

        {/* E. Anomaly Detection Snapshot */}
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm flex flex-col justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div className="flex items-center gap-2">
                  <ShieldAlert className="h-4.5 w-4.5 text-accent-primary" />
                  <h2 className="text-base font-semibold text-text-primary">
                    Anomaly Detection Snapshot (Phase 6)
                  </h2>
                </div>
                <p className="mt-0.5 text-xs text-text-secondary">
                  {anomaly_detection.statistical_detectors.length} statistical detectors +{" "}
                  Isolation Forest ({anomaly_detection.isolation_forest_levels.join(" & ")})
                </p>
              </div>
              <span className="rounded-full bg-emerald-500/15 px-2.5 py-1 text-xs font-semibold text-status-success">
                Calibration Locked ({anomaly_detection.no_refit_verified ? "No Dec Refit" : "Refit"})
              </span>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-lg border border-border-subtle bg-elevated/60 p-3">
                <p className="text-[11px] font-medium uppercase tracking-wider text-text-muted">
                  Statistical Detectors (4)
                </p>
                <ul className="mt-1.5 space-y-1 text-xs font-mono text-text-primary">
                  {anomaly_detection.statistical_detectors.map((det) => (
                    <li key={det}>• {det}</li>
                  ))}
                </ul>
              </div>
              <div className="rounded-lg border border-border-subtle bg-elevated/60 p-3">
                <p className="text-[11px] font-medium uppercase tracking-wider text-text-muted">
                  Locked Dec District H+C Alerts
                </p>
                <div className="mt-1.5 space-y-1 text-xs tabular-nums">
                  <div className="flex justify-between">
                    <span className="text-text-secondary">Biometric (`total_bio`):</span>
                    <span className="font-semibold text-text-primary">
                      {anomaly_detection.dec_district_bio_high_crit}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-text-secondary">Demographic (`total_demo`):</span>
                    <span className="font-semibold text-text-primary">
                      {anomaly_detection.dec_district_demo_high_crit}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-text-secondary">Enrolment (`20` Dec gap days):</span>
                    <span className="font-semibold text-text-primary">
                      {anomaly_detection.dec_district_enroll_high_crit}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            <div className="mt-3 rounded-lg border border-border-subtle bg-elevated/40 p-3 text-xs">
              <p className="font-medium text-text-primary">
                Synthetic Sensitivity Benchmark vs. Real-World Ground Truth
              </p>
              <p className="mt-1 text-text-secondary tabular-nums">
                District Isolation Forest (<span className="font-mono">{anomaly_detection.district_model_id}</span>):
                synthetic ROC-AUC = <strong>{anomaly_detection.district_iforest_synthetic_roc_auc}</strong>,
                PR-AUC = <strong>{anomaly_detection.district_iforest_synthetic_pr_auc}</strong>.
              </p>
              <p className="mt-1.5 text-status-warning font-medium">
                {anomaly_detection.synthetic_benchmark_distinction}
              </p>
            </div>
          </div>

          <p className="text-[11px] text-text-muted">
            Calibration: {anomaly_detection.calibration_window} · Validation:{" "}
            {anomaly_detection.validation_window} · Held-out: {anomaly_detection.heldout_window} ·
            Verified ground-truth labels: {String(anomaly_detection.ground_truth_labels_available)}
          </p>
        </section>
      </div>

      {/* F. Data and Governance */}
      <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-4.5 w-4.5 text-accent-primary" />
          <h2 className="text-base font-semibold text-text-primary">
            Data Coverage, Missingness Semantics &amp; Governance Limitations
          </h2>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="rounded-lg border border-border-subtle bg-elevated/40 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-text-muted">
              Data Coverage
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-text-secondary">
              {governance.data_coverage_summary}
            </p>
          </div>
          <div className="rounded-lg border border-border-subtle bg-elevated/40 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-text-muted">
              Missing-Data Handling
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-text-secondary">
              {governance.missing_data_handling}
            </p>
          </div>
          <div className="rounded-lg border border-border-subtle bg-elevated/40 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-text-muted">
              Research-Only Policy Status
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-text-secondary">
              {governance.research_only_policy_status}
            </p>
          </div>
        </div>

        <div className="mt-4 rounded-lg border border-border-subtle bg-elevated/25 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-text-muted">
            Verified Known Limitations
          </h3>
          <ul className="mt-2 grid grid-cols-1 gap-1.5 text-xs text-text-secondary md:grid-cols-2">
            {governance.known_limitations.map((item) => (
              <li key={item} className="flex items-start gap-2">
                <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-status-warning" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>
      </section>
    </div>
  );
};
