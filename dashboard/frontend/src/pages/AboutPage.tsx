import React, { useEffect, useState } from "react";
import { BookOpen, Cpu, Database, FileCheck, Lock, ShieldAlert, Terminal } from "lucide-react";
import { ErrorState, LoadingSkeleton } from "../components/ui/StateFeedback";
import { DashboardApiClientError, fetchSystemInfo } from "../services/apiClient";
import type { SystemInfoResponse } from "../types/api";
import { formatInteger } from "../utils/formatters";

export const AboutPage: React.FC = () => {
  const [sysInfo, setSysInfo] = useState<SystemInfoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchSystemInfo(controller.signal)
      .then(setSysInfo)
      .catch((err) => {
        if ((err as Error)?.name !== "AbortError") {
          setError(
            err instanceof DashboardApiClientError ? err.message : "Failed to load system metadata."
          );
        }
      });
    return () => controller.abort();
  }, []);

  if (error) {
    return <ErrorState message={error} />;
  }
  if (!sysInfo) {
    return <LoadingSkeleton />;
  }

  return (
    <div className="space-y-6">
      {/* Project Objective & Non-Affiliation */}
      <section className="rounded-xl border border-border-subtle bg-surface p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold text-text-primary">
              About the UIDAI Intelligence Platform
            </h2>
            <p className="mt-1.5 max-w-4xl text-sm leading-relaxed text-text-secondary">
              An independent, research-grade data engineering, leakage-safe demand forecasting,
              fail-closed decision routing, and causal multi-pillar anomaly detection system built
              over aggregated Aadhaar biometric update, demographic update, and new enrolment
              records (March–December 2025).
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-status-warning/40 bg-amber-500/10 px-3 py-1 text-xs font-semibold text-status-warning">
            <Lock className="h-3.5 w-3.5" />
            Research-Only · Not Affiliated with UIDAI
          </span>
        </div>

        <div className="mt-4 rounded-lg border border-border-subtle bg-elevated/50 p-3.5 text-xs text-text-primary">
          <strong>Governance Notice:</strong> {sysInfo.governance.data_caveat}
        </div>
      </section>

      {/* Architecture Cards */}
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
          <div className="flex items-center gap-2 text-accent-primary mb-2">
            <Database className="h-4.5 w-4.5" />
            <h3 className="text-sm font-semibold text-text-primary">Data Engineering (Phases 1–3)</h3>
          </div>
          <p className="text-xs leading-relaxed text-text-secondary">
            Chunked PyArrow ingestion audited 12 CSVs (4,938,837 raw rows), dropped 591,454 exact
            duplicates, quarantined 89 malformed geographies, standardized 36 States/UTs &amp; 807
            districts, and reconciled 110,189,952 operational events (21/21 checks) while preserving
            missing source days strictly as NULL/NaN.
          </p>
        </div>

        <div className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
          <div className="flex items-center gap-2 text-accent-primary mb-2">
            <Cpu className="h-4.5 w-4.5" />
            <h3 className="text-sm font-semibold text-text-primary">Forecasting &amp; Decision Layer (Phase 5)</h3>
          </div>
          <p className="text-xs leading-relaxed text-text-secondary">
            Evaluates 5 statistical baselines and pooled RF / XGBoost / HistGBR ensembles across
            26 strictly causal origin features with h=7 December target purging (9,552 rows). Phase 5.5
            YAML routing combines hybrid candidate selection, SHA-256 verification, and 16 abstention
            gates (production_active = false).
          </p>
        </div>

        <div className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
          <div className="flex items-center gap-2 text-accent-primary mb-2">
            <ShieldAlert className="h-4.5 w-4.5" />
            <h3 className="text-sm font-semibold text-text-primary">Causal Anomaly Detection (Phase 6)</h3>
          </div>
          <p className="text-xs leading-relaxed text-text-secondary">
            Runs 4 strictly backward-looking statistical detectors paired with grain-separated District
            and State Isolation Forests. Pre-December empirical CDFs (Sep 1–Nov 9) fuse 3 pillars into
            5 deterministic severity tiers enforcing anti-single-detector CRITICAL protection.
          </p>
        </div>
      </section>

      {/* Stack, Methodology & Reproducibility */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm space-y-3">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4.5 w-4.5 text-accent-primary" />
            <h3 className="text-base font-semibold text-text-primary">
              Technology Stack &amp; Research Limitations
            </h3>
          </div>
          <ul className="space-y-1.5 text-xs text-text-secondary">
            <li>• <strong>Data &amp; ML Core:</strong> Python 3.13, Pandas, PyArrow, NumPy, SciPy, scikit-learn 1.8, XGBoost 3.2, Joblib, PyYAML.</li>
            <li>• <strong>Dashboard API &amp; UI:</strong> FastAPI, Pydantic v2, React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React.</li>
            <li>• <strong>Limitation 1 (Zero Incident Labels):</strong> No ground-truth fraud or incident labels exist; synthetic benchmarks measure perturbation sensitivity only.</li>
            <li>• <strong>Limitation 2 (No External Telemetry):</strong> Raw feeds omit ETL outage logs (e.g., Dec 21–24 partial biometric contraction) and population denominators.</li>
            <li>• <strong>Limitation 3 (Missing GeoJSON):</strong> Zero local verified polygons match the modern 36 States / 807 Districts schema without external 2011 Census mismatches.</li>
          </ul>
        </section>

        <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm space-y-3">
          <div className="flex items-center gap-2">
            <Terminal className="h-4.5 w-4.5 text-accent-primary" />
            <h3 className="text-base font-semibold text-text-primary">
              Reproducibility &amp; Approved Read-Only Artifact Roots
            </h3>
          </div>
          <p className="text-xs text-text-secondary">
            Approved read-only roots served by the FastAPI registry:{" "}
            <span className="font-mono text-text-primary">
              {sysInfo.approved_relative_roots.join(", ")}
            </span>
          </p>
          <div className="rounded-lg border border-border-subtle bg-elevated/60 p-3 font-mono text-[11px] text-text-primary space-y-1">
            <div>python -m pytest tests/ -v</div>
            <div>python -m pytest dashboard/backend/tests/ -v</div>
            <div>cd dashboard/frontend &amp;&amp; npm run build</div>
          </div>
        </section>
      </div>

      {/* Live Artifact Registry Check */}
      <section className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <FileCheck className="h-4.5 w-4.5 text-status-success" />
            <h3 className="text-base font-semibold text-text-primary">
              Live Read-Only Artifact Registry ({sysInfo.artifacts_available} / {sysInfo.artifacts_total} Available)
            </h3>
          </div>
          <span className="text-xs text-text-muted font-mono">
            API v{sysInfo.api_version} ({sysInfo.environment})
          </span>
        </div>

        <div className="overflow-x-auto max-h-96 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-border-subtle text-text-muted sticky top-0 bg-surface">
                <th className="py-2 pr-2 font-medium">Artifact ID</th>
                <th className="py-2 px-2 font-medium">Relative Path</th>
                <th className="py-2 px-2 font-medium">Category</th>
                <th className="py-2 px-2 font-medium text-right">Size (KB)</th>
                <th className="py-2 px-2 font-medium">SHA-256 Prefix</th>
                <th className="py-2 pl-2 font-medium">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border-subtle tabular-nums">
              {sysInfo.artifacts_checked.map((art) => (
                <tr key={art.artifact_id} className="hover:bg-elevated/60">
                  <td className="py-1.5 pr-2 font-mono text-[11px] text-text-primary">{art.artifact_id}</td>
                  <td className="py-1.5 px-2 font-mono text-[11px] text-text-secondary">{art.relative_path}</td>
                  <td className="py-1.5 px-2">{art.category}</td>
                  <td className="py-1.5 px-2 text-right">
                    {art.size_bytes !== null ? formatInteger(art.size_bytes / 1024) : "—"}
                  </td>
                  <td className="py-1.5 px-2 font-mono text-[11px] text-text-muted">
                    {art.sha256_prefix ?? "—"}
                  </td>
                  <td className="py-1.5 pl-2">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        art.exists
                          ? "bg-emerald-500/15 text-status-success"
                          : "bg-red-500/15 text-status-danger"
                      }`}
                    >
                      {art.exists ? "Verified" : "Missing"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
