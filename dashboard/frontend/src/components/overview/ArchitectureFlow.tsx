import React from "react";
import { ArrowRight, Layers } from "lucide-react";
import type { ArchitectureStageItem } from "../../types/api";

interface ArchitectureFlowProps {
  stages: ArchitectureStageItem[];
}

export const ArchitectureFlow: React.FC<ArchitectureFlowProps> = ({ stages }) => {
  return (
    <section
      aria-labelledby="architecture-heading"
      className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm"
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Layers className="h-4.5 w-4.5 text-accent-primary" />
          <h2 id="architecture-heading" className="text-base font-semibold text-text-primary">
            End-to-End Platform Architecture
          </h2>
        </div>
        <span className="text-xs text-text-muted">
          Phases 1–6.8 strictly decoupled &amp; read-only
        </span>
      </div>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-5">
        {stages.map((stage, idx) => (
          <div key={stage.id} className="relative flex items-stretch gap-2">
            <div className="flex-1 rounded-lg border border-border-subtle bg-elevated/60 p-3.5 transition hover:border-accent-primary/50">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-accent-primary text-xs font-bold text-white">
                  {stage.stage_order}
                </span>
                <span className="rounded bg-surface px-2 py-0.5 text-[11px] font-medium text-accent-primary border border-border-subtle">
                  {stage.metric_badge}
                </span>
              </div>
              <h3 className="mt-2.5 text-sm font-semibold text-text-primary">
                {stage.title}
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-text-secondary">
                {stage.subtitle}
              </p>
            </div>
            {idx < stages.length - 1 ? (
              <div className="hidden lg:flex items-center justify-center text-text-muted">
                <ArrowRight className="h-4 w-4 shrink-0" aria-hidden="true" />
              </div>
            ) : null}
          </div>
        ))}
      </div>
    </section>
  );
};
