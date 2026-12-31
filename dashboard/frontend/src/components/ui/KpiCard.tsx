import React from "react";
import type { LucideIcon } from "lucide-react";

interface KpiCardProps {
  label: string;
  value: string;
  subtitle: string;
  icon: LucideIcon;
  tone?: "accent" | "success" | "warning" | "neutral";
}

const TONE_ICON_STYLES: Record<NonNullable<KpiCardProps["tone"]>, string> = {
  accent: "bg-accent-soft/80 dark:bg-accent-soft/40 text-accent-primary",
  success: "bg-emerald-500/15 text-status-success",
  warning: "bg-amber-500/15 text-status-warning",
  neutral: "bg-elevated text-text-secondary",
};

export const KpiCard: React.FC<KpiCardProps> = ({
  label,
  value,
  subtitle,
  icon: Icon,
  tone = "accent",
}) => {
  return (
    <div className="rounded-xl border border-border-subtle bg-surface p-4 shadow-sm transition-colors duration-200 hover:border-border-strong">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-xs font-medium uppercase tracking-wider text-text-muted">
            {label}
          </p>
          <p className="mt-1.5 truncate text-2xl font-bold tracking-tight text-text-primary tabular-nums">
            {value}
          </p>
          <p className="mt-1 text-xs text-text-secondary">{subtitle}</p>
        </div>
        <div
          className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg ${TONE_ICON_STYLES[tone]}`}
        >
          <Icon className="h-5 w-5" aria-hidden="true" />
        </div>
      </div>
    </div>
  );
};
