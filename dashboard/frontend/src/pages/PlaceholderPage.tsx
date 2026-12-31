import React from "react";
import { CalendarClock, ArrowLeft } from "lucide-react";
import { Link } from "react-router-dom";

interface PlaceholderPageProps {
  title: string;
  subtitle: string;
  plannedEndpoints: string[];
  plannedFeatures: string[];
}

export const PlaceholderPage: React.FC<PlaceholderPageProps> = ({
  title,
  subtitle,
  plannedEndpoints,
  plannedFeatures,
}) => {
  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="rounded-xl border border-border-subtle bg-surface p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-accent-soft/80 dark:bg-accent-soft/50 px-3 py-1 text-xs font-semibold text-accent-primary">
            <CalendarClock className="h-3.5 w-3.5" />
            Scheduled for Phase 8.3
          </span>
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-accent-primary hover:text-accent-hover"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Return to Overview
          </Link>
        </div>

        <h2 className="mt-4 text-2xl font-bold tracking-tight text-text-primary">
          {title}
        </h2>
        <p className="mt-2 text-sm text-text-secondary">{subtitle}</p>

        <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="rounded-lg border border-border-subtle bg-elevated/50 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-text-muted">
              Contracted Backend Endpoints (Phase 8.1)
            </h3>
            <ul className="mt-2 space-y-1.5 font-mono text-xs text-text-primary">
              {plannedEndpoints.map((ep) => (
                <li key={ep}>• {ep}</li>
              ))}
            </ul>
          </div>
          <div className="rounded-lg border border-border-subtle bg-elevated/50 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-text-muted">
              Planned Interactive Views
            </h3>
            <ul className="mt-2 space-y-1.5 text-xs text-text-secondary">
              {plannedFeatures.map((feat) => (
                <li key={feat}>• {feat}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};
