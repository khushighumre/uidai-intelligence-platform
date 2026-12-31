import React from "react";
import { AlertTriangle, Inbox, RefreshCw } from "lucide-react";

export const LoadingSkeleton: React.FC = () => (
  <div className="space-y-6 animate-pulse" aria-busy="true" aria-label="Loading dashboard overview">
    <div className="h-32 rounded-xl border border-border-subtle bg-surface" />
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
      {Array.from({ length: 6 }).map((_, idx) => (
        <div key={idx} className="h-28 rounded-xl border border-border-subtle bg-surface" />
      ))}
    </div>
    <div className="h-64 rounded-xl border border-border-subtle bg-surface" />
  </div>
);

interface ErrorStateProps {
  title?: string;
  message: string;
  errorCode?: string;
  onRetry?: () => void;
}

export const ErrorState: React.FC<ErrorStateProps> = ({
  title = "Unable to load dashboard telemetry",
  message,
  errorCode,
  onRetry,
}) => (
  <div
    role="alert"
    className="rounded-xl border border-status-danger/40 bg-surface p-6 shadow-sm"
  >
    <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
      <div className="flex items-start gap-3">
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-red-500/15 text-status-danger">
          <AlertTriangle className="h-5 w-5" />
        </div>
        <div>
          <h3 className="text-base font-semibold text-text-primary">{title}</h3>
          <p className="mt-1 text-sm text-text-secondary">{message}</p>
          {errorCode ? (
            <p className="mt-1.5 font-mono text-xs text-text-muted">
              Error code: {errorCode}
            </p>
          ) : null}
        </div>
      </div>
      {onRetry ? (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-2 self-start rounded-lg bg-accent-primary px-4 py-2 text-sm font-medium text-white transition hover:bg-accent-hover"
        >
          <RefreshCw className="h-4 w-4" />
          Retry
        </button>
      ) : null}
    </div>
  </div>
);

export const EmptyState: React.FC<{ title: string; message: string }> = ({
  title,
  message,
}) => (
  <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-border-strong bg-surface p-8 text-center">
    <Inbox className="h-8 w-8 text-text-muted" />
    <h4 className="mt-2 text-sm font-semibold text-text-primary">{title}</h4>
    <p className="mt-1 max-w-md text-xs text-text-secondary">{message}</p>
  </div>
);
