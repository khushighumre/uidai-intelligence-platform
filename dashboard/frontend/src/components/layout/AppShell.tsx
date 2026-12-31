import React, { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Activity,
  Award,
  ChevronLeft,
  ChevronRight,
  Info,
  LayoutDashboard,
  MapPin,
  Menu,
  Monitor,
  Moon,
  ShieldAlert,
  Sun,
  TrendingUp,
  X,
} from "lucide-react";
import { useTheme } from "../../context/ThemeContext";
import { fetchHealth } from "../../services/apiClient";
import type { HealthResponse } from "../../types/api";

interface NavItem {
  to: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  badge?: string;
}

const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/forecasting", label: "Forecasting", icon: TrendingUp },
  { to: "/anomalies", label: "Anomaly Detection", icon: ShieldAlert },
  { to: "/geography", label: "Geographic Intelligence", icon: MapPin },
  { to: "/evaluation", label: "Model Evaluation", icon: Award },
  { to: "/about", label: "About the Project", icon: Info },
];

export const AppShell: React.FC = () => {
  const { mode, resolvedTheme, setMode, toggleTheme } = useTheme();
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((res) => {
        setHealth(res);
        setHealthError(false);
      })
      .catch((err) => {
        if ((err as Error)?.name !== "AbortError") {
          setHealthError(true);
        }
      });
    return () => controller.abort();
  }, []);

  const renderNavLinks = (collapsed: boolean, onNavigate?: () => void) => (
    <nav className="flex-1 space-y-1 px-2.5 py-4" aria-label="Main navigation">
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        return (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.to === "/"}
            onClick={onNavigate}
            className={({ isActive }) =>
              `group flex items-center justify-between rounded-lg px-3 py-2.5 text-sm font-medium transition-colors duration-150 ${
                isActive
                  ? "bg-accent-soft/80 dark:bg-accent-soft/50 text-accent-primary"
                  : "text-text-secondary hover:bg-elevated hover:text-text-primary"
              }`
            }
            title={collapsed ? item.label : undefined}
          >
            <span className="flex items-center gap-3 min-w-0">
              <Icon className="h-4.5 w-4.5 shrink-0" />
              {!collapsed ? <span className="truncate">{item.label}</span> : null}
            </span>
            {!collapsed && item.badge ? (
              <span className="ml-2 rounded bg-elevated px-1.5 py-0.5 text-[10px] font-semibold text-text-muted">
                {item.badge}
              </span>
            ) : null}
          </NavLink>
        );
      })}
    </nav>
  );

  return (
    <div className="flex min-h-screen bg-canvas text-text-primary transition-colors duration-200">
      {/* Desktop Persistent Sidebar */}
      <aside
        className={`hidden md:flex md:flex-col md:sticky md:top-0 md:h-screen border-r border-border-subtle bg-sidebar transition-all duration-200 ${
          sidebarCollapsed ? "w-[72px]" : "w-64"
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-border-subtle px-4">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-accent-primary text-white shadow-sm">
              <Activity className="h-5 w-5" />
            </div>
            {!sidebarCollapsed ? (
              <div className="min-w-0">
                <p className="truncate text-sm font-bold tracking-tight text-text-primary">
                  UIDAI Intel
                </p>
                <p className="truncate text-[11px] text-text-muted">
                  Analytics Platform
                </p>
              </div>
            ) : null}
          </div>
          <button
            type="button"
            onClick={() => setSidebarCollapsed((c) => !c)}
            className="rounded-md p-1.5 text-text-muted hover:bg-elevated hover:text-text-primary"
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {sidebarCollapsed ? (
              <ChevronRight className="h-4 w-4" />
            ) : (
              <ChevronLeft className="h-4 w-4" />
            )}
          </button>
        </div>

        {renderNavLinks(sidebarCollapsed)}

        {!sidebarCollapsed ? (
          <div className="border-t border-border-subtle p-3.5 text-xs text-text-muted">
            <div className="flex items-center justify-between">
              <span>Policy Mode</span>
              <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-status-warning">
                Research-Only
              </span>
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-text-muted">
              Not affiliated with UIDAI. Read-only access over Phases 1–6.8 artifacts.
            </p>
          </div>
        ) : null}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen ? (
        <div className="fixed inset-0 z-50 flex md:hidden" role="dialog" aria-modal="true">
          <div
            className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 flex w-72 max-w-[85vw] flex-col bg-sidebar border-r border-border-subtle">
            <div className="flex h-16 items-center justify-between border-b border-border-subtle px-4">
              <div className="flex items-center gap-2.5">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent-primary text-white">
                  <Activity className="h-4 w-4" />
                </div>
                <span className="text-sm font-bold text-text-primary">
                  UIDAI Intelligence Platform
                </span>
              </div>
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                className="rounded-md p-1.5 text-text-muted hover:bg-elevated"
                aria-label="Close navigation menu"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            {renderNavLinks(false, () => setMobileOpen(false))}
          </aside>
        </div>
      ) : null}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-4 border-b border-border-subtle bg-surface/90 px-4 backdrop-blur-md sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-border-subtle p-2 text-text-secondary hover:bg-elevated md:hidden"
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              <h1 className="truncate text-sm font-semibold text-text-primary sm:text-base">
                UIDAI Intelligence Platform
              </h1>
              <p className="hidden truncate text-xs text-text-muted sm:block">
                Operational Analytics, Forecasting &amp; Causal Anomaly Monitoring (Mar–Dec 2025)
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            {/* Live Backend Status Pill */}
            <div
              className={`hidden sm:inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${
                healthError
                  ? "border-status-danger/40 bg-red-500/10 text-status-danger"
                  : health?.status === "ok"
                  ? "border-status-success/40 bg-emerald-500/10 text-status-success"
                  : "border-status-warning/40 bg-amber-500/10 text-status-warning"
              }`}
              title={
                health
                  ? `Backend v${health.version} (${health.approved_directories_accessible}/${health.approved_directories_total} artifact dirs)`
                  : "Checking FastAPI backend status"
              }
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  healthError
                    ? "bg-status-danger"
                    : health?.status === "ok"
                    ? "bg-status-success"
                    : "bg-status-warning"
                }`}
              />
              <span>
                {healthError
                  ? "API Offline"
                  : health?.status === "ok"
                  ? "API Read-Only OK"
                  : health
                  ? "API Degraded"
                  : "Checking API..."}
              </span>
            </div>

            {/* Theme Controls: Quick Toggle + System Sync Option */}
            <div className="flex items-center rounded-lg border border-border-subtle bg-elevated p-0.5">
              <button
                type="button"
                onClick={toggleTheme}
                className="inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium text-text-primary hover:bg-surface transition-colors"
                aria-label={`Switch to ${resolvedTheme === "dark" ? "light" : "dark"} mode`}
                data-testid="theme-toggle-button"
              >
                {resolvedTheme === "dark" ? (
                  <>
                    <Sun className="h-3.5 w-3.5 text-amber-400" />
                    <span className="hidden sm:inline">Light</span>
                  </>
                ) : (
                  <>
                    <Moon className="h-3.5 w-3.5 text-accent-primary" />
                    <span className="hidden sm:inline">Dark</span>
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => setMode("system")}
                className={`rounded-md p-1.5 text-xs transition-colors ${
                  mode === "system"
                    ? "bg-surface text-accent-primary shadow-xs"
                    : "text-text-muted hover:text-text-primary"
                }`}
                title="Follow OS system theme preference"
                aria-label="Follow OS system theme"
                data-testid="theme-system-button"
              >
                <Monitor className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 sm:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
};
