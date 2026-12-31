import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useTheme } from "../../context/ThemeContext";
import type { MonthlyCoveragePoint, NationalDailyPoint } from "../../types/api";
import { formatCompact, formatInteger } from "../../utils/formatters";
import { EmptyState } from "../ui/StateFeedback";

interface OverviewChartsProps {
  dailySeries: NationalDailyPoint[];
  coverageRegimes: MonthlyCoveragePoint[];
}

export const OverviewCharts: React.FC<OverviewChartsProps> = ({
  dailySeries,
  coverageRegimes,
}) => {
  const { chartPalette } = useTheme();

  if (dailySeries.length === 0 && coverageRegimes.length === 0) {
    return (
      <EmptyState
        title="No operational series in selected date range"
        message="Adjust the date filter window to inspect national activity and reporting coverage."
      />
    );
  }

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
      {/* National Daily Activity Trend */}
      <div className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm xl:col-span-7">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-text-primary">
              National Operational Volume Trajectory
            </h3>
            <p className="text-xs text-text-secondary">
              Missing source dates remain null (gaps preserve true non-reporting periods)
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs">
            <span className="inline-flex items-center gap-1.5 text-text-secondary">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: chartPalette.biometric }} />
              Biometric
            </span>
            <span className="inline-flex items-center gap-1.5 text-text-secondary">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: chartPalette.demographic }} />
              Demographic
            </span>
            <span className="inline-flex items-center gap-1.5 text-text-secondary">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: chartPalette.enrolment }} />
              Enrolment
            </span>
          </div>
        </div>

        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={dailySeries} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
              <CartesianGrid stroke={chartPalette.grid} strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="date"
                tick={{ fill: chartPalette.axisTick, fontSize: 11 }}
                tickFormatter={(val: string) => val.slice(5)}
                minTickGap={24}
              />
              <YAxis
                tick={{ fill: chartPalette.axisTick, fontSize: 11 }}
                tickFormatter={(val: number) => formatCompact(val)}
                width={56}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: chartPalette.tooltipBg,
                  borderColor: chartPalette.tooltipBorder,
                  color: chartPalette.tooltipText,
                  borderRadius: "0.5rem",
                  fontSize: "12px",
                }}
                formatter={(value: unknown, name: string) => [
                  formatInteger(typeof value === "number" ? value : null),
                  name,
                ]}
              />
              <Line
                type="monotone"
                dataKey="total_bio"
                name="Biometric"
                stroke={chartPalette.biometric}
                strokeWidth={2}
                dot={false}
                connectNulls={false}
              />
              <Line
                type="monotone"
                dataKey="total_demo"
                name="Demographic"
                stroke={chartPalette.demographic}
                strokeWidth={2}
                dot={false}
                connectNulls={false}
              />
              <Line
                type="monotone"
                dataKey="total_enroll"
                name="Enrolment"
                stroke={chartPalette.enrolment}
                strokeWidth={1.75}
                strokeDasharray="4 3"
                dot={false}
                connectNulls={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Monthly Reporting Coverage Regimes */}
      <div className="rounded-xl border border-border-subtle bg-surface p-5 shadow-sm xl:col-span-5">
        <div className="mb-3">
          <h3 className="text-sm font-semibold text-text-primary">
            Monthly Reporting Coverage Regimes
          </h3>
          <p className="text-xs text-text-secondary">
            Sparse Mar–Jul snapshots, Aug outage (0%), and dense Sep–Dec cadence
          </p>
        </div>

        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={coverageRegimes} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
              <CartesianGrid stroke={chartPalette.grid} strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="year_month"
                tick={{ fill: chartPalette.axisTick, fontSize: 11 }}
                tickFormatter={(val: string) => val.slice(2)}
              />
              <YAxis
                domain={[0, 100]}
                tick={{ fill: chartPalette.axisTick, fontSize: 11 }}
                tickFormatter={(val: number) => `${val}%`}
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
                formatter={(value: unknown) => [
                  typeof value === "number" ? `${value.toFixed(1)}%` : "N/A",
                  "Calendar Coverage",
                ]}
              />
              <Bar
                dataKey="reporting_coverage_pct"
                name="Coverage %"
                fill={chartPalette.biometric}
                radius={[4, 4, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
