import React, { createContext, useContext, useEffect, useMemo, useState } from "react";
import type { ResolvedTheme, ThemeMode } from "../types/api";

const STORAGE_KEY = "uidai_theme_preference";

interface ThemeContextValue {
  mode: ThemeMode;
  resolvedTheme: ResolvedTheme;
  setMode: (mode: ThemeMode) => void;
  toggleTheme: () => void;
  chartPalette: {
    biometric: string;
    demographic: string;
    enrolment: string;
    actual: string;
    mlForecast: string;
    baselineForecast: string;
    grid: string;
    axisTick: string;
    tooltipBg: string;
    tooltipBorder: string;
    tooltipText: string;
  };
}

const ThemeContext = createContext<ThemeContextValue | undefined>(undefined);

function getSystemTheme(): ResolvedTheme {
  if (typeof window === "undefined" || !window.matchMedia) {
    return "light";
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function readStoredMode(): ThemeMode {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw === "light" || raw === "dark" || raw === "system") {
      return raw;
    }
  } catch {
    // ignore storage access issues
  }
  return "system";
}

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [mode, setModeState] = useState<ThemeMode>(readStoredMode);
  const [systemTheme, setSystemTheme] = useState<ResolvedTheme>(getSystemTheme);

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) {
      return;
    }
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const listener = (e: MediaQueryListEvent) => {
      setSystemTheme(e.matches ? "dark" : "light");
    };
    mq.addEventListener("change", listener);
    return () => mq.removeEventListener("change", listener);
  }, []);

  const resolvedTheme: ResolvedTheme = mode === "system" ? systemTheme : mode;

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("dark", resolvedTheme === "dark");
    root.setAttribute("data-theme", resolvedTheme);
  }, [resolvedTheme]);

  const setMode = (nextMode: ThemeMode) => {
    setModeState(nextMode);
    try {
      localStorage.setItem(STORAGE_KEY, nextMode);
    } catch {
      // ignore storage quota errors
    }
  };

  const toggleTheme = () => {
    const next: ThemeMode = resolvedTheme === "dark" ? "light" : "dark";
    setMode(next);
  };

  const chartPalette = useMemo(
    () =>
      resolvedTheme === "dark"
        ? {
            biometric: "#60A5FA",
            demographic: "#2DD4BF",
            enrolment: "#A78BFA",
            actual: "#F8FAFC",
            mlForecast: "#38BDF8",
            baselineForecast: "#FBBF24",
            grid: "#1F2937",
            axisTick: "#94A3B8",
            tooltipBg: "#1E293B",
            tooltipBorder: "#334155",
            tooltipText: "#F8FAFC",
          }
        : {
            biometric: "#2563EB",
            demographic: "#0D9488",
            enrolment: "#7C3AED",
            actual: "#0F172A",
            mlForecast: "#2563EB",
            baselineForecast: "#D97706",
            grid: "#E2E8F0",
            axisTick: "#475569",
            tooltipBg: "#FFFFFF",
            tooltipBorder: "#CBD5E1",
            tooltipText: "#0F172A",
          },
    [resolvedTheme]
  );

  const value = useMemo(
    () => ({
      mode,
      resolvedTheme,
      setMode,
      toggleTheme,
      chartPalette,
    }),
    [mode, resolvedTheme, chartPalette]
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
};

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used inside ThemeProvider");
  }
  return ctx;
}
