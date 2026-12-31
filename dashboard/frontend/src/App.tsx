import React, { Suspense, lazy } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/layout/AppShell";
import { LoadingSkeleton } from "./components/ui/StateFeedback";
import { ThemeProvider } from "./context/ThemeContext";

const OverviewPage = lazy(() =>
  import("./pages/OverviewPage").then((m) => ({ default: m.OverviewPage }))
);
const ForecastingPage = lazy(() =>
  import("./pages/ForecastingPage").then((m) => ({ default: m.ForecastingPage }))
);
const AnomaliesPage = lazy(() =>
  import("./pages/AnomaliesPage").then((m) => ({ default: m.AnomaliesPage }))
);
const GeographyPage = lazy(() =>
  import("./pages/GeographyPage").then((m) => ({ default: m.GeographyPage }))
);
const EvaluationPage = lazy(() =>
  import("./pages/EvaluationPage").then((m) => ({ default: m.EvaluationPage }))
);
const AboutPage = lazy(() =>
  import("./pages/AboutPage").then((m) => ({ default: m.AboutPage }))
);

export const App: React.FC = () => {
  return (
    <ThemeProvider>
      <BrowserRouter>
        <Suspense fallback={<LoadingSkeleton />}>
          <Routes>
            <Route element={<AppShell />}>
              <Route path="/" element={<OverviewPage />} />
              <Route path="/forecasting" element={<ForecastingPage />} />
              <Route path="/anomalies" element={<AnomaliesPage />} />
              <Route path="/geography" element={<GeographyPage />} />
              <Route path="/evaluation" element={<EvaluationPage />} />
              <Route path="/about" element={<AboutPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </Suspense>
      </BrowserRouter>
    </ThemeProvider>
  );
};

export default App;
