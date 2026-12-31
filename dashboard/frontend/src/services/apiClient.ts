import type {
  AnomalyAlertsResponse,
  AnomalyEvaluationResponse,
  AnomalyMetadataResponse,
  AnomalySeriesResponse,
  AnomalySummaryResponse,
  ApiErrorEnvelope,
  ForecastComparisonResponse,
  ForecastMetadataResponse,
  ForecastSeriesResponse,
  ForecastSummaryResponse,
  ForecastingEvaluationResponse,
  GeographyDistrictsResponse,
  GeographyStatesResponse,
  GeographySummaryResponse,
  HealthResponse,
  OverviewResponse,
  RobustnessEvaluationResponse,
  SystemInfoResponse,
} from "../types/api";

const RAW_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "http://127.0.0.1:8000";
export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, "");

export class DashboardApiClientError extends Error {
  readonly statusCode: number;
  readonly errorCode: string;
  readonly requestId?: string;

  constructor(message: string, statusCode: number, errorCode: string, requestId?: string) {
    super(message);
    this.name = "DashboardApiClientError";
    this.statusCode = statusCode;
    this.errorCode = errorCode;
    this.requestId = requestId;
  }
}

async function requestJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") {
      throw err;
    }
    throw new DashboardApiClientError(
      `Unable to reach FastAPI backend at ${API_BASE_URL}. Ensure the Phase 8.1/8.2 backend server is running.`,
      0,
      "NETWORK_UNREACHABLE"
    );
  }

  const contentType = response.headers.get("content-type") ?? "";
  const isJson = contentType.includes("application/json");
  const body = isJson ? await response.json() : null;

  if (!response.ok) {
    const errEnv = body as ApiErrorEnvelope | null;
    const msg =
      errEnv?.error?.message ??
      `Request failed with HTTP status ${response.status}.`;
    const code = errEnv?.error?.code ?? `HTTP_${response.status}`;
    throw new DashboardApiClientError(msg, response.status, code, errEnv?.request_id);
  }

  if (body === null) {
    throw new DashboardApiClientError(
      "Backend returned a non-JSON response.",
      response.status,
      "INVALID_RESPONSE_FORMAT"
    );
  }
  return body as T;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", signal);
}

export async function fetchOverview(
  params?: { startDate?: string; endDate?: string },
  signal?: AbortSignal
): Promise<OverviewResponse> {
  const query = new URLSearchParams();
  if (params?.startDate) {
    query.set("start_date", params.startDate);
  }
  if (params?.endDate) {
    query.set("end_date", params.endDate);
  }
  const suffix = query.toString() ? `?${query.toString()}` : "";
  return requestJson<OverviewResponse>(`/api/v1/overview${suffix}`, signal);
}

function buildQuery(params: Record<string, string | number | boolean | undefined | null>): string {
  const q = new URLSearchParams();
  Object.entries(params).forEach(([key, val]) => {
    if (val !== undefined && val !== null && val !== "") {
      q.set(key, String(val));
    }
  });
  const s = q.toString();
  return s ? `?${s}` : "";
}

export async function fetchSystemInfo(signal?: AbortSignal): Promise<SystemInfoResponse> {
  return requestJson<SystemInfoResponse>("/api/v1/system/info", signal);
}

export async function fetchForecastMetadata(signal?: AbortSignal): Promise<ForecastMetadataResponse> {
  return requestJson<ForecastMetadataResponse>("/api/v1/forecast/metadata", signal);
}

export async function fetchForecastSummary(
  params?: { split?: string; targetName?: string; forecastHorizon?: number; geographyLevel?: string },
  signal?: AbortSignal
): Promise<ForecastSummaryResponse> {
  const qs = buildQuery({
    split: params?.split,
    target_name: params?.targetName,
    forecast_horizon: params?.forecastHorizon,
    geography_level: params?.geographyLevel,
  });
  return requestJson<ForecastSummaryResponse>(`/api/v1/forecast/summary${qs}`, signal);
}

export async function fetchForecastSeries(
  params: {
    geographyLevel: string;
    geographyId: string;
    targetName: string;
    forecastHorizon: number;
    split?: string;
  },
  signal?: AbortSignal
): Promise<ForecastSeriesResponse> {
  const qs = buildQuery({
    geography_level: params.geographyLevel,
    geography_id: params.geographyId,
    target_name: params.targetName,
    forecast_horizon: params.forecastHorizon,
    split: params.split,
  });
  return requestJson<ForecastSeriesResponse>(`/api/v1/forecast/series${qs}`, signal);
}

export async function fetchForecastComparison(
  params?: {
    geographyLevel?: string;
    targetName?: string;
    forecastHorizon?: number;
    parentState?: string;
    search?: string;
    sortBy?: string;
    order?: string;
    limit?: number;
    offset?: number;
  },
  signal?: AbortSignal
): Promise<ForecastComparisonResponse> {
  const qs = buildQuery({
    geography_level: params?.geographyLevel,
    target_name: params?.targetName,
    forecast_horizon: params?.forecastHorizon,
    parent_state: params?.parentState,
    search: params?.search,
    sort_by: params?.sortBy,
    order: params?.order,
    limit: params?.limit,
    offset: params?.offset,
  });
  return requestJson<ForecastComparisonResponse>(`/api/v1/forecast/comparison${qs}`, signal);
}

export async function fetchAnomalyMetadata(signal?: AbortSignal): Promise<AnomalyMetadataResponse> {
  return requestJson<AnomalyMetadataResponse>("/api/v1/anomalies/metadata", signal);
}

export async function fetchAnomalySummary(
  params?: { period?: string; geographyLevel?: string; targetName?: string },
  signal?: AbortSignal
): Promise<AnomalySummaryResponse> {
  const qs = buildQuery({
    period: params?.period,
    geography_level: params?.geographyLevel,
    target_name: params?.targetName,
  });
  return requestJson<AnomalySummaryResponse>(`/api/v1/anomalies/summary${qs}`, signal);
}

export async function fetchAnomalyAlerts(
  params?: {
    sourceView?: string;
    period?: string;
    state?: string;
    district?: string;
    category?: string;
    minSeverity?: string;
    multiDistrictOnly?: boolean;
    limit?: number;
    offset?: number;
  },
  signal?: AbortSignal
): Promise<AnomalyAlertsResponse> {
  const qs = buildQuery({
    source_view: params?.sourceView,
    period: params?.period,
    state: params?.state,
    district: params?.district,
    category: params?.category,
    min_severity: params?.minSeverity,
    multi_district_only: params?.multiDistrictOnly,
    limit: params?.limit,
    offset: params?.offset,
  });
  return requestJson<AnomalyAlertsResponse>(`/api/v1/anomalies/alerts${qs}`, signal);
}

export async function fetchAnomalySeries(
  params: {
    geographyLevel: string;
    geographyId: string;
    targetName: string;
    startDate?: string;
    endDate?: string;
  },
  signal?: AbortSignal
): Promise<AnomalySeriesResponse> {
  const qs = buildQuery({
    geography_level: params.geographyLevel,
    geography_id: params.geographyId,
    target_name: params.targetName,
    start_date: params.startDate,
    end_date: params.endDate,
  });
  return requestJson<AnomalySeriesResponse>(`/api/v1/anomalies/series${qs}`, signal);
}

export async function fetchGeographySummary(signal?: AbortSignal): Promise<GeographySummaryResponse> {
  return requestJson<GeographySummaryResponse>("/api/v1/geography/summary", signal);
}

export async function fetchGeographyStates(
  params?: {
    category?: string;
    startDate?: string;
    endDate?: string;
    sortBy?: string;
    order?: string;
    limit?: number;
    offset?: number;
  },
  signal?: AbortSignal
): Promise<GeographyStatesResponse> {
  const qs = buildQuery({
    category: params?.category,
    start_date: params?.startDate,
    end_date: params?.endDate,
    sort_by: params?.sortBy,
    order: params?.order,
    limit: params?.limit,
    offset: params?.offset,
  });
  return requestJson<GeographyStatesResponse>(`/api/v1/geography/states${qs}`, signal);
}

export async function fetchGeographyDistricts(
  params?: {
    state?: string;
    cohortTier?: string;
    category?: string;
    search?: string;
    startDate?: string;
    endDate?: string;
    sortBy?: string;
    order?: string;
    limit?: number;
    offset?: number;
  },
  signal?: AbortSignal
): Promise<GeographyDistrictsResponse> {
  const qs = buildQuery({
    state: params?.state,
    cohort_tier: params?.cohortTier,
    category: params?.category,
    search: params?.search,
    start_date: params?.startDate,
    end_date: params?.endDate,
    sort_by: params?.sortBy,
    order: params?.order,
    limit: params?.limit,
    offset: params?.offset,
  });
  return requestJson<GeographyDistrictsResponse>(`/api/v1/geography/districts${qs}`, signal);
}

export async function fetchForecastingEvaluation(
  signal?: AbortSignal
): Promise<ForecastingEvaluationResponse> {
  return requestJson<ForecastingEvaluationResponse>("/api/v1/evaluation/forecasting", signal);
}

export async function fetchAnomalyEvaluation(
  signal?: AbortSignal
): Promise<AnomalyEvaluationResponse> {
  return requestJson<AnomalyEvaluationResponse>("/api/v1/evaluation/anomaly-detection", signal);
}

export async function fetchRobustnessEvaluation(
  signal?: AbortSignal
): Promise<RobustnessEvaluationResponse> {
  return requestJson<RobustnessEvaluationResponse>("/api/v1/evaluation/robustness", signal);
}
