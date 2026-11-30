import type {
  AutomatonResponse,
  BenchmarkReport,
  CompareResponse,
  DiagnoseResponse,
  DifferentialResponse,
  EnvironmentResponse,
  ReportSummary,
  ResearchDoc,
  SegmentResponse,
} from './types';

export class ApiError extends Error {
  errorType?: string;
  status: number;

  constructor(message: string, status: number, errorType?: string) {
    super(message);
    this.status = status;
    this.errorType = errorType;
  }
}

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(options?.headers ?? {}) },
    ...options,
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    let errType: string | undefined;
    try {
      const data = await res.json();
      if (typeof data?.detail === 'string') {
        msg = data.detail;
      } else if (data?.detail?.message) {
        msg = data.detail.message;
        errType = data.detail.error_type;
      }
    } catch {
      // keep default message
    }
    throw new ApiError(msg, res.status, errType);
  }
  return (await res.json()) as T;
}

export const api = {
  getEnvironment: () => requestJson<EnvironmentResponse>('/api/environment'),

  segment: (payload: {
    text: string;
    mode: string;
    script_profile: string;
    backend: string;
    chunk_size?: number;
    block_size?: number;
    allow_fallback?: boolean;
    strict_utf8?: boolean;
  }) =>
    requestJson<SegmentResponse>('/api/segment', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  compare: (payload: { text: string; script_profile: string }) =>
    requestJson<CompareResponse>('/api/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getAutomaton: (mode: string, scriptProfile = 'kannada') =>
    requestJson<AutomatonResponse>(
      `/api/automaton/${encodeURIComponent(mode)}?script_profile=${encodeURIComponent(scriptProfile)}`
    ),

  listReports: () => requestJson<{ reports: ReportSummary[] }>('/api/reports'),

  getReport: (filename: string) =>
    requestJson<BenchmarkReport>(`/api/reports/${encodeURIComponent(filename)}`),

  runBenchmark: (payload: {
    sizes: string[];
    distributions: string[];
    mode: string;
    script_profile: string;
    repeats: number;
    include_external: boolean;
  }) =>
    requestJson<BenchmarkReport>('/api/benchmark/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  diagnose: (payload: {
    distribution: string;
    size_label: string;
    mode: string;
    script_profile: string;
    backend: string;
    chunk_size: number;
  }) =>
    requestJson<DiagnoseResponse>('/api/diagnose', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runDifferential: (randomCases: number) =>
    requestJson<DifferentialResponse>('/api/verify/differential', {
      method: 'POST',
      body: JSON.stringify({ random_cases: randomCases }),
    }),

  getDocs: () => requestJson<{ docs: ResearchDoc[] }>('/api/docs'),
};

