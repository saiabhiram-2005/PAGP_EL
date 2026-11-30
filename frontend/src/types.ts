export interface GPUInfo {
  available: boolean;
  is_simulator: boolean;
  name: string;
  compute_capability: number[] | null;
  multiprocessor_count: number | null;
  total_memory_bytes: number | null;
  free_memory_bytes: number | null;
  cuda_runtime_version: string | null;
  numba_cuda_version: string | null;
  cupy_available: boolean;
  reason: string;
}

export interface HardwareEnvironment {
  os: string;
  machine: string;
  cpu_brand: string;
  cpu_cores_logical: number;
  cpu_cores_physical: number;
  ram_gb: number;
  python_version: string;
  numpy_version: string;
  numba_version: string;
  stringzilla_version: string | null;
  regex_version: string | null;
  icu: {
    available: boolean;
    binding: string;
    version: string;
  };
  gpu: GPUInfo;
}

export interface PresetText {
  id: string;
  label: string;
  text: string;
}

export interface EnvironmentResponse {
  version: string;
  environment: HardwareEnvironment;
  script_profiles: string[];
  distributions: string[];
  size_tiers: Record<string, number>;
  presets: PresetText[];
}

export interface ClusterItem {
  id: number;
  text: string;
  codepoints_hex: string[];
  cp_start: number;
  cp_end: number;
  byte_start: number;
  byte_end: number;
  byte_len: number;
}

export interface ExecutionMetrics {
  total_ms: number;
  decode_ms: number;
  classify_ms: number;
  scan_ms: number;
  h2d_ms: number | null;
  kernel_ms: number | null;
  d2h_ms: number | null;
  extract_ms: number;
  num_bytes: number;
  num_codepoints: number;
  num_clusters: number;
  chunk_size: number;
  block_size: number;
  throughput_mb_s: number;
  kernel_throughput_mb_s: number | null;
  memory_bytes_allocated: number;
}

export interface BackendDecision {
  requested_backend: string;
  selected_backend: string;
  gpu_available: boolean;
  reason: string;
  num_bytes: number;
  batch_size: number;
  indic_ratio_estimate: number;
  break_even_bytes: number;
  estimated_cpu_ms: number | null;
  estimated_gpu_total_ms: number | null;
  estimated_h2d_ms: number | null;
  fallback_occurred: boolean;
}

export interface AdvisorPayload {
  bottleneck: string;
  measured: Record<string, unknown>;
  estimated: Record<string, unknown>;
  recommendations: string[];
}

export interface SegmentResponse {
  mode: string;
  script_profile: string | null;
  backend_used: string;
  fallback_reason: string | null;
  num_clusters: number;
  num_codepoints: number;
  truncated: boolean;
  clusters: ClusterItem[];
  metrics: ExecutionMetrics | null;
  decision: BackendDecision | null;
  advisor: AdvisorPayload | null;
}

export interface CompareStep {
  index: number;
  char: string;
  codepoint: number;
  codepoint_hex: string;
  utf8_offset: number;
  utf8_length: number;
  unicode_name: string;
  gcb_property: string;
  incb_property: string;
  uax29_boundary: boolean;
  uax29_rule: string;
  uax29_reason: string;
  uax29_cluster_id: number;
  uax29_state: string;
  indic_boundary: boolean;
  indic_rule: string;
  indic_reason: string;
  indic_cluster_id: number;
  indic_symbol: string;
  indic_state: string;
  icu_boundary: boolean | null;
  disagrees: boolean;
}

export interface CompareResponse {
  text: string;
  script_profile: string;
  unicode_grapheme_clusters: string[];
  indic_akshara_clusters: string[];
  icu_clusters: string[] | null;
  disagreement_indices: number[];
  icu_disagreement_indices: number[];
  uax_diff_clusters: number[];
  indic_diff_clusters: number[];
  steps: CompareStep[];
}

export interface AutomatonSymbolRow {
  id: number;
  name: string;
  packed_hex: string;
  is_constant: boolean;
  constant_target: string | null;
  transitions: number[];
}

export interface AutomatonResponse {
  name: string;
  mode: string;
  script_profile: string | null;
  num_states: number;
  num_symbols: number;
  constant_symbol_count: number;
  lut_bytes: number;
  stage1_entries: number;
  stage2_pages: number;
  state_names: string[];
  symbols: AutomatonSymbolRow[];
}

export interface BenchmarkRow {
  distribution: string;
  size_label: string;
  num_bytes: number;
  num_codepoints: number;
  num_clusters: number;
  mode: string;
  script_profile: string;
  backend: string;
  chunk_size: number;
  block_size: number;
  warmup: number;
  repeats: number;
  return_clusters: boolean;
  work_scope: string;
  median_total_ms: number;
  iqr_total_ms: number;
  min_total_ms: number;
  max_total_ms: number;
  throughput_mb_s: number;
  median_kernel_ms: number | null;
  median_h2d_ms: number | null;
  median_d2h_ms: number | null;
  median_gpu_processing_ms: number | null;
  kernel_throughput_mb_s: number | null;
  speedup_vs_cpu_ref: number | null;
  speedup_vs_cpu_opt_serial: number | null;
  kernel_speedup_vs_cpu_opt_serial: number | null;
  gpu_proc_speedup_vs_cpu_opt_serial: number | null;
  memory_bytes: number;
  notes: string;
}

export interface BenchmarkReport {
  timestamp_iso: string;
  environment: HardwareEnvironment;
  results: BenchmarkRow[];
  csv?: string;
}

export interface ReportSummary {
  filename: string;
  timestamp_iso: string;
  cpu_brand: string;
  gpu_name: string;
  gpu_available: boolean;
  row_count: number;
}

export interface DiagnoseResponse extends AdvisorPayload {
  backend_used: string;
  decision: BackendDecision | null;
  gpu_info: GPUInfo;
}

export interface DifferentialResponse {
  passed: boolean;
  unicode_grapheme: {
    passed: boolean;
    cases_tested: number;
    engines_compared: string[];
    failure_count: number;
  };
  indic_akshara: {
    passed: boolean;
    cases_tested: number;
    engines_compared: string[];
    failure_count: number;
  };
}

export interface ResearchDoc {
  id: string;
  title: string;
  path: string;
  content: string;
}

