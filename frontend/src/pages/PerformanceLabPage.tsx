import { useEffect, useId, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Download,
  Play,
  Upload,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';
import type { BenchmarkReport, EnvironmentResponse, ReportSummary } from '../types';

interface PerformanceLabPageProps {
  envData: EnvironmentResponse | null;
}

const BACKEND_COLORS: Record<string, string> = {
  cpu_reference: '#8c8279',
  cpu_optimized_serial: '#c2410c',
  cpu_optimized_parallel: '#0f766e',
  gpu_naive: '#d97706',
  gpu_prefix: '#7e22ce',
  external_stringzilla: '#be185d',
  external_icu78: '#b91c1c',
  external_regex: '#0e7490',
};

function downloadFile(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function rowsToCsv(report: BenchmarkReport): string {
  if (report.csv) return report.csv;
  if (!report.results.length) return '';
  const headers = Object.keys(report.results[0]);
  const lines = [headers.join(',')];
  for (const row of report.results) {
    const rec = row as unknown as Record<string, unknown>;
    lines.push(
      headers
        .map((h) => {
          const val = rec[h] ?? '';
          const s = String(val);
          return s.includes(',') || s.includes('"') ? `"${s.replaceAll('"', '""')}"` : s;
        })
        .join(',')
    );
  }
  return lines.join('\n');
}

export function PerformanceLabPage({ envData }: PerformanceLabPageProps) {
  const [activeTab, setActiveTab] = useState<'saved' | 'live'>('saved');
  const [savedList, setSavedList] = useState<ReportSummary[]>([]);
  const [selectedFilename, setSelectedFilename] = useState<string>('');
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [distFilter, setDistFilter] = useState<string>('pure_kannada');
  const [error, setError] = useState<string | null>(null);

  // Live benchmark controls
  const [liveSizes, setLiveSizes] = useState<string[]>(['1KB', '10KB', '100KB', '1MB']);
  const [liveDists, setLiveDists] = useState<string[]>(['pure_ascii', 'pure_kannada', 'kannada_conjuncts', 'adversarial']);
  const [liveMode, setLiveMode] = useState('indic_akshara');
  const [liveRepeats, setLiveRepeats] = useState(5);
  const [runningLive, setRunningLive] = useState(false);

  const tableCaptionId = useId();
  const gpuAvailable = envData?.environment.gpu.available ?? false;

  useEffect(() => {
    api
      .listReports()
      .then((res) => {
        setSavedList(res.reports);
        const preferred =
          res.reports.find((r) => r.filename.includes('size_scaling')) ?? res.reports[0];
        if (preferred) {
          setSelectedFilename(preferred.filename);
        }
      })
      .catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    if (!selectedFilename || activeTab !== 'saved') return;
    api
      .getReport(selectedFilename)
      .then((rep) => {
        setReport(rep);
        const dists = Array.from(new Set(rep.results.map((r) => r.distribution)));
        setDistFilter(dists.includes('pure_kannada') ? 'pure_kannada' : dists[0] ?? 'ALL');
      })
      .catch((e) => setError(String(e)));
  }, [selectedFilename, activeTab]);

  const handleUpload = async (file: File | null) => {
    if (!file) return;
    try {
      const txt = await file.text();
      const parsed = JSON.parse(txt) as BenchmarkReport;
      if (!Array.isArray(parsed.results)) {
        throw new Error('JSON file must contain a top-level "results" array.');
      }
      setReport(parsed);
      setSelectedFilename('');
      const dists = Array.from(new Set(parsed.results.map((r) => r.distribution)));
      setDistFilter(dists.includes('pure_kannada') ? 'pure_kannada' : dists[0] ?? 'ALL');
      setError(null);
    } catch (e) {
      setError(`Failed to parse uploaded JSON report: ${String(e)}`);
    }
  };

  const handleRunLive = async () => {
    setRunningLive(true);
    setError(null);
    try {
      const rep = await api.runBenchmark({
        sizes: liveSizes,
        distributions: liveDists,
        mode: liveMode,
        script_profile: 'kannada',
        repeats: liveRepeats,
        include_external: true,
      });
      setReport(rep);
      const dists = Array.from(new Set(rep.results.map((r) => r.distribution)));
      setDistFilter(dists.includes('pure_kannada') ? 'pure_kannada' : dists[0] ?? 'ALL');
    } catch (e) {
      setError(String(e));
    } finally {
      setRunningLive(false);
    }
  };

  const availableDists = useMemo(
    () => (report ? Array.from(new Set(report.results.map((r) => r.distribution))) : []),
    [report]
  );

  const uniqueSizesCount = useMemo(
    () => (report ? new Set(report.results.map((r) => r.size_label)).size : 0),
    [report]
  );

  const filteredRows = useMemo(() => {
    if (!report) return [];
    if (distFilter === 'ALL') return report.results;
    return report.results.filter((r) => r.distribution === distFilter);
  }, [report, distFilter]);

  const backendsPresent = useMemo(
    () => Array.from(new Set(filteredRows.map((r) => r.backend))),
    [filteredRows]
  );

  // Build scaling series grouped by size_label (ordered by num_bytes) or by distribution when single-size
  const chartMode = uniqueSizesCount === 1 ? 'by_dist' : 'by_size';

  const throughputSeries = useMemo(() => {
    if (!report) return [];
    const source = chartMode === 'by_dist' ? report.results : filteredRows;
    const map = new Map<string, Record<string, string | number>>();
    const sorted = [...source].sort((a, b) => a.num_bytes - b.num_bytes);
    for (const r of sorted) {
      const key = chartMode === 'by_dist' ? r.distribution : r.size_label;
      if (!map.has(key)) map.set(key, { label: key, num_bytes: r.num_bytes });
      map.get(key)![r.backend] = r.throughput_mb_s;
    }
    return Array.from(map.values());
  }, [report, filteredRows, chartMode]);

  const latencySeries = useMemo(() => {
    if (!report) return [];
    const map = new Map<string, Record<string, string | number>>();
    const sorted = [...filteredRows].sort((a, b) => a.num_bytes - b.num_bytes);
    for (const r of sorted) {
      const key = chartMode === 'by_dist' ? r.distribution : r.size_label;
      if (!map.has(key)) map.set(key, { label: key });
      map.get(key)![r.backend] = Math.max(0.001, r.median_total_ms);
    }
    return Array.from(map.values());
  }, [report, filteredRows, chartMode]);

  const speedupSeries = useMemo(() => {
    const map = new Map<string, Record<string, string | number>>();
    const sorted = [...filteredRows]
      .filter((r) => r.speedup_vs_cpu_opt_serial !== null && r.backend !== 'cpu_reference')
      .sort((a, b) => a.num_bytes - b.num_bytes);
    for (const r of sorted) {
      const key = chartMode === 'by_dist' ? r.distribution : r.size_label;
      if (!map.has(key)) map.set(key, { label: key });
      map.get(key)![r.backend] = r.speedup_vs_cpu_opt_serial as number;
    }
    return Array.from(map.values());
  }, [filteredRows, chartMode]);

  const gpuOverheadSeries = useMemo(
    () =>
      filteredRows
        .filter((r) => r.median_kernel_ms !== null)
        .map((r) => ({
          label: `${r.backend} (${r.size_label})`,
          h2d_ms: r.median_h2d_ms ?? 0,
          kernel_ms: r.median_kernel_ms ?? 0,
          d2h_ms: r.median_d2h_ms ?? 0,
        })),
    [filteredRows]
  );

  const toggleItem = (arr: string[], item: string, setter: (v: string[]) => void) => {
    setter(arr.includes(item) ? arr.filter((x) => x !== item) : [...arr, item]);
  };

  return (
    <>
      <section className="page-hero">
        <div>
          <h1>
            <Activity size={22} aria-hidden="true" />
            Performance Lab
          </h1>
          <p>
            Honest, warmed-up latency, throughput, speedup, and break-even measurements — strictly
            separating H2D transfer, kernel-only, D2H transfer, and end-to-end times.
          </p>
        </div>
        {report && (
          <div style={{ display: 'flex', gap: '0.5rem' }}>
            <button
              type="button"
              className="btn"
              onClick={() =>
                downloadFile(
                  'aksharascan_benchmark.json',
                  JSON.stringify(report, null, 2),
                  'application/json'
                )
              }
            >
              <Download size={15} aria-hidden="true" />
              JSON
            </button>
            <button
              type="button"
              className="btn"
              onClick={() =>
                downloadFile('aksharascan_benchmark.csv', rowsToCsv(report), 'text/csv')
              }
            >
              <Download size={15} aria-hidden="true" />
              CSV
            </button>
          </div>
        )}
      </section>

      {!gpuAvailable && (
        <div className="callout warn">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
          <div>
            <strong>No local CUDA GPU detected.</strong> Local benchmarks measure real Apple M5 CPU
            backends (up to <strong>2.49–3.01 GB/s</strong> via parallel-prefix monoid). To view
            NVIDIA CUDA H2D/Kernel/D2H breakdowns, run <code>notebooks/gpu_benchmark.ipynb</code> on
            Google Colab or Kaggle and upload its exported JSON report below.
          </div>
        </div>
      )}

      <section className="card">
        <div
          role="tablist"
          aria-label="Benchmark data source"
          className="tablist"
          onKeyDown={(e) => {
            if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
              e.preventDefault();
              setActiveTab((prev) => (prev === 'saved' ? 'live' : 'saved'));
            }
          }}
        >
          <button
            type="button"
            role="tab"
            id="tab-saved"
            className="tab-btn"
            aria-selected={activeTab === 'saved'}
            onClick={() => setActiveTab('saved')}
          >
            Saved &amp; Uploaded Reports
          </button>
          <button
            type="button"
            role="tab"
            id="tab-live"
            className="tab-btn"
            aria-selected={activeTab === 'live'}
            onClick={() => setActiveTab('live')}
          >
            Run Live Benchmark
          </button>
        </div>

        <div role="tabpanel" aria-labelledby="tab-saved" hidden={activeTab !== 'saved'}>
          <div className="tabpanel-inner controls-row">
            <div className="field" style={{ flex: '2 1 280px' }}>
              <label htmlFor="report-select">Persisted Benchmark Report</label>
              <select
                id="report-select"
                className="select"
                value={selectedFilename}
                onChange={(e) => setSelectedFilename(e.target.value)}
              >
                {savedList.map((r) => (
                  <option key={r.filename} value={r.filename}>
                    {r.filename} ({r.cpu_brand} · {r.row_count} rows)
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ flex: '1 1 240px' }}>
              <label htmlFor="upload-json">Upload Colab / Kaggle GPU JSON Report</label>
              <label
                htmlFor="upload-json"
                className="btn"
                style={{ justifyContent: 'flex-start', cursor: 'pointer' }}
              >
                <Upload size={15} aria-hidden="true" />
                <span>Choose JSON report file…</span>
                <input
                  id="upload-json"
                  type="file"
                  accept=".json,application/json"
                  className="sr-only"
                  onChange={(e) => void handleUpload(e.target.files?.[0] ?? null)}
                />
              </label>
            </div>
          </div>
        </div>

        <div role="tabpanel" aria-labelledby="tab-live" hidden={activeTab !== 'live'}>
          <div className="tabpanel-inner" style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
            <div>
              <div style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '0.35rem' }}>
                Size Tiers
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                {['1KB', '10KB', '100KB', '1MB', '10MB'].map((sz) => (
                  <button
                    key={sz}
                    type="button"
                    className={`btn btn-chip ${liveSizes.includes(sz) ? 'active' : ''}`}
                    onClick={() => toggleItem(liveSizes, sz, setLiveSizes)}
                  >
                    {sz}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '0.35rem' }}>
                Distributions
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                {(envData?.distributions ?? []).map((d) => (
                  <button
                    key={d}
                    type="button"
                    className={`btn btn-chip ${liveDists.includes(d) ? 'active' : ''}`}
                    onClick={() => toggleItem(liveDists, d, setLiveDists)}
                  >
                    {d}
                  </button>
                ))}
              </div>
            </div>

            <div className="controls-row">
              <div className="field" style={{ maxInlineSize: '220px' }}>
                <label htmlFor="live-mode">Mode</label>
                <select
                  id="live-mode"
                  className="select"
                  value={liveMode}
                  onChange={(e) => setLiveMode(e.target.value)}
                >
                  <option value="indic_akshara">indic_akshara (Kannada)</option>
                  <option value="unicode_grapheme">unicode_grapheme (UAX #29)</option>
                </select>
              </div>
              <div className="field" style={{ maxInlineSize: '180px' }}>
                <label htmlFor="live-rep">Timed Repetitions: {liveRepeats}</label>
                <input
                  id="live-rep"
                  type="range"
                  min={3}
                  max={9}
                  step={2}
                  value={liveRepeats}
                  onChange={(e) => setLiveRepeats(Number(e.target.value))}
                />
              </div>
              <button
                type="button"
                className="btn btn-primary"
                disabled={runningLive || !liveSizes.length || !liveDists.length}
                onClick={() => void handleRunLive()}
              >
                <Play size={15} aria-hidden="true" />
                {runningLive ? 'Benchmarking…' : 'Run Live Benchmark'}
              </button>
            </div>
          </div>
        </div>
      </section>

      {error && (
        <div className="callout err" role="alert">
          {error}
        </div>
      )}

      {report && (
        <>
          <div className="card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              <strong>Recorded Hardware:</strong> {report.environment.cpu_brand} (
              {report.environment.cpu_cores_logical} cores, {report.environment.ram_gb} GB RAM) ·{' '}
              <strong>GPU:</strong> {report.environment.gpu.name} ·{' '}
              <strong>Timestamp:</strong> {new Date(report.timestamp_iso).toLocaleString()}
            </div>
            {chartMode === 'by_size' && (
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <label htmlFor="dist-filter" style={{ fontSize: '0.8rem', fontWeight: 600 }}>
                  Distribution:
                </label>
                <select
                  id="dist-filter"
                  className="select"
                  value={distFilter}
                  onChange={(e) => setDistFilter(e.target.value)}
                >
                  {availableDists.map((d) => (
                    <option key={d} value={d}>
                      {d}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          <section className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Throughput (MB/s)</h2>
                  <p className="card-subtitle">
                    Higher is better · {chartMode === 'by_dist' ? 'All 9 distributions @ 1 MB' : distFilter}
                  </p>
                </div>
              </div>
              <div style={{ inlineSize: '100%', blockSize: 320 }}>
                <ResponsiveContainer>
                  {chartMode === 'by_dist' ? (
                    <BarChart data={throughputSeries} margin={{ top: 10, right: 16, left: 0, bottom: 32 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis dataKey="label" tick={{ fontSize: 11, fill: 'var(--text-secondary)' }} angle={-22} textAnchor="end" interval={0} />
                      <YAxis tick={{ fontSize: 11, fill: 'var(--text-secondary)' }} />
                      <Tooltip
                        contentStyle={{
                          background: 'var(--surface-elevated)',
                          border: '1px solid var(--border-strong)',
                          borderRadius: '8px',
                          color: 'var(--text)',
                        }}
                        labelStyle={{ color: 'var(--text)', fontWeight: 600 }}
                        itemStyle={{ color: 'var(--text)' }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      {Array.from(new Set(report.results.map((r) => r.backend))).map((b) => (
                        <Bar key={b} dataKey={b} fill={BACKEND_COLORS[b] ?? '#64748b'} radius={[4, 4, 0, 0]} />
                      ))}
                    </BarChart>
                  ) : (
                    <LineChart data={throughputSeries} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis dataKey="label" tick={{ fontSize: 11, fill: 'var(--text-secondary)' }} />
                      <YAxis tick={{ fontSize: 11, fill: 'var(--text-secondary)' }} />
                      <Tooltip
                        contentStyle={{
                          background: 'var(--surface-elevated)',
                          border: '1px solid var(--border-strong)',
                          borderRadius: '8px',
                          color: 'var(--text)',
                        }}
                        labelStyle={{ color: 'var(--text)', fontWeight: 600 }}
                        itemStyle={{ color: 'var(--text)' }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      {backendsPresent.map((b) => (
                        <Line
                          key={b}
                          type="monotone"
                          dataKey={b}
                          stroke={BACKEND_COLORS[b] ?? '#64748b'}
                          strokeWidth={2.4}
                          dot={{ r: 4 }}
                          connectNulls
                        />
                      ))}
                    </LineChart>
                  )}
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Median Latency (ms, log scale)</h2>
                  <p className="card-subtitle">Lower is better · shows small-payload overhead vs. scaling</p>
                </div>
              </div>
              <div style={{ inlineSize: '100%', blockSize: 320 }}>
                <ResponsiveContainer>
                  <LineChart data={latencySeries} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                    <XAxis dataKey="label" tick={{ fontSize: 11, fill: 'var(--text-secondary)' }} />
                    <YAxis
                      scale="log"
                      domain={['auto', 'auto']}
                      tickFormatter={(v) => {
                        const n = Number(v);
                        return n < 1 ? n.toFixed(2) : n < 10 ? n.toFixed(1) : Math.round(n).toString();
                      }}
                      tick={{ fontSize: 11, fill: 'var(--text-secondary)' }}
                    />
                    <Tooltip
                      contentStyle={{
                        background: 'var(--surface-elevated)',
                        border: '1px solid var(--border-strong)',
                        borderRadius: '8px',
                        color: 'var(--text)',
                      }}
                      labelStyle={{ color: 'var(--text)', fontWeight: 600 }}
                      itemStyle={{ color: 'var(--text)' }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    {backendsPresent.map((b) => (
                      <Line
                        key={b}
                        type="monotone"
                        dataKey={b}
                        stroke={BACKEND_COLORS[b] ?? '#64748b'}
                        strokeWidth={2.4}
                        dot={{ r: 4 }}
                        connectNulls
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          <section className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">End-to-End Speedup vs. Serial JIT CPU</h2>
                  <p className="card-subtitle">
                    Values &gt; 1.0× beat the 677 MB/s single-core Numba JIT baseline (break-even line shown)
                  </p>
                </div>
              </div>
              <div style={{ inlineSize: '100%', blockSize: 300 }}>
                <ResponsiveContainer>
                  <BarChart data={speedupSeries} margin={{ top: 10, right: 16, left: 0, bottom: 12 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                    <XAxis dataKey="label" tick={{ fontSize: 11, fill: 'var(--text-secondary)' }} />
                    <YAxis tick={{ fontSize: 11, fill: 'var(--text-secondary)' }} />
                    <Tooltip contentStyle={{ background: 'var(--surface-elevated)', border: '1px solid var(--border)' }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine y={1} stroke="#f59e0b" strokeDasharray="4 4" />
                    {backendsPresent
                      .filter((b) => b !== 'cpu_reference')
                      .map((b) => (
                        <Bar key={b} dataKey={b} fill={BACKEND_COLORS[b] ?? '#64748b'} radius={[4, 4, 0, 0]} />
                      ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">GPU Overhead Breakdown (H2D / Kernel / D2H)</h2>
                  <p className="card-subtitle">Measured CUDA event timings</p>
                </div>
              </div>
              {gpuOverheadSeries.length > 0 ? (
                <div style={{ inlineSize: '100%', blockSize: 300 }}>
                  <ResponsiveContainer>
                    <BarChart data={gpuOverheadSeries} margin={{ top: 10, right: 16, left: 0, bottom: 12 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis dataKey="label" tick={{ fontSize: 11, fill: 'var(--text-secondary)' }} />
                      <YAxis tick={{ fontSize: 11, fill: 'var(--text-secondary)' }} />
                      <Tooltip
                        contentStyle={{
                          background: 'var(--surface-elevated)',
                          border: '1px solid var(--border-strong)',
                          borderRadius: '8px',
                          color: 'var(--text)',
                        }}
                        labelStyle={{ color: 'var(--text)', fontWeight: 600 }}
                        itemStyle={{ color: 'var(--text)' }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="h2d_ms" stackId="gpu" name="H2D Transfer (ms)" fill="#c2410c" />
                      <Bar dataKey="kernel_ms" stackId="gpu" name="Kernel Only (ms)" fill="#0f766e" />
                      <Bar dataKey="d2h_ms" stackId="gpu" name="D2H Transfer (ms)" fill="#d97706" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="callout info" style={{ marginBlockStart: '1rem' }}>
                  <div>
                    No CUDA GPU measurements are present in this CPU-only report. Run{' '}
                    <code>notebooks/gpu_benchmark.ipynb</code> on Google Colab or Kaggle and upload
                    the resulting JSON file to render measured GPU transfer vs. kernel stacks here.
                  </div>
                </div>
              )}
            </div>
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Audited Benchmark Table ({filteredRows.length} rows)</h2>
                <p className="card-subtitle">
                  Explicit work-scope column ensures transparent apples-to-apples scrutiny.
                </p>
              </div>
            </div>
            <div tabIndex={0} role="region" aria-labelledby={tableCaptionId} className="table-wrapper">
              <table className="data-table">
                <caption id={tableCaptionId}>Measured benchmark latency, throughput, speedup, and work scope</caption>
                <thead>
                  <tr>
                    <th scope="col">Backend</th>
                    <th scope="col">Dist</th>
                    <th scope="col">Size</th>
                    <th scope="col">Median (ms)</th>
                    <th scope="col">IQR (ms)</th>
                    <th scope="col">Throughput (MB/s)</th>
                    <th scope="col">vs Serial JIT</th>
                    <th scope="col">Kernel (ms)</th>
                    <th scope="col">Work Scope</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredRows.map((r, i) => (
                    <tr key={`${r.backend}-${r.distribution}-${r.size_label}-${i}`}>
                      <th scope="row">{r.backend}</th>
                      <td>{r.distribution}</td>
                      <td className="mono">{r.size_label}</td>
                      <td className="mono">{r.median_total_ms.toFixed(3)}</td>
                      <td className="mono">{r.iqr_total_ms.toFixed(3)}</td>
                      <td className="mono" style={{ fontWeight: 700 }}>
                        {r.throughput_mb_s.toFixed(1)}
                      </td>
                      <td className="mono">
                        {r.speedup_vs_cpu_opt_serial ? `${r.speedup_vs_cpu_opt_serial.toFixed(2)}×` : '—'}
                      </td>
                      <td className="mono">
                        {r.median_kernel_ms !== null ? r.median_kernel_ms.toFixed(3) : '—'}
                      </td>
                      <td style={{ whiteSpace: 'normal', minInlineSize: '260px', color: 'var(--text-secondary)' }}>
                        {r.work_scope}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </>
  );
}

