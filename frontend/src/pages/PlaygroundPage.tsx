import { useEffect, useId, useState } from 'react';
import { AlertTriangle, ArrowRight, CheckCircle2, Info, Play, Sparkles } from 'lucide-react';
import { ApiError, api } from '../api';
import { ClusterStrip } from '../components/ClusterStrip';
import type { EnvironmentResponse, SegmentResponse } from '../types';

interface PlaygroundPageProps {
  envData: EnvironmentResponse | null;
  text: string;
  onTextChange: (val: string) => void;
  onOpenInspector: () => void;
}

export function PlaygroundPage({
  envData,
  text,
  onTextChange,
  onOpenInspector,
}: PlaygroundPageProps) {
  const [mode, setMode] = useState<'indic_akshara' | 'unicode_grapheme'>('indic_akshara');
  const [scriptProfile, setScriptProfile] = useState('kannada');
  const [backend, setBackend] = useState('auto');
  const [allowFallback, setAllowFallback] = useState(false);
  const [result, setResult] = useState<SegmentResponse | null>(null);
  const [error, setError] = useState<{ type?: string; message: string } | null>(null);
  const [loading, setLoading] = useState(false);
  const [selectedClusterId, setSelectedClusterId] = useState<number | null>(null);

  const tableCaptionId = useId();
  const gpuAvailable = envData?.environment.gpu.available ?? false;
  const presets = envData?.presets ?? [];
  const profiles = envData?.script_profiles ?? ['kannada', 'tamil'];

  const runSegment = async (
    targetText = text,
    targetMode = mode,
    targetProfile = scriptProfile,
    targetBackend = backend,
    targetFallback = allowFallback
  ) => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.segment({
        text: targetText,
        mode: targetMode,
        script_profile: targetProfile,
        backend: targetBackend,
        allow_fallback: targetFallback,
      });
      setResult(data);
      setSelectedClusterId(null);
    } catch (err) {
      if (err instanceof ApiError) {
        setError({ type: err.errorType, message: err.message });
      } else {
        setError({ message: String(err) });
      }
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void runSegment(text, mode, scriptProfile, backend, allowFallback);
    }, 160);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text, mode, scriptProfile, backend, allowFallback]);

  const selectedCluster =
    selectedClusterId !== null && result
      ? result.clusters.find((c) => c.id === selectedClusterId) ?? null
      : null;

  return (
    <>
      <section className="page-hero">
        <div>
          <h1>
            <Sparkles size={22} aria-hidden="true" />
            AksharaScan Playground
          </h1>
          <p>
            Real-time Unicode 17.0.0 UAX #29 &amp; Indic Orthographic Akshara segmentation powered by
            the exact 16-state <code>uint64</code> transformation monoid.
          </p>
        </div>
        <span className={`status-pill ${gpuAvailable ? 'ok' : 'info'}`}>
          <span className="dot" aria-hidden="true" />
          {gpuAvailable ? `CUDA: ${envData?.environment.gpu.name}` : 'Unicode 17.0.0 · 36.2 KB LUT'}
        </span>
      </section>

      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Input Buffer &amp; Presets</h2>
            <p className="card-subtitle">
              Switch between Kannada conjuncts, Arkavattu/Repha, ZWJ/ZWNJ, mixed Emoji, and Tamil.
            </p>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
            {presets.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`btn btn-chip ${text === p.text ? 'active' : ''}`}
                onClick={() => {
                  onTextChange(p.text);
                  if (p.id === 'tamil_ext') {
                    setMode('indic_akshara');
                    setScriptProfile('tamil');
                  } else if (scriptProfile === 'tamil') {
                    setScriptProfile('kannada');
                  }
                }}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <label htmlFor="playground-input" className="sr-only">
          Multilingual input text
        </label>
        <textarea
          id="playground-input"
          className="textarea"
          value={text}
          onChange={(e) => onTextChange(e.target.value)}
          placeholder="Type or paste Kannada, Indic, English, or Emoji Unicode text…"
        />

        <div className="controls-row" style={{ marginBlockStart: '0.9rem' }}>
          <div className="field">
            <label htmlFor="pg-mode">Segmentation Mode</label>
            <select
              id="pg-mode"
              className="select"
              value={mode}
              onChange={(e) => setMode(e.target.value as 'indic_akshara' | 'unicode_grapheme')}
            >
              <option value="indic_akshara">Indic Orthographic Akshara (indic_akshara)</option>
              <option value="unicode_grapheme">Unicode 17.0.0 UAX #29 (unicode_grapheme)</option>
            </select>
          </div>

          <div className="field">
            <label htmlFor="pg-profile">Indic Script Profile</label>
            <select
              id="pg-profile"
              className="select"
              value={scriptProfile}
              disabled={mode !== 'indic_akshara'}
              onChange={(e) => setScriptProfile(e.target.value)}
            >
              {profiles.map((p) => (
                <option key={p} value={p}>
                  {p.charAt(0).toUpperCase() + p.slice(1)}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="pg-backend">Execution Backend</label>
            <select
              id="pg-backend"
              className="select"
              value={backend}
              onChange={(e) => setBackend(e.target.value)}
            >
              <option value="auto">Adaptive (auto)</option>
              <option value="cpu_optimized_serial">CPU Optimized Serial (Numba JIT)</option>
              <option value="cpu_optimized_parallel">CPU Parallel-Prefix (Monoid)</option>
              <option value="cpu_reference">CPU Reference (Python)</option>
              <option value="gpu_prefix">CUDA GPU Parallel-Prefix (gpu_prefix)</option>
              <option value="gpu_naive">CUDA GPU Naive Baseline (gpu_naive)</option>
            </select>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', paddingBlockEnd: '0.35rem' }}>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={allowFallback}
                onChange={(e) => setAllowFallback(e.target.checked)}
              />
              <span>Allow CPU fallback if GPU unavailable</span>
            </label>
            <button
              type="button"
              className="btn btn-primary"
              disabled={loading}
              onClick={() => void runSegment()}
            >
              <Play size={15} aria-hidden="true" />
              {loading ? 'Running…' : 'Run'}
            </button>
          </div>
        </div>
      </section>

      {error && (
        <div className="callout err" role="alert">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
          <div>
            <strong>{error.type ? `${error.type}: ` : 'Error: '}</strong>
            {error.message}
          </div>
        </div>
      )}

      {result && (
        <>
          <section className="metrics-grid" aria-label="Segmentation metrics">
            <div className="metric-tile">
              <span className="metric-label">Clusters</span>
              <span className="metric-value">{result.num_clusters.toLocaleString()}</span>
              <span className="metric-sub">
                {result.mode === 'indic_akshara' ? `${result.script_profile} aksharas` : 'UAX #29 graphemes'}
              </span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">Code Points</span>
              <span className="metric-value">{result.num_codepoints.toLocaleString()}</span>
              <span className="metric-sub">
                {result.num_clusters > 0
                  ? `${(result.num_codepoints / result.num_clusters).toFixed(2)} cp / cluster`
                  : 'Empty input'}
              </span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">UTF-8 Bytes</span>
              <span className="metric-value">{result.metrics?.num_bytes.toLocaleString() ?? '0'}</span>
              <span className="metric-sub">Zero UTF-16 transcoding</span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">Latency</span>
              <span className="metric-value">
                {result.metrics ? `${result.metrics.total_ms.toFixed(3)} ms` : '—'}
              </span>
              <span className="metric-sub">End-to-end measured</span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">Throughput</span>
              <span className="metric-value">
                {result.metrics ? `${result.metrics.throughput_mb_s.toFixed(1)} MB/s` : '—'}
              </span>
              <span className="metric-sub">Warm backend throughput</span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">Backend Executed</span>
              <span className="metric-value" style={{ fontSize: '0.95rem', wordBreak: 'break-word' }}>
                {result.backend_used}
              </span>
              <span className="metric-sub">
                {result.fallback_reason ? 'Explicit fallback active' : 'Verified exact'}
              </span>
            </div>
          </section>

          {result.decision && (
            <div className={`callout ${result.fallback_reason ? 'warn' : 'info'}`}>
              {result.fallback_reason ? (
                <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
              ) : (
                <Info size={17} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
              )}
              <div>
                <strong>Adaptive Dispatch Decision: </strong>
                {result.decision.reason}
              </div>
            </div>
          )}

          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Segmented Output</h2>
                <p className="card-subtitle">
                  Click any cluster chip to inspect its Unicode scalar values and exact UTF-8 byte span.
                </p>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                {selectedCluster && (
                  <span className="status-pill ok">
                    <CheckCircle2 size={14} aria-hidden="true" />
                    Cluster #{selectedCluster.id}: {selectedCluster.codepoints_hex.join(' ')} · [
                    {selectedCluster.byte_start}, {selectedCluster.byte_end}) ({selectedCluster.byte_len} B)
                  </span>
                )}
                <button type="button" className="btn btn-chip" onClick={onOpenInspector}>
                  Compare vs. ICU &amp; UAX #29
                  <ArrowRight size={13} aria-hidden="true" />
                </button>
              </div>
            </div>

            <ClusterStrip
              clusters={result.clusters}
              selectedId={selectedClusterId}
              onSelect={(id) => setSelectedClusterId((prev) => (prev === id ? null : id))}
            />

            {selectedCluster && (
              <div className="atom-strip" aria-live="polite">
                <span style={{ fontSize: '0.76rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                  Cluster #{selectedCluster.id} Atom Breakdown:
                </span>
                {Array.from(selectedCluster.text).map((ch, i) => (
                  <span key={i} className="atom-pill">
                    <span className="atom-char">
                      {ch === ' ' ? '␣' : ch === '\u200d' ? 'ZWJ' : ch === '\u200c' ? 'ZWNJ' : ch}
                    </span>
                    <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-secondary)' }}>
                      {selectedCluster.codepoints_hex[i]}
                    </span>
                  </span>
                ))}
                <span className="mono" style={{ marginInlineStart: 'auto', fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                  CP [{selectedCluster.cp_start}, {selectedCluster.cp_end}) · UTF-8 [{selectedCluster.byte_start},{' '}
                  {selectedCluster.byte_end}) ({selectedCluster.byte_len} B)
                </span>
              </div>
            )}
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Cluster Offsets &amp; Code-Point Breakdown</h2>
                <p className="card-subtitle">
                  Showing {result.clusters.length.toLocaleString()}
                  {result.truncated ? ` (capped at 1,000 of ${result.num_clusters.toLocaleString()})` : ''}{' '}
                  clusters with UTF-8 byte offsets and code-point ranges.
                </p>
              </div>
            </div>

            <div
              tabIndex={0}
              role="region"
              aria-labelledby={tableCaptionId}
              className="table-wrapper"
            >
              <table className="data-table">
                <caption id={tableCaptionId}>Segmented clusters with Unicode code points and UTF-8 byte offsets</caption>
                <thead>
                  <tr>
                    <th scope="col">Cluster #</th>
                    <th scope="col">Glyph</th>
                    <th scope="col">Unicode Code Points</th>
                    <th scope="col">CP Range</th>
                    <th scope="col">UTF-8 Byte Span</th>
                    <th scope="col">Bytes</th>
                  </tr>
                </thead>
                <tbody>
                  {result.clusters.map((cl) => (
                    <tr
                      key={cl.id}
                      className={selectedClusterId === cl.id ? 'row-diff' : undefined}
                      onClick={() => setSelectedClusterId(cl.id)}
                      style={{ cursor: 'pointer' }}
                    >
                      <th scope="row">#{cl.id}</th>
                      <td style={{ fontFamily: 'var(--font-kannada)', fontSize: '1.1rem', fontWeight: 600 }}>
                        {cl.text === ' ' ? '␣' : cl.text}
                      </td>
                      <td className="mono">{cl.codepoints_hex.join(' ')}</td>
                      <td className="mono">
                        [{cl.cp_start}, {cl.cp_end})
                      </td>
                      <td className="mono">
                        [{cl.byte_start}, {cl.byte_end})
                      </td>
                      <td className="mono">{cl.byte_len} B</td>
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

