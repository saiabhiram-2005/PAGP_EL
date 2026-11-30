import { useEffect, useId, useState } from 'react';
import { Cpu, Gauge, Layers, Play } from 'lucide-react';
import { api } from '../api';
import type { AutomatonResponse, DiagnoseResponse, EnvironmentResponse } from '../types';

interface ArchitecturePageProps {
  envData: EnvironmentResponse | null;
}

const PIPELINE_STAGES = [
  {
    num: 'Stage 01 · H2D',
    title: 'Raw UTF-8 Transfer',
    desc: 'Copies raw UTF-8 bytes directly (up to 4× less H2D traffic than host-decoded int32 code points).',
  },
  {
    num: 'Stage 02 · Kernel 1A',
    title: 'Self-Sync UTF-8 + 36.2 KB LUT',
    desc: 'Aligns chunks via (b & 0xC0) != 0x80 and classifies via branchless 2-stage L2-resident table.',
  },
  {
    num: 'Stage 03 · Kernel 1B',
    title: 'uint64 Chunk Summary + Fast-Path',
    desc: 'Collapses constant-resetting symbols to 1-op scalar state; falls back to full 16-lane uint64 monoid.',
  },
  {
    num: 'Stage 04 · Kernel 1C + 2',
    title: 'Hierarchical Blelloch Scan',
    desc: 'Shared-memory up/down-sweep over non-commutative (uint64, ∘) paired with int32 code-point offsets.',
  },
  {
    num: 'Stage 05 · Kernel 3',
    title: 'Fused Local DFA Segmentation',
    desc: 'Applies exact incoming state s_in = apply(prefix, SOT), emits boundaries & intra-block cluster sums.',
  },
  {
    num: 'Stage 06 · Kernel 4 + 5',
    title: 'Cluster-ID Scan & Offset Scatter',
    desc: 'Blelloch (or CuPy cumsum) scans block counts and scatters exact cluster_ids & UTF-8 byte offsets.',
  },
];

export function ArchitecturePage({ envData }: ArchitecturePageProps) {
  const [monoidMode, setMonoidMode] = useState<'indic_akshara' | 'unicode_grapheme'>('indic_akshara');
  const [automaton, setAutomaton] = useState<AutomatonResponse | null>(null);
  const [selectedSym, setSelectedSym] = useState<number | null>(null);

  // Advisor state
  const [advDist, setAdvDist] = useState('kannada_conjuncts');
  const [advSize, setAdvSize] = useState('100KB');
  const [advBackend, setAdvBackend] = useState('auto');
  const [advChunk, setAdvChunk] = useState(16384);
  const [diag, setDiag] = useState<DiagnoseResponse | null>(null);
  const [diagLoading, setDiagLoading] = useState(false);

  const monoidCaptionId = useId();
  const gpuAvailable = envData?.environment.gpu.available ?? false;

  useEffect(() => {
    api
      .getAutomaton(monoidMode, 'kannada')
      .then((res) => {
        setAutomaton(res);
        setSelectedSym(null);
      })
      .catch(() => {});
  }, [monoidMode]);

  const runAdvisor = async () => {
    setDiagLoading(true);
    try {
      const res = await api.diagnose({
        distribution: advDist,
        size_label: advSize,
        mode: 'indic_akshara',
        script_profile: 'kannada',
        backend: advBackend,
        chunk_size: advChunk,
      });
      setDiag(res);
    } finally {
      setDiagLoading(false);
    }
  };

  useEffect(() => {
    void runAdvisor();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const inspectedSymbol =
    selectedSym !== null && automaton
      ? automaton.symbols.find((s) => s.id === selectedSym) ?? null
      : null;

  return (
    <>
      <section className="page-hero">
        <div>
          <h1>
            <Cpu size={22} aria-hidden="true" />
            Architecture, 64-Bit Monoid &amp; Performance Advisor
          </h1>
          <p>
            Explore the 5-launch CUDA parallel-prefix pipeline, run the live measured-vs-estimated
            Performance Advisor, and inspect the bit-packed <code>uint64</code> automaton tables.
          </p>
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <Layers size={18} aria-hidden="true" />
              Parallel-Prefix GPU Pipeline (Work-Efficient O(N), Depth O(B + log N/B))
            </h2>
            <p className="card-subtitle">
              5 kernel launches process up to 16 MB end-to-end with reusable device buffer pooling.
            </p>
          </div>
        </div>
        <div className="pipeline-grid">
          {PIPELINE_STAGES.map((st) => (
            <div key={st.num} className="pipeline-stage">
              <span className="stage-num">{st.num}</span>
              <span className="stage-title">{st.title}</span>
              <span className="stage-desc">{st.desc}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <Gauge size={18} aria-hidden="true" />
              Live Performance Advisor (Measured vs. Analytical Estimates)
            </h2>
            <p className="card-subtitle">
              Strictly separates directly measured execution counters from analytical estimates.
            </p>
          </div>
          {diag && (
            <span className="status-pill info">
              Bottleneck: {diag.bottleneck}
            </span>
          )}
        </div>

        <div className="controls-row" style={{ marginBlockEnd: '1rem' }}>
          <div className="field">
            <label htmlFor="adv-dist">Workload Distribution</label>
            <select
              id="adv-dist"
              className="select"
              value={advDist}
              onChange={(e) => setAdvDist(e.target.value)}
            >
              {(envData?.distributions ?? ['kannada_conjuncts', 'pure_kannada', 'pure_ascii', 'adversarial']).map(
                (d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                )
              )}
            </select>
          </div>
          <div className="field">
            <label htmlFor="adv-size">Payload Size</label>
            <select
              id="adv-size"
              className="select"
              value={advSize}
              onChange={(e) => setAdvSize(e.target.value)}
            >
              {['1KB', '10KB', '100KB', '1MB', '10MB'].map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="adv-backend">Backend</label>
            <select
              id="adv-backend"
              className="select"
              value={advBackend}
              onChange={(e) => setAdvBackend(e.target.value)}
            >
              <option value="auto">Adaptive (auto)</option>
              <option value="cpu_optimized_serial">cpu_optimized_serial</option>
              <option value="cpu_optimized_parallel">cpu_optimized_parallel</option>
              <option value="cpu_reference">cpu_reference</option>
              {gpuAvailable && <option value="gpu_prefix">gpu_prefix</option>}
              {gpuAvailable && <option value="gpu_naive">gpu_naive</option>}
            </select>
          </div>
          <div className="field">
            <label htmlFor="adv-chunk">Chunk Size (bytes)</label>
            <select
              id="adv-chunk"
              className="select"
              value={advChunk}
              onChange={(e) => setAdvChunk(Number(e.target.value))}
            >
              {[256, 1024, 4096, 16384, 65536, 131072].map((cs) => (
                <option key={cs} value={cs}>
                  {cs.toLocaleString()} B
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            className="btn btn-primary"
            disabled={diagLoading}
            onClick={() => void runAdvisor()}
          >
            <Play size={15} aria-hidden="true" />
            {diagLoading ? 'Probing…' : 'Diagnose'}
          </button>
        </div>

        {diag && (
          <>
            <div className="grid-2">
              <div>
                <h3 style={{ fontSize: '0.84rem', margin: '0 0 0.45rem', color: 'var(--emerald)' }}>
                  Directly Measured Metrics ({diag.backend_used})
                </h3>
                <pre className="json-box">{JSON.stringify(diag.measured, null, 2)}</pre>
              </div>
              <div>
                <h3 style={{ fontSize: '0.84rem', margin: '0 0 0.45rem', color: 'var(--amber)' }}>
                  Analytical Estimates (Clearly Separated)
                </h3>
                <pre className="json-box">{JSON.stringify(diag.estimated, null, 2)}</pre>
              </div>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', marginBlockStart: '0.85rem' }}>
              {diag.recommendations.map((rec, i) => (
                <div key={i} className="callout info">
                  {rec}
                </div>
              ))}
            </div>
          </>
        )}
      </section>

      {envData && (
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Detected Hardware &amp; Software Environment</h2>
              <p className="card-subtitle">
                Live runtime snapshot reported directly by the host machine (zero hardcoded hardware metrics).
              </p>
            </div>
            <span className={`status-pill ${gpuAvailable ? 'ok' : 'warn'}`}>
              <span className="dot" aria-hidden="true" />
              {gpuAvailable ? envData.environment.gpu.name : 'CUDA GPU Unavailable'}
            </span>
          </div>
          <pre className="json-box">{JSON.stringify(envData.environment, null, 2)}</pre>
        </section>
      )}

      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">16-State uint64 Transformation Monoid Inspector</h2>
            {automaton && (
              <p className="card-subtitle">
                States: <strong>{automaton.num_states}</strong> · Symbols:{' '}
                <strong>{automaton.num_symbols}</strong> · Fast-Path Constant Symbols:{' '}
                <strong>
                  {automaton.constant_symbol_count}/{automaton.num_symbols}
                </strong>{' '}
                · Two-Stage LUT: <strong>{(automaton.lut_bytes / 1024).toFixed(1)} KB</strong> (
                {automaton.stage2_pages} deduplicated pages)
              </p>
            )}
          </div>
          <div style={{ display: 'flex', gap: '0.4rem' }}>
            <button
              type="button"
              className={`btn btn-chip ${monoidMode === 'indic_akshara' ? 'active' : ''}`}
              onClick={() => setMonoidMode('indic_akshara')}
            >
              Kannada Akshara (16 states)
            </button>
            <button
              type="button"
              className={`btn btn-chip ${monoidMode === 'unicode_grapheme' ? 'active' : ''}`}
              onClick={() => setMonoidMode('unicode_grapheme')}
            >
              Unicode UAX #29 (13 states)
            </button>
          </div>
        </div>

        {inspectedSymbol && automaton && (
          <div className="callout info" style={{ marginBlockEnd: '0.85rem' }}>
            <div>
              <strong>
                Symbol #{inspectedSymbol.id} ({inspectedSymbol.name})
              </strong>{' '}
              — packed register <code>{inspectedSymbol.packed_hex}</code>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginBlockStart: '0.45rem' }}>
                {inspectedSymbol.transitions.map((dst, src) => (
                  <span key={src} className="badge-rule">
                    {automaton.state_names[src]} → {automaton.state_names[dst]}
                  </span>
                ))}
              </div>
            </div>
          </div>
        )}

        {automaton && (
          <div tabIndex={0} role="region" aria-labelledby={monoidCaptionId} className="table-wrapper">
            <table className="data-table">
              <caption id={monoidCaptionId}>
                Packed 64-bit transition functions for each symbol in the automaton
              </caption>
              <thead>
                <tr>
                  <th scope="col">ID</th>
                  <th scope="col">Symbol Class</th>
                  <th scope="col">Packed uint64 (16 × 4-bit Nibbles)</th>
                  <th scope="col">Synchronizing Fast-Path</th>
                  <th scope="col">Output Vector T(0..|Q|-1)</th>
                </tr>
              </thead>
              <tbody>
                {automaton.symbols.map((sym) => (
                  <tr
                    key={sym.id}
                    className={selectedSym === sym.id ? 'row-diff' : undefined}
                    onClick={() => setSelectedSym((prev) => (prev === sym.id ? null : sym.id))}
                    style={{ cursor: 'pointer' }}
                  >
                    <th scope="row">{sym.id}</th>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {sym.name}
                    </td>
                    <td className="mono">{sym.packed_hex}</td>
                    <td>
                      {sym.is_constant ? (
                        <span className="badge-rule badge-join">
                          Constant → {sym.constant_target}
                        </span>
                      ) : (
                        <span className="badge-rule badge-break">16-lane compose</span>
                      )}
                    </td>
                    <td className="mono">[{sym.transitions.join(', ')}]</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}

