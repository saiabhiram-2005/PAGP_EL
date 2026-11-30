import { useEffect, useId, useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, Microscope } from 'lucide-react';
import { api } from '../api';
import { ClusterStrip } from '../components/ClusterStrip';
import type { CompareResponse, EnvironmentResponse } from '../types';

interface InspectorPageProps {
  envData: EnvironmentResponse | null;
  text: string;
  onTextChange: (val: string) => void;
}

export function InspectorPage({ envData, text, onTextChange }: InspectorPageProps) {
  const [scriptProfile, setScriptProfile] = useState('kannada');
  const [onlyDisagreements, setOnlyDisagreements] = useState(false);
  const [data, setData] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const captionId = useId();

  const profiles = envData?.script_profiles ?? ['kannada', 'tamil'];
  const presets = envData?.presets ?? [];

  useEffect(() => {
    const timer = window.setTimeout(async () => {
      if (!text) {
        setData(null);
        return;
      }
      try {
        setError(null);
        const res = await api.compare({ text, script_profile: scriptProfile });
        setData(res);
      } catch (err) {
        setError(String(err));
      }
    }, 150);
    return () => window.clearTimeout(timer);
  }, [text, scriptProfile]);

  const uaxDiffSet = useMemo(() => new Set(data?.uax_diff_clusters ?? []), [data]);
  const indDiffSet = useMemo(() => new Set(data?.indic_diff_clusters ?? []), [data]);
  const visibleSteps = useMemo(() => {
    if (!data) return [];
    return onlyDisagreements ? data.steps.filter((s) => s.disagrees) : data.steps;
  }, [data, onlyDisagreements]);

  return (
    <>
      <section className="page-hero">
        <div>
          <h1>
            <Microscope size={22} aria-hidden="true" />
            Segmentation Inspector &amp; Difference Visualizer
          </h1>
          <p>
            Side-by-side boundary comparison across <strong>Unicode 17.0.0 UAX #29</strong>,{' '}
            <strong>ICU BreakIterator</strong>, and <strong>Indic Orthographic Akshara</strong> with
            exact per-code-point rule provenance.
          </p>
        </div>
      </section>

      <section className="card">
        <div className="controls-row">
          <div className="field" style={{ flex: '3 1 360px' }}>
            <label htmlFor="inspect-input">Text to Inspect</label>
            <input
              id="inspect-input"
              className="input"
              style={{ fontFamily: 'var(--font-kannada)', fontSize: '1.05rem' }}
              value={text}
              onChange={(e) => onTextChange(e.target.value)}
            />
          </div>
          <div className="field" style={{ flex: '0 1 180px' }}>
            <label htmlFor="inspect-profile">Indic Profile</label>
            <select
              id="inspect-profile"
              className="select"
              value={scriptProfile}
              onChange={(e) => setScriptProfile(e.target.value)}
            >
              {profiles.map((p) => (
                <option key={p} value={p}>
                  {p.charAt(0).toUpperCase() + p.slice(1)}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBlockStart: '0.75rem' }}>
          {presets.map((p) => (
            <button
              key={p.id}
              type="button"
              className="btn btn-chip"
              onClick={() => {
                onTextChange(p.text);
                if (p.id === 'tamil_ext') setScriptProfile('tamil');
                else if (scriptProfile === 'tamil') setScriptProfile('kannada');
              }}
            >
              {p.label}
            </button>
          ))}
        </div>
      </section>

      {error && (
        <div className="callout err" role="alert">
          {error}
        </div>
      )}

      {data && (
        <>
          <section className="metrics-grid">
            <div className="metric-tile">
              <span className="metric-label">UAX #29 Clusters</span>
              <span className="metric-value">{data.unicode_grapheme_clusters.length}</span>
              <span className="metric-sub">Normative Unicode 17.0.0</span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">Indic ({data.script_profile}) Aksharas</span>
              <span className="metric-value">{data.indic_akshara_clusters.length}</span>
              <span className="metric-sub">Orthographic syllables</span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">ICU BreakIterator</span>
              <span className="metric-value">
                {data.icu_clusters ? data.icu_clusters.length : 'N/A'}
              </span>
              <span className="metric-sub">
                {data.icu_clusters
                  ? `${data.icu_disagreement_indices.length} diffs vs UAX #29`
                  : 'ICU not detected'}
              </span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">UAX #29 vs Akshara Diffs</span>
              <span className="metric-value" style={{ color: data.disagreement_indices.length ? 'var(--amber)' : 'var(--emerald)' }}>
                {data.disagreement_indices.length}
              </span>
              <span className="metric-sub">Boundary disagreements</span>
            </div>
          </section>

          {data.icu_clusters && data.icu_disagreement_indices.length === 0 && (
            <div className="callout ok">
              <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
              <div>
                <strong>100% ICU Conformance:</strong> AksharaScan <code>unicode_grapheme</code> agrees
                with system <strong>ICU BreakIterator</strong> at every code point in this string.
              </div>
            </div>
          )}

          {data.disagreement_indices.length > 0 && (
            <div className="callout warn">
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
              <div>
                <strong>{data.disagreement_indices.length} boundary disagreement(s) highlighted in amber:</strong>{' '}
                In Unicode 17.0.0 <code>DerivedCoreProperties.txt</code>, Kannada Virama (<code>U+0CCD</code>)
                is assigned <code>InCB=Extend</code> rather than <code>InCB=Linker</code>, causing both
                standard UAX #29 and ICU to split Kannada conjuncts where <code>indic_akshara</code> keeps
                them intact.
              </div>
            </div>
          )}

          <section className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <div>
              <h2 className="card-title">1. Unicode 17.0.0 UAX #29 (unicode_grapheme)</h2>
              <ClusterStrip
                clusters={data.unicode_grapheme_clusters}
                highlightIndices={uaxDiffSet}
              />
            </div>

            {data.icu_clusters && (
              <div>
                <h2 className="card-title">2. ICU BreakIterator (Native C++ Reference)</h2>
                <ClusterStrip clusters={data.icu_clusters} highlightIndices={uaxDiffSet} />
              </div>
            )}

            <div>
              <h2 className="card-title">
                3. AksharaScan Indic Orthographic Akshara ({data.script_profile})
              </h2>
              <ClusterStrip
                clusters={data.indic_akshara_clusters}
                highlightIndices={indDiffSet}
              />
            </div>
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Per-Code-Point Rule Provenance</h2>
                <p className="card-subtitle">
                  Exact Unicode properties, automaton state transitions, and responsible rule for each scalar value.
                </p>
              </div>
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={onlyDisagreements}
                  onChange={(e) => setOnlyDisagreements(e.target.checked)}
                />
                <span>Show disagreements only ({data.disagreement_indices.length})</span>
              </label>
            </div>

            <div tabIndex={0} role="region" aria-labelledby={captionId} className="table-wrapper">
              <table className="data-table">
                <caption id={captionId}>
                  Per-code-point boundary provenance comparing UAX #29, ICU, and Indic Akshara
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Idx</th>
                    <th scope="col">Char</th>
                    <th scope="col">Code Point</th>
                    <th scope="col">Bytes</th>
                    <th scope="col">Unicode Name</th>
                    <th scope="col">GCB / InCB</th>
                    <th scope="col">UAX #29</th>
                    <th scope="col">ICU</th>
                    <th scope="col">Akshara</th>
                    <th scope="col">Akshara State</th>
                    <th scope="col">Akshara Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleSteps.map((s) => (
                    <tr key={s.index} className={s.disagrees ? 'row-diff' : undefined}>
                      <th scope="row">{s.index}</th>
                      <td style={{ fontFamily: 'var(--font-kannada)', fontSize: '1.1rem', fontWeight: 600 }}>
                        {s.char === ' ' ? '␣' : s.char === '\n' ? '↵' : s.char === '\r' ? '␍' : s.char}
                      </td>
                      <td className="mono">{s.codepoint_hex}</td>
                      <td className="mono">
                        {s.utf8_offset}..{s.utf8_offset + s.utf8_length}
                      </td>
                      <td>{s.unicode_name}</td>
                      <td className="mono">
                        {s.gcb_property} | {s.incb_property}
                      </td>
                      <td>
                        <span className={`badge-rule ${s.uax29_boundary ? 'badge-break' : 'badge-join'}`}>
                          {s.uax29_boundary ? '÷' : '×'} {s.uax29_rule}
                        </span>
                      </td>
                      <td className="mono">
                        {s.icu_boundary === null ? '—' : s.icu_boundary ? '÷' : '×'}
                      </td>
                      <td>
                        <span className={`badge-rule ${s.indic_boundary ? 'badge-break' : 'badge-join'}`}>
                          {s.indic_boundary ? '÷' : '×'} {s.indic_rule}
                        </span>
                      </td>
                      <td className="mono">{s.indic_state}</td>
                      <td style={{ whiteSpace: 'normal', minInlineSize: '240px', color: 'var(--text-secondary)' }}>
                        {s.indic_reason}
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

