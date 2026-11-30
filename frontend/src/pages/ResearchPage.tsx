import { useEffect, useState } from 'react';
import { BookOpen, CheckCircle2, Download, ShieldCheck } from 'lucide-react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { api } from '../api';
import type { DifferentialResponse, EnvironmentResponse, ResearchDoc } from '../types';

interface ResearchPageProps {
  envData: EnvironmentResponse | null;
}

export function ResearchPage({ envData }: ResearchPageProps) {
  const [docs, setDocs] = useState<ResearchDoc[]>([]);
  const [activeDocId, setActiveDocId] = useState<string>('literature');
  const [fuzzCount, setFuzzCount] = useState(60);
  const [diffRunning, setDiffRunning] = useState(false);
  const [diffResult, setDiffResult] = useState<DifferentialResponse | null>(null);

  useEffect(() => {
    api
      .getDocs()
      .then((res) => {
        setDocs(res.docs);
        if (res.docs.length) setActiveDocId(res.docs[0].id);
      })
      .catch(() => {});
  }, []);

  const runDiff = async () => {
    setDiffRunning(true);
    try {
      const res = await api.runDifferential(fuzzCount);
      setDiffResult(res);
    } finally {
      setDiffRunning(false);
    }
  };

  const exportEnv = () => {
    if (!envData) return;
    const blob = new Blob([JSON.stringify(envData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'aksharascan_environment.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const activeDoc = docs.find((d) => d.id === activeDocId) ?? docs[0] ?? null;

  return (
    <>
      <section className="page-hero">
        <div>
          <h1>
            <BookOpen size={22} aria-hidden="true" />
            Research, Literature &amp; Reproducibility
          </h1>
          <p>
            Verified literature review, formal monoid proofs, PAGP syllabus mapping, Kannada
            rulebook, dataset licenses, experiment log, and live differential testing.
          </p>
        </div>
        <button type="button" className="btn" onClick={exportEnv} disabled={!envData}>
          <Download size={15} aria-hidden="true" />
          Export Environment JSON
        </button>
      </section>

      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <ShieldCheck size={18} aria-hidden="true" />
              Live Differential Verification Harness
            </h2>
            <p className="card-subtitle">
              Compares ICU BreakIterator, CPU Reference, JIT Serial, Parallel-Prefix CPU (chunks 1,
              3, 7), Algorithmic GPU Pipeline, and Boundary-Aware Streaming across adversarial and
              randomized Unicode inputs.
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
            <label htmlFor="fuzz-slider" style={{ fontSize: '0.8rem', fontWeight: 600 }}>
              Random cases / mode: {fuzzCount}
            </label>
            <input
              id="fuzz-slider"
              type="range"
              min={20}
              max={200}
              step={20}
              value={fuzzCount}
              onChange={(e) => setFuzzCount(Number(e.target.value))}
            />
            <button
              type="button"
              className="btn btn-primary"
              disabled={diffRunning}
              onClick={() => void runDiff()}
            >
              <ShieldCheck size={15} aria-hidden="true" />
              {diffRunning ? 'Verifying…' : 'Run Verification'}
            </button>
          </div>
        </div>

        {diffResult && (
          <div className={`callout ${diffResult.passed ? 'ok' : 'err'}`}>
            <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
            <div>
              <strong>{diffResult.passed ? 'ALL DIFFERENTIAL CHECKS PASSED (0 Discrepancies)' : 'Failures Detected'}</strong>
              <div style={{ fontSize: '0.82rem', marginTop: '0.25rem' }}>
                <code>unicode_grapheme</code>: {diffResult.unicode_grapheme.cases_tested} cases ·{' '}
                {diffResult.unicode_grapheme.failure_count} failures (engines:{' '}
                {diffResult.unicode_grapheme.engines_compared.join(', ')})
                <br />
                <code>indic_akshara (kannada)</code>: {diffResult.indic_akshara.cases_tested} cases ·{' '}
                {diffResult.indic_akshara.failure_count} failures
              </div>
            </div>
          </div>
        )}
      </section>

      <section className="card">
        <div
          role="tablist"
          aria-label="Research and architecture documents"
          className="tablist"
          onKeyDown={(e) => {
            if (!docs.length) return;
            const curIdx = docs.findIndex((d) => d.id === activeDoc?.id);
            let nextIdx = -1;
            if (e.key === 'ArrowRight') nextIdx = (curIdx + 1) % docs.length;
            else if (e.key === 'ArrowLeft') nextIdx = (curIdx - 1 + docs.length) % docs.length;
            else if (e.key === 'Home') nextIdx = 0;
            else if (e.key === 'End') nextIdx = docs.length - 1;
            if (nextIdx >= 0) {
              e.preventDefault();
              const nextDoc = docs[nextIdx];
              setActiveDocId(nextDoc.id);
              const btn = document.getElementById(`doc-tab-${nextDoc.id}`);
              btn?.focus();
              btn?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
            }
          }}
        >
          {docs.map((doc) => (
            <button
              key={doc.id}
              type="button"
              role="tab"
              id={`doc-tab-${doc.id}`}
              className="tab-btn"
              tabIndex={activeDoc?.id === doc.id ? 0 : -1}
              aria-selected={activeDoc?.id === doc.id}
              onClick={(e) => {
                setActiveDocId(doc.id);
                e.currentTarget.scrollIntoView({ block: 'nearest', inline: 'nearest' });
              }}
            >
              {doc.title}
            </button>
          ))}
        </div>

        {activeDoc && (
          <div role="tabpanel" aria-labelledby={`doc-tab-${activeDoc.id}`}>
            <div className="tabpanel-inner">
              <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
                Source file: <code>{activeDoc.path}</code>
              </div>
              <article className="markdown-prose">
                <Markdown remarkPlugins={[remarkGfm]}>{activeDoc.content}</Markdown>
              </article>
            </div>
          </div>
        )}
      </section>
    </>
  );
}

