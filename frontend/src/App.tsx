import { Suspense, lazy, useEffect, useState } from 'react';
import { api } from './api';
import { SidebarNav, type PageId } from './components/SidebarNav';
import { PlaygroundPage } from './pages/PlaygroundPage';
import type { EnvironmentResponse } from './types';

const InspectorPage = lazy(() =>
  import('./pages/InspectorPage').then((m) => ({ default: m.InspectorPage }))
);
const PerformanceLabPage = lazy(() =>
  import('./pages/PerformanceLabPage').then((m) => ({ default: m.PerformanceLabPage }))
);
const ArchitecturePage = lazy(() =>
  import('./pages/ArchitecturePage').then((m) => ({ default: m.ArchitecturePage }))
);
const ResearchPage = lazy(() =>
  import('./pages/ResearchPage').then((m) => ({ default: m.ResearchPage }))
);

const INITIAL_TEXT =
  'ಕನ್ನಡ ಭಾಷೆ ಮತ್ತು ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಶ್ರೀಮಂತ ಸಂಸ್ಕೃತಿ. ಸ್ತ್ರೀ, ಕ್ಷತ್ರಿಯ, ವಿದ್ಯಾರ್ಥಿ, ಸ್ವಾತಂತ್ರ್ಯ!';

export function App() {
  const [page, setPage] = useState<PageId>('playground');
  const [sharedText, setSharedText] = useState<string>(INITIAL_TEXT);
  const [envData, setEnvData] = useState<EnvironmentResponse | null>(null);
  const [apiDown, setApiDown] = useState(false);

  useEffect(() => {
    api
      .getEnvironment()
      .then((res) => {
        setEnvData(res);
        setApiDown(false);
      })
      .catch(() => setApiDown(true));
  }, []);

  return (
    <div className="app-shell">
      <SidebarNav
        activePage={page}
        onNavigate={setPage}
        env={envData?.environment ?? null}
        version={envData?.version ?? '0.1.0'}
      />

      <main className="main-workspace">
        {apiDown && (
          <div className="callout err" role="alert">
            <div>
              <strong>FastAPI Backend Unreachable:</strong> Start the AksharaScan API server with{' '}
              <code>.venv/bin/uvicorn aksharascan.server:app --reload --port 8042</code> and reload.
            </div>
          </div>
        )}

        {page === 'playground' && (
          <PlaygroundPage
            envData={envData}
            text={sharedText}
            onTextChange={setSharedText}
            onOpenInspector={() => setPage('inspector')}
          />
        )}

        <Suspense
          fallback={
            <div className="card" style={{ color: 'var(--text-secondary)', fontSize: '0.88rem' }}>
              Loading workspace module…
            </div>
          }
        >
          {page === 'inspector' && (
            <InspectorPage
              envData={envData}
              text={sharedText}
              onTextChange={setSharedText}
            />
          )}
          {page === 'performance' && <PerformanceLabPage envData={envData} />}
          {page === 'architecture' && <ArchitecturePage envData={envData} />}
          {page === 'research' && <ResearchPage envData={envData} />}
        </Suspense>
      </main>
    </div>
  );
}

export default App;
