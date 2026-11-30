import {
  Activity,
  BookOpen,
  Cpu,
  Microscope,
  Sparkles,
} from 'lucide-react';
import type { HardwareEnvironment } from '../types';
import { ThemeToggle } from './ThemeToggle';

export type PageId = 'playground' | 'performance' | 'inspector' | 'architecture' | 'research';

export const NAV_ITEMS: Array<{ id: PageId; label: string; icon: typeof Sparkles }> = [
  { id: 'playground', label: 'Playground', icon: Sparkles },
  { id: 'inspector', label: 'Segmentation Inspector', icon: Microscope },
  { id: 'performance', label: 'Performance Lab', icon: Activity },
  { id: 'architecture', label: 'Architecture & Advisor', icon: Cpu },
  { id: 'research', label: 'Research & Docs', icon: BookOpen },
];

interface SidebarNavProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  env: HardwareEnvironment | null;
  version: string;
}

export function SidebarNav({ activePage, onNavigate, env, version }: SidebarNavProps) {
  const gpuAvailable = env?.gpu.available ?? false;

  return (
    <>
      {/* Mobile / Narrow Header */}
      <header className="mobile-topbar">
        <div className="mobile-topbar-row">
          <div className="brand-id">
            <div className="brand-mark" aria-hidden="true">
              ಅ
            </div>
            <div>
              <div className="brand-title">AksharaScan</div>
              <div className="brand-sub">v{version} · Unicode 17.0</div>
            </div>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span className={`status-pill ${gpuAvailable ? 'ok' : 'warn'}`}>
              <span className="dot" aria-hidden="true" />
              {gpuAvailable ? 'CUDA' : 'CPU Mode'}
            </span>
            <ThemeToggle />
          </div>
        </div>
        <nav className="mobile-nav-strip" aria-label="Primary">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              className="nav-item-btn"
              aria-current={activePage === id ? 'page' : undefined}
              onClick={() => onNavigate(id)}
            >
              <Icon size={15} aria-hidden="true" />
              <span>{label}</span>
            </button>
          ))}
        </nav>
      </header>

      {/* Desktop Sidebar */}
      <aside className="sidebar">
        <div className="brand-block">
          <div className="brand-id">
            <div className="brand-mark" aria-hidden="true">
              ಅ
            </div>
            <div>
              <div className="brand-title">AksharaScan</div>
              <div className="brand-sub">v{version} · Indic GPU Engine</div>
            </div>
          </div>
          <ThemeToggle />
        </div>

        <nav className="primary-nav" aria-label="Primary">
          <ul>
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
              <li key={id}>
                <button
                  type="button"
                  className="nav-item-btn"
                  aria-current={activePage === id ? 'page' : undefined}
                  onClick={() => onNavigate(id)}
                >
                  <Icon size={17} aria-hidden="true" />
                  <span>{label}</span>
                </button>
              </li>
            ))}
          </ul>
        </nav>

        <div className="sidebar-footer">
          <div className="hw-card" aria-label="Detected hardware status">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontWeight: 600, fontSize: '0.78rem' }}>Runtime Hardware</span>
              <span className={`status-pill ${gpuAvailable ? 'ok' : 'warn'}`}>
                <span className="dot" aria-hidden="true" />
                {gpuAvailable ? 'CUDA Active' : 'CPU Only'}
              </span>
            </div>
            {env ? (
              <>
                <div className="hw-row">
                  <span>CPU</span>
                  <strong>{env.cpu_brand}</strong>
                </div>
                <div className="hw-row">
                  <span>Cores / RAM</span>
                  <strong>
                    {env.cpu_cores_logical}T · {env.ram_gb} GB
                  </strong>
                </div>
                <div className="hw-row">
                  <span>GPU</span>
                  <strong>{env.gpu.available ? env.gpu.name : 'Unavailable'}</strong>
                </div>
                <div className="hw-row">
                  <span>ICU Oracle</span>
                  <strong>{env.icu.available ? `ICU ${env.icu.version}` : 'N/A'}</strong>
                </div>
                <div className="hw-row">
                  <span>StringZilla</span>
                  <strong>{env.stringzilla_version ?? 'N/A'}</strong>
                </div>
                <div className="hw-row">
                  <span>Numba / Py</span>
                  <strong>
                    {env.numba_version} / {env.python_version}
                  </strong>
                </div>
              </>
            ) : (
              <div className="hw-row">
                <span>Probing runtime…</span>
              </div>
            )}
          </div>
        </div>
      </aside>
    </>
  );
}

