import { useEffect, useState } from 'react';
import { Moon, Sun } from 'lucide-react';

function getSystemScheme(): 'dark' | 'light' {
  if (typeof window === 'undefined') return 'dark';
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function getStoredScheme(): 'dark' | 'light' | null {
  try {
    const val = localStorage.getItem('color-scheme');
    return val === 'dark' || val === 'light' ? val : null;
  } catch {
    return null;
  }
}

function applyMetaScheme(stored: 'dark' | 'light' | null) {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (meta) {
    meta.content = stored ?? 'light dark';
  }
}

export function ThemeToggle() {
  const [stored, setStored] = useState<'dark' | 'light' | null>(() => getStoredScheme());
  const [system, setSystem] = useState<'dark' | 'light'>(() => getSystemScheme());

  useEffect(() => {
    applyMetaScheme(stored);
  }, [stored]);

  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onMedia = () => setSystem(mq.matches ? 'dark' : 'light');
    mq.addEventListener('change', onMedia);

    const onStorage = (ev: StorageEvent) => {
      if (ev.key === 'color-scheme') {
        setStored(ev.newValue === 'dark' || ev.newValue === 'light' ? ev.newValue : null);
      }
    };
    window.addEventListener('storage', onStorage);
    return () => {
      mq.removeEventListener('change', onMedia);
      window.removeEventListener('storage', onStorage);
    };
  }, []);

  const rendered = stored ?? system;

  const handleToggle = () => {
    const target: 'dark' | 'light' = rendered === 'dark' ? 'light' : 'dark';
    const currentSys = getSystemScheme();
    if (target === currentSys) {
      try {
        localStorage.removeItem('color-scheme');
      } catch {
        // ignore blocked storage
      }
      setStored(null);
    } else {
      try {
        localStorage.setItem('color-scheme', target);
      } catch {
        // ignore blocked storage
      }
      setStored(target);
    }
  };

  return (
    <button
      type="button"
      className="icon-btn"
      onClick={handleToggle}
      aria-label={rendered === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
      title={
        stored
          ? `Pinned ${rendered} (click to follow system)`
          : `Following system (${rendered})`
      }
    >
      {rendered === 'dark' ? <Sun size={16} aria-hidden="true" /> : <Moon size={16} aria-hidden="true" />}
    </button>
  );
}

