import type { ClusterItem } from '../types';

export function formatVisibleGlyph(text: string): string {
  if (text === ' ') return '␣';
  if (text === '\n') return '↵ LF';
  if (text === '\r') return '↵ CR';
  if (text === '\r\n') return '↵ CRLF';
  if (text === '\t') return '⇥';
  return text.replaceAll('\u200d', '⟨ZWJ⟩').replaceAll('\u200c', '⟨ZWNJ⟩');
}

interface ClusterStripProps {
  clusters: Array<string | ClusterItem>;
  highlightIndices?: Set<number>;
  selectedId?: number | null;
  onSelect?: (index: number) => void;
  maxChips?: number;
}

export function ClusterStrip({
  clusters,
  highlightIndices,
  selectedId = null,
  onSelect,
  maxChips = 350,
}: ClusterStripProps) {
  const shown = clusters.slice(0, maxChips);

  return (
    <div className="cluster-strip" role="list" aria-label="Segmented clusters">
      {shown.map((item, idx) => {
        const text = typeof item === 'string' ? item : item.text;
        const meta =
          typeof item === 'string'
            ? `#${idx} · ${Array.from(item).length}cp`
            : `#${item.id} · ${item.byte_start}:${item.byte_end}B`;
        const isDiff = highlightIndices?.has(idx) ?? false;
        const isSelected = selectedId === idx;
        const cls = [
          'cluster-chip',
          isDiff ? 'diff' : idx % 2 === 1 ? 'alt' : '',
          isSelected ? 'selected' : '',
        ]
          .filter(Boolean)
          .join(' ');

        return (
          <button
            key={idx}
            type="button"
            role="listitem"
            className={cls}
            onClick={() => onSelect?.(idx)}
            title={
              typeof item === 'string'
                ? `Cluster #${idx}: ${text}`
                : `Cluster #${item.id} | ${item.codepoints_hex.join(' ')} | UTF-8 [${item.byte_start}, ${item.byte_end})`
            }
          >
            <span className="cluster-glyph">{formatVisibleGlyph(text)}</span>
            <span className="cluster-meta">{meta}</span>
          </button>
        );
      })}
      {clusters.length > maxChips && (
        <span className="cluster-chip">
          <span className="cluster-meta">+{clusters.length - maxChips} more</span>
        </span>
      )}
    </div>
  );
}

