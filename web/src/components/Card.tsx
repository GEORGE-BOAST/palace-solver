import type { ReactNode } from 'react';
import type { RankCounts } from '../engine/types';
import { groups, rankName, specialNote, suitFor } from '../lib/cards';

export type CardSize = 'xs' | 'sm' | 'md' | 'lg';
const sizeClass = (size: CardSize) => (size === 'md' ? '' : ` pcard-${size}`);

interface CardProps {
  rank: number;
  /** which copy of the rank this is: only changes the decorative suit */
  copy?: number;
  size?: CardSize;
  selected?: boolean;
  onClick?: () => void;
  testId?: string;
}

export function Card({ rank, copy = 0, size = 'md', selected, onClick, testId }: CardProps) {
  const suit = suitFor(rank, copy);
  const note = specialNote(rank);
  const cls = `pcard${sizeClass(size)}${suit.red ? ' red' : ''}`;
  const inner = (
    <>
      <span className="corner">{rankName(rank)}</span>
      <span className="pip" aria-hidden="true">
        {suit.glyph}
      </span>
      {note && <span className="tag" aria-hidden="true" />}
    </>
  );
  if (onClick) {
    return (
      <button
        type="button"
        className={cls}
        aria-pressed={selected ?? false}
        aria-label={rankName(rank)}
        title={note}
        onClick={onClick}
        data-testid={testId}
        data-rank={rank}
      >
        {inner}
      </button>
    );
  }
  return (
    <span className={cls} role="img" aria-label={rankName(rank)} title={note} data-rank={rank}>
      {inner}
    </span>
  );
}

export function CardBack({
  size = 'md',
  count,
  label,
}: {
  size?: CardSize;
  count?: number;
  label?: string;
}) {
  return (
    <span
      className={`pcard back${sizeClass(size)}`}
      role="img"
      aria-label={label ?? 'face-down card'}
    >
      {count !== undefined && <span className="count">{count}</span>}
    </span>
  );
}

export function EmptySlot({ size = 'md', children }: { size?: CardSize; children?: ReactNode }) {
  return (
    <span className={`pcard ghost${sizeClass(size)}`} aria-hidden="true">
      {children}
    </span>
  );
}

/** Face-up cards from rank counts: copies of a rank overlap, ranks sit apart. */
export function CardRow({
  counts,
  size = 'md',
  empty,
}: {
  counts: RankCounts;
  size?: CardSize;
  empty?: ReactNode;
}) {
  const gs = groups(counts);
  if (gs.length === 0) return <>{empty ?? null}</>;
  return (
    <div className="flex flex-wrap gap-1">
      {gs.map(([rank, n]) => (
        <div key={rank} className={`fan${size === 'xs' ? ' fan-xs' : ''}`}>
          {Array.from({ length: n }, (_, k) => (
            <Card key={k} rank={rank} copy={k} size={size} />
          ))}
        </div>
      ))}
    </div>
  );
}

export function BackRow({ n, size = 'md', label }: { n: number; size?: CardSize; label: string }) {
  if (n === 0) return null;
  return (
    <div className={`fan${size === 'xs' ? ' fan-xs' : ''}`} role="img" aria-label={`${n} ${label}`}>
      {Array.from({ length: Math.min(n, 3) }, (_, k) => (
        <CardBack key={k} size={size} count={k === Math.min(n, 3) - 1 && n > 3 ? n : undefined} />
      ))}
    </div>
  );
}
