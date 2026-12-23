import { RANK_NAMES, type RankCounts } from '../engine/types';

const SUITS = ['♠', '♥', '♣', '♦'] as const;

/** Suits are decoration only (the game is played by rank), but each copy gets its own. */
export function suitFor(rank: number, copy: number): { glyph: string; red: boolean } {
  const i = (rank + copy) % 4;
  return { glyph: SUITS[i]!, red: i % 2 === 1 };
}

export const rankName = (rank: number) => RANK_NAMES[rank] ?? '?';

/** What a special rank does under the house rules (shown as a tooltip). */
export function specialNote(rank: number): string | undefined {
  switch (rank) {
    case 0:
      return '2 resets the pile: plays on anything, anything plays on it';
    case 1:
      return '3 is invisible: plays on anything, the next player must beat the card under it';
    case 5:
      return '7: the next player must play 7 or lower';
    case 8:
      return '10 burns the pile: plays on anything, you go again';
    default:
      return undefined;
  }
}

export const total = (c: RankCounts) => c.reduce((a, b) => a + b, 0);

/** [[rank, count], ...] for ranks that are present, low to high. */
export function groups(c: RankCounts): [number, number][] {
  const out: [number, number][] = [];
  c.forEach((n, r) => {
    if (n > 0) out.push([r, n]);
  });
  return out;
}

/** One entry per card, low to high. */
export function expand(c: RankCounts): number[] {
  return c.flatMap((n, r) => Array.from({ length: n }, () => r));
}

export function cardsText(c: RankCounts): string {
  const v = expand(c).map(rankName);
  return v.length ? v.join(' ') : '-';
}
