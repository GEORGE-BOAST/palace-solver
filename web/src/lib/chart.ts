import data from '../data/setup-matrix.json';

export interface SetupChart {
  deals: number;
  samples: number;
  /** gain[x][y]: points of win chance from putting x face-up and keeping y, versus the reverse */
  gain: number[][];
  se: number[][];
  /** deals in which the pair could be compared */
  n: number[][];
  /** deals that contained the rank / where the best choice put it face-up */
  held: number[];
  up: number[];
}

export function setupChart(players: number): SetupChart | undefined {
  return (data.players as Record<string, SetupChart>)[String(players)];
}

/** Average gain of a rank over every other rank it was compared with. */
export function rankScores(c: SetupChart): number[] {
  return c.gain.map((row, x) => {
    const others = row.filter((_, y) => y !== x && c.n[x]![y]! > 0);
    return others.length ? others.reduce((a, b) => a + b, 0) / others.length : 0;
  });
}

/** Ranks from best face-up card to worst. */
export function priorityOrder(c: SetupChart): number[] {
  const s = rankScores(c);
  return s.map((_, r) => r).toSorted((a, b) => s[b]! - s[a]!);
}

/** Colour step for a gain: -4..4 (0 = no real difference). Fixed thresholds in points. */
export function gainStep(gain: number, se: number): number {
  const a = Math.abs(gain);
  if (a < 1 || a < 2 * se) return 0;
  const step = a < 3 ? 1 : a < 7 ? 2 : a < 12 ? 3 : 4;
  return gain > 0 ? step : -step;
}

export function signed(v: number, digits = 1): string {
  const text = Math.abs(v).toFixed(digits);
  if (Number(text) === 0) return '0';
  return `${v > 0 ? '+' : '−'}${text}`;
}
