/**
 * One-hue scale for the Study grids, dark to bright: brighter = higher value. The two
 * brightest steps carry dark text, the rest white, so every cell's number keeps a
 * contrast of at least 4.5:1 against its own background.
 */
const STEPS = ['#1b2531', '#1e3350', '#22436d', '#27548b', '#2c66aa', '#4f93e0', '#7db6f5'];
const DARK_TEXT_FROM = 5;

export const HEAT_STEPS = STEPS.length;
export const HEAT_COLOURS: readonly string[] = STEPS;
/** background for cells with no value yet */
export const HEAT_EMPTY = '#20262a';

/** Step for a value between `lo` and `hi`. */
export function heatStep(value: number, lo: number, hi: number): number {
  const t = (value - lo) / (hi - lo + 1e-9);
  return Math.max(0, Math.min(STEPS.length - 1, Math.floor(STEPS.length * t)));
}

export function heatStyle(step: number | null): { backgroundColor: string; color: string } {
  if (step === null) return { backgroundColor: HEAT_EMPTY, color: '#ffffff' };
  return { backgroundColor: STEPS[step]!, color: step >= DARK_TEXT_FROM ? '#06121f' : '#ffffff' };
}
