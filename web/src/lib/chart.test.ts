import { describe, expect, it } from 'vitest';
import { gainStep, priorityOrder, rankScores, setupChart, signed } from './chart';

describe('face-up chart data', () => {
  it('covers 2, 3 and 4 players with an antisymmetric matrix', () => {
    for (const players of [2, 3, 4]) {
      const c = setupChart(players)!;
      expect(c.deals).toBeGreaterThanOrEqual(1000);
      for (let x = 0; x < 13; x++) {
        expect(c.n[x]![x]).toBe(0);
        for (let y = 0; y < 13; y++) {
          expect(c.gain[x]![y]! + c.gain[y]![x]!).toBeCloseTo(0, 1);
          if (x !== y) expect(c.n[x]![y]).toBeGreaterThan(30);
        }
      }
      // the clearest result of the solver's study: a 10 is the best face-up card
      expect(priorityOrder(c)[0]).toBe(8);
      expect(rankScores(c)[8]).toBeGreaterThan(3);
    }
    expect(setupChart(5)).toBeUndefined();
  });

  it('only colours differences that are large and outside the noise', () => {
    expect(gainStep(0.6, 0.1)).toBe(0);
    expect(gainStep(4, 2.5)).toBe(0);
    expect(gainStep(4, 0.5)).toBe(2);
    expect(gainStep(-15, 1)).toBe(-4);
    expect(signed(-2.34)).toBe('−2.3');
    expect(signed(3, 0)).toBe('+3');
  });
});
