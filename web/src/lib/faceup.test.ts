import { describe, expect, it } from 'vitest';
import {
  addBatch,
  addChoices,
  containsAll,
  emptyTotals,
  rankAverages,
  rankSets,
  SETS,
} from './faceup';

describe('face-up set ranking', () => {
  it('lists all 455 sets in the engine order', () => {
    expect(SETS).toHaveLength(455);
    expect(SETS[0]).toEqual([0, 0, 0]);
    expect(SETS[1]).toEqual([0, 0, 1]);
    expect(SETS[454]).toEqual([12, 12, 12]);
    expect(new Set(SETS.map((s) => s.join('-'))).size).toBe(455);
  });

  it('adds batches and ranks by win chance, counting a draw as an even share', () => {
    const wins = SETS.map(() => 5);
    const draws = SETS.map(() => 0);
    const tens = SETS.findIndex((s) => s.join('-') === '8-8-8');
    wins[tens] = 9;
    draws[0] = 4;
    let t = addBatch(emptyTotals(), { games: 10, wins, draws });
    t = addBatch(t, { games: 10, wins, draws });
    expect(t.games).toBe(20);
    const rows = rankSets(t, 2);
    expect(rows[0]).toMatchObject({ ranks: [8, 8, 8], win: 90 });
    // 10 wins + 8 draws at half a win each, out of 20
    expect(rows[1]).toMatchObject({ ranks: [0, 0, 0], win: 70 });
    expect(rows[2]!.win).toBe(50);
    expect(rows[2]!.margin).toBeCloseTo(21.9, 1);
    expect(rows[0]).toMatchObject({ dealt: 0, picked: null });
    // weights: three 10s possible in 2 of 1000 deals and chosen in both
    const avail = SETS.map(() => 0);
    const chosen = SETS.map(() => 0);
    avail[tens] = 2;
    chosen[tens] = 2.0000001;
    avail[0] = 4;
    const weighted = rankSets(addChoices(t, { deals: 1000, avail, chosen }), 2);
    expect(weighted[0]).toMatchObject({ dealt: 0.2, picked: 100 });
    expect(weighted[1]).toMatchObject({ dealt: 0.4, picked: 0 });
    expect(rankSets(emptyTotals(), 2)).toEqual([]);
    const avg = rankAverages(rows);
    expect(avg[8]).toBeGreaterThan(avg[5]!);
  });

  it('filters by a multiset of cards', () => {
    expect(containsAll([1, 1, 8], [1, 8])).toBe(true);
    expect(containsAll([1, 1, 8], [1, 1])).toBe(true);
    expect(containsAll([0, 1, 8], [1, 1])).toBe(false);
    expect(containsAll([0, 1, 8], [])).toBe(true);
    expect(SETS.filter((s) => containsAll(s, [1, 8]))).toHaveLength(13);
  });
});
