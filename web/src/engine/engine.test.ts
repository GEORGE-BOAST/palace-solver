import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';
import { PalaceEngine } from './engine';
import { respond, type Request } from './protocol';
import { GRADES, POLICIES, type GameView } from './types';

const here = path.dirname(fileURLToPath(import.meta.url));
const wasm = fs.readFileSync(path.join(here, 'generated/palace.wasm'));
const table = (n: number) =>
  new Uint8Array(fs.readFileSync(path.join(here, `../../../strategy/blueprint-${n}p.bin`)));
const sum = (c: number[]) => c.reduce((a, b) => a + b, 0);

let engine: PalaceEngine;
beforeAll(async () => {
  engine = await PalaceEngine.create(wasm);
  for (const n of [2, 3, 4]) expect(engine.loadTable(n, table(n))).toBeGreaterThan(1000);
});

function checkView(v: GameView, seat: number) {
  expect(v.seats).toHaveLength(v.players);
  v.seats.forEach((s, q) => {
    if (seat >= 0 && q !== seat) expect(s.hand).toBeNull();
    else expect(sum(s.hand!)).toBe(s.handN);
    expect(sum(s.up)).toBe(s.upHidden ? 0 : s.upN);
  });
  // every card is either visible to the viewer or counted as unseen
  let visible = sum(v.pile.cards) + sum(v.burnedCards);
  v.seats.forEach((s, q) => {
    visible += sum(s.up) + (seat < 0 || q === seat ? s.handN : sum(s.known));
  });
  expect(visible + sum(v.unseen)).toBe(52);
  expect(v.pile.n).toBe(sum(v.pile.cards));
}

describe('PalaceEngine', () => {
  it('rejects bytes that are not a strategy table', () => {
    expect(() => engine.loadTable(2, new Uint8Array([1, 2, 3]))).toThrow(/strategy table/);
    expect(() => engine.newGame(5, 1)).toThrow();
  });

  it('deals six cards and offers the face-up choice only to the seat to act', () => {
    const g = engine.newGame(3, 7);
    const v0 = engine.view(g, 0);
    expect(v0.stage).toBe('setup');
    expect(v0.turn).toBe(0);
    expect(v0.seats[0]!.handN).toBe(6);
    expect(v0.moves!.length).toBeGreaterThan(0);
    expect(v0.moves!.every((m) => m.kind === 'setup' && sum(m.cards) === 3)).toBe(true);
    const v1 = engine.view(g, 1);
    expect(v1.moves).toBeNull();
    expect(v1.seats[0]!.hand).toBeNull();
    checkView(v0, 0);
    // seat 0 chooses; seat 1 must not see which cards went face-up yet
    engine.apply(g, 0);
    const after = engine.view(g, 1);
    expect(after.seats[0]!.upHidden).toBe(true);
    expect(sum(after.seats[0]!.up)).toBe(0);
    expect(after.seats[0]!.upN).toBe(3);
    checkView(after, 1);
    expect(() => engine.evaluate(g, 0, 10)).toThrow(/turn/);
    engine.freeGame(g);
    expect(() => engine.view(g, 0)).toThrow(/no such game/);
  });

  it('is deterministic for a seed', () => {
    const run = () => {
      const g = engine.newGame(2, 12345n);
      const log: string[] = [];
      while (engine.view(g, -1).stage !== 'over') log.push(engine.step(g, 0).label);
      engine.freeGame(g);
      return log.join('|');
    };
    expect(run()).toBe(run());
  });

  it('plays full games with every built-in player and keeps views consistent', () => {
    for (const players of [2, 3, 4]) {
      for (const p of POLICIES) {
        const g = engine.newGame(players, 100 + p.code);
        let v = engine.view(g, -1);
        let steps = 0;
        while (v.stage !== 'over') {
          const seat = v.turn;
          const mine = engine.view(g, seat);
          checkView(mine, seat);
          expect(mine.moves!.length).toBe(v.moves!.length);
          const ev = engine.step(g, p.code, 6);
          expect(ev.seat).toBe(seat);
          expect(ev.label.length).toBeGreaterThan(0);
          v = engine.view(g, -1);
          checkView(v, -1);
          expect(++steps).toBeLessThanOrEqual(400);
        }
        expect(v.moves).toBeNull();
        if (v.winner >= 0) {
          const w = v.seats[v.winner]!;
          expect(w.handN + w.upN + w.down).toBe(0);
        }
        expect(() => engine.step(g, p.code)).toThrow(/over/);
        engine.freeGame(g);
      }
    }
  });

  it('grades every legal move like the terminal trainer', () => {
    const g = engine.newGame(2, 99);
    let graded = 0;
    for (let v = engine.view(g, -1); v.stage !== 'over' && graded < 12; v = engine.view(g, -1)) {
      if (v.moves!.length > 1) {
        const e = engine.evaluate(g, v.turn, 40);
        expect(e.moves).toHaveLength(v.moves!.length);
        const best = e.moves[e.best]!;
        expect(best.loss).toBe(0);
        expect(best.grade).toBe(0);
        for (const m of e.moves) {
          expect(m.win).toBeGreaterThanOrEqual(0);
          expect(m.win).toBeLessThanOrEqual(100);
          expect(m.win).toBeLessThanOrEqual(best.win);
          expect(m.grade).toBeGreaterThanOrEqual(0);
          expect(m.grade).toBeLessThan(GRADES.length);
          if (m.grade > 0) expect(m.loss).toBeGreaterThan(0.5);
        }
        graded++;
      }
      engine.apply(g, 0);
    }
    expect(graded).toBeGreaterThan(3);
    engine.freeGame(g);
  });
});

describe('face-up tools', () => {
  it('plays every face-up set and returns wins and draws in a fixed order', () => {
    const b = engine.faceupBatch(3, 4, 77);
    expect(b.games).toBe(4);
    expect(b.wins).toHaveLength(455);
    expect(b.draws).toHaveLength(455);
    expect(b.wins.every((w, i) => w + b.draws[i]! <= 4)).toBe(true);
    expect(sum(b.wins)).toBeGreaterThan(0);
  });

  it('reports which sets the solver chooses and what it plays in each spot', () => {
    const c = engine.choiceBatch(2, 500, 9);
    expect(c.avail).toHaveLength(455);
    // one set is chosen per deal
    expect(sum(c.chosen)).toBeCloseTo(500, 0);
    const s = engine.spotBatch(2, 100, 9);
    expect(s.freq).toHaveLength(2 * 14 * 14);
    expect(s.avail).toHaveLength(2 * 14 * 14);
    expect(sum(s.avail)).toBeGreaterThan(1000);
    expect(s.freq.every((f, i) => f <= s.avail[i]! * 1.001 + 0.01)).toBe(true);
  });

  it('shows how the table strategy sees a position', () => {
    const g = engine.newGame(2, 21);
    for (let k = 0; k < 40; k++) {
      const turn = engine.view(g, -1).turn;
      const v = engine.view(g, turn);
      if (v.stage === 'over') break;
      const t = engine.think(g);
      expect(t.seat).toBe(turn);
      expect(t.moves).toHaveLength(v.moves!.length);
      expect(sum(t.moves.map((m) => m.p))).toBeCloseTo(1, 2);
      expect(t.moves.every((m) => m.cand || m.p === 0)).toBe(true);
      if (t.zone === 'hand') expect(t.sees.map((s) => s.name)).toContain('The pile asks for');
      engine.step(g, 0, 0);
    }
  });

  it('values every split of six given cards', () => {
    // 3 3 2 10 5 J
    const e = engine.evalHand(2, [1, 1, 0, 8, 3, 9], 40, 5);
    expect(e.moves).toHaveLength(14);
    expect(e.moves.every((m) => sum(m.cards) === 3)).toBe(true);
    expect(e.moves[e.best]!.loss).toBe(0);
    // five of a rank cannot be dealt
    expect(() => engine.evalHand(2, [1, 1, 1, 1, 1, 9], 40, 5)).toThrow(/six cards/);
    expect(() => engine.evalHand(2, [1, 2], 40, 5)).toThrow();
  });
});

describe('worker protocol', () => {
  const fetchBytes = async (url: string) => {
    const m = /blueprint-(\d)p/.exec(url);
    if (!m) throw new Error(`could not load ${url} (404)`);
    return table(Number(m[1]));
  };
  let id = 0;
  const call = (method: Request['method'], args: unknown) =>
    respond(Promise.resolve(engine), fetchBytes, { id: ++id, method, args } as Request);

  it('answers requests and reports errors without throwing', async () => {
    const fresh = await PalaceEngine.create(wasm);
    const early = await respond(Promise.resolve(fresh), fetchBytes, {
      id: 1,
      method: 'newGame',
      args: { players: 2, seed: 1, seat: 0 },
    });
    expect(early).toMatchObject({ ok: false, error: 'strategy table not loaded' });

    expect(await call('loadTable', { players: 2, url: 'x/blueprint-2p.abc.bin' })).toMatchObject({
      ok: true,
    });
    expect(await call('loadTable', { players: 2, url: 'missing.bin' })).toMatchObject({
      ok: false,
    });

    const made = await call('newGame', { players: 2, seed: 5, seat: 1 });
    if (!made.ok) throw new Error(made.error);
    const { game, view } = made.result as { game: number; view: GameView };
    expect(view.seat).toBe(1);
    expect(view.seats[0]!.hand).toBeNull();

    const stepped = await call('step', { game, policy: 2, samples: 0, seat: 1 });
    if (!stepped.ok) throw new Error(stepped.error);
    const next = (stepped.result as { view: GameView }).view;
    expect(next.turn).toBe(1);
    expect(next.moves).not.toBeNull();

    const ev = await call('evaluate', { game, seat: 1, samples: 20 });
    expect(ev.ok).toBe(true);
    expect(await call('apply', { game, index: 9999, seat: 1 })).toMatchObject({
      ok: false,
      error: 'no such move',
    });
    expect(await call('apply', { game, index: 0, seat: 1 })).toMatchObject({ ok: true });
    expect(await call('faceupBatch', { players: 2, games: 1, seed: 3 })).toMatchObject({
      ok: true,
      result: { games: 1 },
    });
    expect(
      await call('evalHand', { players: 2, ranks: [0, 1, 2, 3, 4, 5], samples: 10, seed: 3 }),
    ).toMatchObject({ ok: true });
    expect(await call('faceupBatch', { players: 9, games: 1, seed: 3 })).toMatchObject({
      ok: false,
    });
    expect(await call('freeGame', { game })).toMatchObject({ ok: true, result: null });
    expect(await call('view', { game, seat: 1 })).toMatchObject({ ok: false });
  });
});
