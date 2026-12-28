import { engineClient, randomSeed, tableId } from '../engine/client';
import { queryClient, tableQuery } from './query';
import { snapshot } from './snapshot';
import { Store } from './store';

/** Every set of three face-up cards as sorted ranks [a, b, c], in the engine's order. */
export function faceupSets(): [number, number, number][] {
  const out: [number, number, number][] = [];
  for (let a = 0; a < 13; a++)
    for (let b = a; b < 13; b++) for (let c = b; c < 13; c++) out.push([a, b, c]);
  return out;
}
export const SETS = faceupSets();

export interface Totals {
  /** games played per set so far */
  games: number;
  wins: number[];
  draws: number[];
  /** random deals looked at for the solver's own choice */
  deals: number;
  /** deals in which each set could be chosen / probability the solver chose it */
  avail: number[];
  chosen: number[];
}

export const emptyTotals = (): Totals => ({
  games: 0,
  wins: SETS.map(() => 0),
  draws: SETS.map(() => 0),
  deals: 0,
  avail: SETS.map(() => 0),
  chosen: SETS.map(() => 0),
});

export function addBatch(t: Totals, b: { games: number; wins: number[]; draws: number[] }): Totals {
  return {
    ...t,
    games: t.games + b.games,
    wins: t.wins.map((w, i) => w + (b.wins[i] ?? 0)),
    draws: t.draws.map((d, i) => d + (b.draws[i] ?? 0)),
  };
}

export function addChoices(
  t: Totals,
  b: { deals: number; avail: number[]; chosen: number[] },
): Totals {
  return {
    ...t,
    deals: t.deals + b.deals,
    avail: t.avail.map((a, i) => a + (b.avail[i] ?? 0)),
    chosen: t.chosen.map((c, i) => c + (b.chosen[i] ?? 0)),
  };
}

export interface SetRow {
  index: number;
  ranks: [number, number, number];
  /** win chance in percent (a draw counts as an even share) */
  win: number;
  /** half-width of the 95% interval, in points */
  margin: number;
  /** percent of random six-card deals in which this set can be chosen */
  dealt: number;
  /** percent of those deals in which the solver's strategy chooses it (null: never dealt yet) */
  picked: number | null;
}

/** Win chance of each set, best first. */
export function rankSets(t: Totals, players: number): SetRow[] {
  if (t.games === 0) return [];
  return SETS.map((ranks, index) => {
    const p = (t.wins[index]! + t.draws[index]! / players) / t.games;
    return {
      index,
      ranks,
      win: 100 * p,
      margin: 196 * Math.sqrt(Math.max(p * (1 - p), 1e-4) / t.games),
      dealt: t.deals ? (100 * t.avail[index]!) / t.deals : 0,
      picked:
        t.avail[index]! > 0 ? Math.min(100, (100 * t.chosen[index]!) / t.avail[index]!) : null,
    };
  }).toSorted((a, b) => b.win - a.win);
}

/** Does the set contain all of `need` (a multiset of ranks)? */
export function containsAll(ranks: number[], need: number[]): boolean {
  const left = [...ranks];
  for (const r of need) {
    const k = left.indexOf(r);
    if (k < 0) return false;
    left.splice(k, 1);
  }
  return true;
}

/** Average win chance of the sets that contain each rank, for a quick per-card read. */
export function rankAverages(rows: SetRow[]): number[] {
  return Array.from({ length: 13 }, (_, r) => {
    const holders = rows.filter((row) => row.ranks.includes(r));
    return holders.length ? holders.reduce((a, b) => a + b.win, 0) / holders.length : 0;
  });
}

const GAMES_PER_BATCH = 20;
const DEALS_PER_BATCH = 4000;
export const ROUND = 4000;

export interface FaceupState {
  /** games per set that came with the app (simulated in advance), 0 if none are in use */
  saved: number;
  players: number;
  totals: Totals;
  running: boolean;
  /** stop automatically once this many games per set have been played */
  target: number;
  error: string | null;
}

const key = (players: number) => `palace.faceup.v2.${players}.${tableId(players)}`;

function load(players: number): Totals {
  let totals = emptyTotals();
  try {
    const raw = localStorage.getItem(key(players));
    if (raw) {
      const t = JSON.parse(raw) as Totals;
      if (t.wins.length === SETS.length && t.chosen?.length === SETS.length) totals = t;
    }
    // results saved before the solver's own choices were tracked: keep those games
    const oldKey = key(players).replace('.v2.', '.v1.');
    const old = localStorage.getItem(oldKey);
    if (old) {
      const t = JSON.parse(old) as Pick<Totals, 'games' | 'wins' | 'draws'>;
      if (t.wins.length === SETS.length && t.games > totals.games) {
        totals = { ...totals, games: t.games, wins: t.wins, draws: t.draws };
        localStorage.setItem(key(players), JSON.stringify(totals));
      }
      localStorage.removeItem(oldKey);
    }
  } catch {
    // nothing saved, or storage unavailable
  }
  return totals;
}

function save(players: number, t: Totals) {
  try {
    localStorage.setItem(key(players), JSON.stringify(t));
  } catch {
    // results still live in memory for this visit
  }
}

/**
 * Works out the ranking of face-up sets in the browser, a small batch of simulated games
 * at a time, so the numbers sharpen while you watch. Totals are kept per player count and
 * per strategy table (in localStorage), so a retrained table starts from scratch.
 */
export class FaceupController {
  readonly store = new Store<FaceupState>({
    players: 2,
    totals: emptyTotals(),
    saved: 0,
    running: false,
    target: ROUND,
    error: null,
  });
  private generation = 0;

  setPlayers(players: number): void {
    this.generation++;
    const totals = load(players);
    this.store.set({
      players,
      totals,
      saved: 0,
      running: false,
      error: null,
      target: Math.max(ROUND, Math.ceil((totals.games + 1) / ROUND) * ROUND),
    });
  }

  stop(): void {
    this.generation++;
    const { players, totals, running } = this.store.get();
    if (running) save(players, totals);
    this.store.set({ running: false });
  }

  reset(): void {
    this.generation++;
    const { players } = this.store.get();
    save(players, emptyTotals());
    this.store.set({ totals: emptyTotals(), saved: 0, running: false, target: ROUND });
  }

  /**
   * Show this player count: what this browser has saved, or the results shipped with the
   * app if those cover more games, and simulate a first round if there is neither.
   */
  async open(players: number): Promise<void> {
    this.setPlayers(players);
    const gen = this.generation;
    const snap = await snapshot(players);
    if (gen !== this.generation) return;
    const f = snap?.faceup;
    if (f && f.wins?.length === SETS.length && f.games > this.store.get().totals.games) {
      const totals: Totals = {
        games: f.games,
        wins: f.wins,
        draws: f.draws,
        deals: f.deals,
        avail: f.avail,
        chosen: f.chosen,
      };
      this.store.set({
        totals,
        saved: f.games,
        target: Math.max(ROUND, Math.ceil((f.games + 1) / ROUND) * ROUND),
      });
    }
    // results this browser already holds for this table were built on top of the saved ones
    else if (f && this.store.get().totals.games >= f.games) this.store.set({ saved: f.games });
    if (this.store.get().totals.games < ROUND) void this.start();
  }

  /** Run until the target is reached; if it already is, go one round further. */
  async start(): Promise<void> {
    const st = this.store.get();
    if (st.running) return;
    const gen = ++this.generation;
    const { players } = st;
    const target = st.totals.games >= st.target ? st.target + ROUND : st.target;
    this.store.set({ running: true, error: null, target });
    try {
      await queryClient.ensureQueryData(tableQuery(players));
      while (gen === this.generation && this.store.get().totals.games < target) {
        const batch = await engineClient().call('faceupBatch', {
          players,
          games: GAMES_PER_BATCH,
          seed: randomSeed(),
        });
        if (gen !== this.generation) return;
        const choices = await engineClient().call('choiceBatch', {
          players,
          deals: DEALS_PER_BATCH,
          seed: randomSeed(),
        });
        if (gen !== this.generation) return;
        const totals = addChoices(addBatch(this.store.get().totals, batch), choices);
        this.store.set({ totals });
        if (totals.games % 200 === 0) save(players, totals);
      }
      if (gen === this.generation) {
        save(players, this.store.get().totals);
        this.store.set({ running: false });
      }
    } catch (e) {
      if (gen === this.generation) {
        this.store.set({ running: false, error: e instanceof Error ? e.message : String(e) });
      }
    }
  }
}

export const faceupController = new FaceupController();
