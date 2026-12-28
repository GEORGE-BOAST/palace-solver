import { engineClient, randomSeed, tableId } from '../engine/client';
import { queryClient, tableQuery } from './query';
import { snapshot } from './snapshot';
import { Store } from './store';

export const SPOT_ROWS = 14;
export const SPOT_COLS = 14;
export const PICK_UP = 13;
const CELLS = 2 * SPOT_COLS * SPOT_ROWS;

export interface SpotTotals {
  games: number;
  freq: number[];
  avail: number[];
}

export const emptySpots = (): SpotTotals => ({
  games: 0,
  freq: Array.from({ length: CELLS }, () => 0),
  avail: Array.from({ length: CELLS }, () => 0),
});

export function addSpots(
  t: SpotTotals,
  b: { games: number; freq: number[]; avail: number[] },
): SpotTotals {
  return {
    games: t.games + b.games,
    freq: t.freq.map((f, i) => f + (b.freq[i] ?? 0)),
    avail: t.avail.map((a, i) => a + (b.avail[i] ?? 0)),
  };
}

export interface SpotCell {
  /** decisions in which the move was legal */
  n: number;
  /** how often the solver made the move when it was legal, in percent (null: too few) */
  pct: number | null;
}

/** phase 0 = cards left in the deck, 1 = deck empty; column 0 = nothing to beat, else 1 + rank. */
export function spotCell(t: SpotTotals, phase: number, column: number, row: number): SpotCell {
  const i = (phase * SPOT_COLS + column) * SPOT_ROWS + row;
  const n = t.avail[i] ?? 0;
  return { n, pct: n >= 20 ? Math.min(100, (100 * t.freq[i]!) / n) : null };
}

/** Columns that ever occur in this phase (a 3 or a 10 is never the card to beat). */
export function spotColumns(t: SpotTotals, phase: number): number[] {
  const out: number[] = [];
  for (let c = 0; c < SPOT_COLS; c++) {
    let seen = 0;
    for (let r = 0; r < SPOT_ROWS; r++) seen += spotCell(t, phase, c, r).n;
    if (seen > 0) out.push(c);
  }
  return out;
}

const GAMES_PER_BATCH = 400;
export const SPOT_ROUND = 40_000;

export interface SpotState {
  /** self-play games that came with the app (simulated in advance), 0 if none are in use */
  saved: number;
  players: number;
  totals: SpotTotals;
  running: boolean;
  target: number;
  error: string | null;
}

const key = (players: number) => `palace.spots.v2.${players}.${tableId(players)}`;

function load(players: number): SpotTotals {
  try {
    const raw = localStorage.getItem(key(players));
    if (raw) {
      const t = JSON.parse(raw) as SpotTotals;
      if (t.freq.length === CELLS && t.avail.length === CELLS) return t;
    }
  } catch {
    // nothing saved, or storage unavailable
  }
  return emptySpots();
}

function save(players: number, t: SpotTotals) {
  try {
    localStorage.setItem(key(players), JSON.stringify(t));
  } catch {
    // results still live in memory for this visit
  }
}

/** Collects what the solver plays in each spot from self-play games run in the browser. */
export class SpotController {
  readonly store = new Store<SpotState>({
    players: 2,
    totals: emptySpots(),
    saved: 0,
    running: false,
    target: SPOT_ROUND,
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
      target: Math.max(SPOT_ROUND, Math.ceil((totals.games + 1) / SPOT_ROUND) * SPOT_ROUND),
    });
  }

  /** As `FaceupController.open`: saved results first, simulate only if there are none. */
  async open(players: number): Promise<void> {
    this.setPlayers(players);
    const gen = this.generation;
    const snap = await snapshot(players);
    if (gen !== this.generation) return;
    const s = snap?.spots;
    if (s && s.freq?.length === CELLS && s.games > this.store.get().totals.games) {
      this.store.set({
        totals: { games: s.games, freq: s.freq, avail: s.avail },
        saved: s.games,
        target: Math.max(SPOT_ROUND, Math.ceil((s.games + 1) / SPOT_ROUND) * SPOT_ROUND),
      });
    }
    // results this browser already holds for this table were built on top of the saved ones
    else if (s && this.store.get().totals.games >= s.games) this.store.set({ saved: s.games });
    if (this.store.get().totals.games < SPOT_ROUND) void this.start();
  }

  stop(): void {
    this.generation++;
    const { players, totals, running } = this.store.get();
    if (running) save(players, totals);
    this.store.set({ running: false });
  }

  reset(): void {
    this.generation++;
    save(this.store.get().players, emptySpots());
    this.store.set({ totals: emptySpots(), saved: 0, running: false, target: SPOT_ROUND });
  }

  async start(): Promise<void> {
    const st = this.store.get();
    if (st.running) return;
    const gen = ++this.generation;
    const { players } = st;
    const target = st.totals.games >= st.target ? st.target + SPOT_ROUND : st.target;
    this.store.set({ running: true, error: null, target });
    try {
      await queryClient.ensureQueryData(tableQuery(players));
      while (gen === this.generation && this.store.get().totals.games < target) {
        const batch = await engineClient().call('spotBatch', {
          players,
          games: GAMES_PER_BATCH,
          seed: randomSeed(),
        });
        if (gen !== this.generation) return;
        this.store.set({ totals: addSpots(this.store.get().totals, batch) });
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

export const spotController = new SpotController();
