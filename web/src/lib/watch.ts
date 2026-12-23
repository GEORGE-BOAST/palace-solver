import { engineClient, randomSeed } from '../engine/client';
import { policyCode, type GameView } from '../engine/types';
import { narrate, type LogEntry } from './narrate';
import { OPPONENT_SEARCH_SAMPLES } from './play';
import { queryClient, tableQuery } from './query';
import { getSettings, WATCH_DELAYS } from './settings';
import { sleep, Store } from './store';

export interface WatchState {
  status: 'idle' | 'loading' | 'ready' | 'over' | 'error';
  error: string | null;
  game: number;
  view: GameView | null;
  log: LogEntry[];
  running: boolean;
  /** true while a move is being computed */
  thinking: boolean;
  tally: { games: number; draws: number; wins: number[] };
}

/** Simulated games between built-in players, everything visible. */
export class WatchController {
  readonly store = new Store<WatchState>({
    status: 'idle',
    error: null,
    game: 0,
    view: null,
    log: [],
    running: false,
    thinking: false,
    tally: { games: 0, draws: 0, wins: [0, 0, 0, 0] },
  });
  private generation = 0;
  private logId = 0;
  private looping = false;

  private fail(e: unknown) {
    this.store.set({
      status: 'error',
      running: false,
      thinking: false,
      error: e instanceof Error ? e.message : String(e),
    });
  }

  async newGame(autoRun = this.store.get().running): Promise<void> {
    const gen = ++this.generation;
    const players = getSettings().watchPlayers;
    const old = this.store.get().game;
    this.store.set({ status: 'loading', error: null, view: null, log: [], thinking: false });
    try {
      const engine = engineClient();
      if (old) await engine.call('freeGame', { game: old });
      await queryClient.ensureQueryData(tableQuery(players));
      const { game, view } = await engine.call('newGame', {
        players,
        seed: randomSeed(),
        seat: -1,
      });
      if (gen !== this.generation) return;
      this.store.set({ status: 'ready', game, view, running: autoRun });
      if (autoRun) void this.loop();
    } catch (e) {
      if (gen === this.generation) this.fail(e);
    }
  }

  /** Play one move. Returns false when nothing was played. */
  async step(): Promise<boolean> {
    const gen = this.generation;
    const { status, game, view, thinking } = this.store.get();
    if (status !== 'ready' || !view || thinking) return false;
    const s = getSettings();
    const policy = s.watchPolicies[view.turn] ?? 'casual';
    this.store.set({ thinking: true });
    try {
      const r = await engineClient().call('step', {
        game,
        policy: policyCode(policy),
        samples: OPPONENT_SEARCH_SAMPLES,
        seat: -1,
      });
      if (gen !== this.generation) return false;
      const entry = { id: ++this.logId, ...narrate(r.event, (q) => `Player ${q + 1}`) };
      const st = this.store.get();
      const patch: Partial<WatchState> = {
        view: r.view,
        thinking: false,
        log: [...st.log, entry].slice(-80),
      };
      if (r.view.stage === 'over') {
        const wins = [...st.tally.wins];
        if (r.view.winner >= 0) wins[r.view.winner]! += 1;
        patch.status = 'over';
        patch.tally = {
          games: st.tally.games + 1,
          draws: st.tally.draws + (r.view.winner < 0 ? 1 : 0),
          wins,
        };
      }
      this.store.set(patch);
      return true;
    } catch (e) {
      if (gen === this.generation) this.fail(e);
      return false;
    }
  }

  setRunning(running: boolean): void {
    if (this.store.get().status === 'over' && running) {
      void this.newGame(true);
      return;
    }
    this.store.set({ running });
    if (running) void this.loop();
  }

  private async loop(): Promise<void> {
    if (this.looping) return;
    this.looping = true;
    try {
      while (this.store.get().running) {
        const st = this.store.get();
        if (st.status === 'over') {
          if (!getSettings().watchAuto) {
            this.store.set({ running: false });
            break;
          }
          await sleep(Math.max(600, WATCH_DELAYS[getSettings().watchSpeed] ?? 0));
          if (!this.store.get().running) break;
          await this.newGame(true);
          continue;
        }
        if (st.status !== 'ready') break;
        if (!(await this.step())) {
          // a manual step or a new game is in flight: try again shortly
          await sleep(30);
          continue;
        }
        await sleep(WATCH_DELAYS[getSettings().watchSpeed] ?? 0);
      }
    } finally {
      this.looping = false;
    }
  }

  resetTally(): void {
    this.store.set({ tally: { games: 0, draws: 0, wins: [0, 0, 0, 0] } });
  }
}

export const watchController = new WatchController();
