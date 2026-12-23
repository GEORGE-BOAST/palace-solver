import { engineClient, randomSeed } from '../engine/client';
import {
  policyCode,
  type Evaluation,
  type GameEvent,
  type GameView,
  type Move,
} from '../engine/types';
import { narrate, type LogEntry } from './narrate';
import { queryClient, tableQuery } from './query';
import { getSettings, PACE_MS } from './settings';
import { sleep, Store } from './store';

/** Rollouts per move the search opponent uses (same as `palace play --opp-samples`). */
export const OPPONENT_SEARCH_SAMPLES = 150;

export interface Graded {
  moves: Move[];
  evaluation: Evaluation;
  chosen: number;
  /** index into GRADES */
  grade: number;
  /** points of win chance the choice cost (0 when graded Best) */
  loss: number;
  hinted: boolean;
}

export interface Session {
  decisions: number;
  lost: number;
  counts: [number, number, number, number, number];
  games: number;
  wins: number;
}

export interface PlayState {
  status: 'idle' | 'loading' | 'playing' | 'over' | 'error';
  error: string | null;
  game: number;
  seat: number;
  view: GameView | null;
  log: LogEntry[];
  busy: null | 'opponent' | 'grading' | 'hint' | 'moving';
  /** numbers shown before choosing; the decision is then left out of the summary */
  hint: Evaluation | null;
  last: Graded | null;
  session: Session;
}

const emptySession = (): Session => ({
  decisions: 0,
  lost: 0,
  counts: [0, 0, 0, 0, 0],
  games: 0,
  wins: 0,
});

/** Grade a choice exactly as the terminal trainer does. */
export function gradeChoice(
  moves: Move[],
  evaluation: Evaluation,
  chosen: number,
  hinted: boolean,
): Graded {
  const m = evaluation.moves[chosen]!;
  return {
    moves,
    evaluation,
    chosen,
    grade: m.grade,
    loss: m.grade === 0 ? 0 : m.loss,
    hinted,
  };
}

export function addToSession(s: Session, g: Graded): Session {
  if (g.hinted) return s;
  const counts = [...s.counts] as Session['counts'];
  counts[g.grade]! += 1;
  return { ...s, decisions: s.decisions + 1, lost: s.lost + g.loss, counts };
}

/**
 * Runs a practice game: the user plays one seat, built-in players the others.
 * Lives outside React so a game survives switching between pages.
 */
export class PlayController {
  readonly store = new Store<PlayState>({
    status: 'idle',
    error: null,
    game: 0,
    seat: 0,
    view: null,
    log: [],
    busy: null,
    hint: null,
    last: null,
    session: emptySession(),
  });
  /** bumped by every new game so a superseded game's pending steps stop */
  private generation = 0;
  private logId = 0;

  private name = (seat: number) => (seat === this.store.get().seat ? 'You' : `Player ${seat + 1}`);

  private push(ev: GameEvent) {
    const entry = { id: ++this.logId, ...narrate(ev, this.name) };
    this.store.set({ log: [...this.store.get().log, entry].slice(-80) });
  }

  private fail(e: unknown) {
    this.store.set({
      status: 'error',
      busy: null,
      error: e instanceof Error ? e.message : String(e),
    });
  }

  async newGame(): Promise<void> {
    const gen = ++this.generation;
    const { players } = getSettings();
    const old = this.store.get().game;
    this.store.set({
      status: 'loading',
      error: null,
      view: null,
      log: [],
      busy: null,
      hint: null,
      last: null,
    });
    try {
      const engine = engineClient();
      if (old) await engine.call('freeGame', { game: old });
      await queryClient.ensureQueryData(tableQuery(players));
      const seat = Math.floor(Math.random() * players);
      const { game, view } = await engine.call('newGame', { players, seed: randomSeed(), seat });
      if (gen !== this.generation) return;
      this.store.set({ status: 'playing', game, seat, view });
      await this.advance(gen);
    } catch (e) {
      if (gen === this.generation) this.fail(e);
    }
  }

  /** Let the other seats move until it is the user's turn or the game ends. */
  private async advance(gen: number): Promise<void> {
    const engine = engineClient();
    for (;;) {
      const { view, game, seat, session } = this.store.get();
      if (!view || gen !== this.generation) return;
      if (view.stage === 'over') {
        this.store.set({
          status: 'over',
          busy: null,
          session: {
            ...session,
            games: session.games + 1,
            wins: session.wins + (view.winner === seat ? 1 : 0),
          },
        });
        return;
      }
      if (view.turn === seat) {
        this.store.set({ busy: null });
        return;
      }
      this.store.set({ busy: 'opponent' });
      const s = getSettings();
      await sleep(PACE_MS[s.pace]);
      if (gen !== this.generation) return;
      const r = await engine.call('step', {
        game,
        policy: policyCode(s.opponent),
        samples: OPPONENT_SEARCH_SAMPLES,
        seat,
      });
      if (gen !== this.generation) return;
      this.push(r.event);
      this.store.set({ view: r.view });
    }
  }

  private myTurn(): GameView | null {
    const { view, seat, busy, status } = this.store.get();
    if (status !== 'playing' || busy || !view || view.turn !== seat || !view.moves) return null;
    return view;
  }

  /** Show the solver's numbers before choosing. */
  async requestHint(): Promise<void> {
    const view = this.myTurn();
    if (!view || this.store.get().hint || view.moves!.length < 2) return;
    const gen = this.generation;
    const { game, seat } = this.store.get();
    this.store.set({ busy: 'hint' });
    try {
      const hint = await engineClient().call('evaluate', {
        game,
        seat,
        samples: getSettings().gradeSamples,
      });
      if (gen !== this.generation) return;
      this.store.set({ hint, busy: null });
    } catch (e) {
      if (gen === this.generation) this.fail(e);
    }
  }

  /** Play legal move number `index`; grades it first when there was a real choice. */
  async choose(index: number): Promise<void> {
    const view = this.myTurn();
    if (!view || index < 0 || index >= view.moves!.length) return;
    const gen = this.generation;
    const engine = engineClient();
    const { game, seat, hint } = this.store.get();
    const moves = view.moves!;
    try {
      let graded: Graded | null = null;
      if (moves.length > 1) {
        let evaluation = hint;
        if (!evaluation) {
          this.store.set({ busy: 'grading' });
          evaluation = await engine.call('evaluate', {
            game,
            seat,
            samples: getSettings().gradeSamples,
          });
          if (gen !== this.generation) return;
        }
        graded = gradeChoice(moves, evaluation, index, hint !== null);
      }
      this.store.set({ busy: 'moving' });
      const r = await engine.call('apply', { game, index, seat });
      if (gen !== this.generation) return;
      this.push(r.event);
      const st = this.store.get();
      this.store.set({
        view: r.view,
        hint: null,
        last: graded ?? st.last,
        session: graded ? addToSession(st.session, graded) : st.session,
      });
      await this.advance(gen);
    } catch (e) {
      if (gen === this.generation) this.fail(e);
    }
  }

  resetSession(): void {
    this.store.set({ session: emptySession() });
  }
}

export const playController = new PlayController();
