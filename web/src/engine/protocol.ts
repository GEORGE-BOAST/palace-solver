import { EngineError, type PalaceEngine } from './engine';
import type {
  ChoiceBatch,
  Evaluation,
  FaceupBatch,
  GameEvent,
  GameView,
  HandEvaluation,
  SpotBatch,
  Thinking,
} from './types';

/** Requests the page sends to the engine worker, and what each one answers. */
export interface Api {
  loadTable: { args: { players: number; url: string }; result: { nodes: number } };
  newGame: {
    args: { players: number; seed: number; seat: number };
    result: { game: number; view: GameView };
  };
  freeGame: { args: { game: number }; result: null };
  view: { args: { game: number; seat: number }; result: GameView };
  /** apply a move and return the event plus the new view for `seat` */
  apply: {
    args: { game: number; index: number; seat: number };
    result: { event: GameEvent; view: GameView };
  };
  step: {
    args: { game: number; policy: number; samples: number; seat: number };
    result: { event: GameEvent; view: GameView };
  };
  evaluate: { args: { game: number; seat: number; samples: number }; result: Evaluation };
  think: { args: { game: number }; result: Thinking };
  faceupBatch: { args: { players: number; games: number; seed: number }; result: FaceupBatch };
  choiceBatch: { args: { players: number; deals: number; seed: number }; result: ChoiceBatch };
  spotBatch: { args: { players: number; games: number; seed: number }; result: SpotBatch };
  evalHand: {
    args: { players: number; ranks: number[]; samples: number; seed: number };
    result: HandEvaluation;
  };
}

export type Method = keyof Api;
export type Request = { [M in Method]: { id: number; method: M; args: Api[M]['args'] } }[Method];
export type Response =
  { id: number; ok: true; result: unknown } | { id: number; ok: false; error: string };

export type FetchBytes = (url: string) => Promise<Uint8Array>;

/** Runs one request against the engine. Kept apart from the worker so it can be tested. */
export async function handle(
  engine: PalaceEngine,
  fetchBytes: FetchBytes,
  req: Request,
): Promise<Api[Method]['result']> {
  switch (req.method) {
    case 'loadTable': {
      const { players, url } = req.args;
      return { nodes: engine.loadTable(players, await fetchBytes(url)) };
    }
    case 'newGame': {
      const { players, seed, seat } = req.args;
      if (!engine.hasTable(players)) throw new EngineError('strategy table not loaded');
      const game = engine.newGame(players, seed);
      return { game, view: engine.view(game, seat) };
    }
    case 'freeGame':
      engine.freeGame(req.args.game);
      return null;
    case 'view':
      return engine.view(req.args.game, req.args.seat);
    case 'apply': {
      const { game, index, seat } = req.args;
      const event = engine.apply(game, index);
      return { event, view: engine.view(game, seat) };
    }
    case 'step': {
      const { game, policy, samples, seat } = req.args;
      const event = engine.step(game, policy, samples);
      return { event, view: engine.view(game, seat) };
    }
    case 'evaluate':
      return engine.evaluate(req.args.game, req.args.seat, req.args.samples);
    case 'think':
      return engine.think(req.args.game);
    case 'faceupBatch': {
      const { players, games, seed } = req.args;
      if (!engine.hasTable(players)) throw new EngineError('strategy table not loaded');
      return engine.faceupBatch(players, games, seed);
    }
    case 'choiceBatch': {
      const { players, deals, seed } = req.args;
      if (!engine.hasTable(players)) throw new EngineError('strategy table not loaded');
      return engine.choiceBatch(players, deals, seed);
    }
    case 'spotBatch': {
      const { players, games, seed } = req.args;
      if (!engine.hasTable(players)) throw new EngineError('strategy table not loaded');
      return engine.spotBatch(players, games, seed);
    }
    case 'evalHand': {
      const { players, ranks, samples, seed } = req.args;
      if (!engine.hasTable(players)) throw new EngineError('strategy table not loaded');
      return engine.evalHand(players, ranks, samples, seed);
    }
  }
}

export async function respond(
  engine: Promise<PalaceEngine>,
  fetchBytes: FetchBytes,
  req: Request,
): Promise<Response> {
  try {
    return { id: req.id, ok: true, result: await handle(await engine, fetchBytes, req) };
  } catch (e) {
    return { id: req.id, ok: false, error: e instanceof Error ? e.message : String(e) };
  }
}
