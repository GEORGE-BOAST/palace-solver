import type {
  Evaluation,
  GameEvent,
  GameView,
  ChoiceBatch,
  FaceupBatch,
  HandEvaluation,
  SpotBatch,
  Thinking,
} from './types';

interface Exports {
  memory: WebAssembly.Memory;
  pal_alloc(n: number): number;
  pal_free(p: number, n: number): void;
  pal_out_ptr(): number;
  pal_load_table(players: number, p: number, len: number): number;
  pal_new_game(players: number, seedLo: number, seedHi: number): number;
  pal_free_game(h: number): void;
  pal_view(h: number, seat: number): number;
  pal_apply(h: number, index: number): number;
  pal_step(h: number, policy: number, samples: number): number;
  pal_evaluate(h: number, seat: number, samples: number): number;
  pal_think(h: number): number;
  pal_faceup_batch(players: number, games: number, lo: number, hi: number): number;
  pal_choice_batch(players: number, deals: number, lo: number, hi: number): number;
  pal_spot_batch(players: number, games: number, lo: number, hi: number): number;
  pal_eval_hand(players: number, cards: number, samples: number, lo: number, hi: number): number;
}

export class EngineError extends Error {}

/**
 * Typed wrapper around the wasm module. Synchronous; the app runs it inside a Web
 * Worker (see worker.ts), tests run it directly.
 */
export class PalaceEngine {
  private readonly x: Exports;
  private readonly decoder = new TextDecoder();
  private readonly loaded = new Set<number>();

  private constructor(instance: WebAssembly.Instance) {
    this.x = instance.exports as unknown as Exports;
  }

  static async create(wasm: BufferSource | Response | Promise<Response>): Promise<PalaceEngine> {
    let instance: WebAssembly.Instance;
    if (wasm instanceof ArrayBuffer || ArrayBuffer.isView(wasm)) {
      instance = (await WebAssembly.instantiate(wasm as BufferSource, {})).instance;
    } else {
      const response = await (wasm as Response | Promise<Response>);
      // not instantiateStreaming: some static hosts serve .wasm without the wasm MIME type
      instance = (await WebAssembly.instantiate(await response.arrayBuffer(), {})).instance;
    }
    return new PalaceEngine(instance);
  }

  private json<T>(len: number): T {
    const bytes = new Uint8Array(this.x.memory.buffer, this.x.pal_out_ptr(), len);
    const value = JSON.parse(this.decoder.decode(bytes)) as T & { error?: string };
    if (value && typeof value === 'object' && 'error' in value && value.error) {
      throw new EngineError(value.error);
    }
    return value;
  }

  /** Load the bytes of `blueprint-Np.bin`. Returns the number of decision points. */
  loadTable(players: number, bytes: Uint8Array): number {
    const p = this.x.pal_alloc(bytes.length);
    try {
      new Uint8Array(this.x.memory.buffer, p, bytes.length).set(bytes);
      const n = this.x.pal_load_table(players, p, bytes.length);
      if (n === 0) throw new EngineError(`not a strategy table for ${players} players`);
      this.loaded.add(players);
      return n;
    } finally {
      this.x.pal_free(p, bytes.length);
    }
  }

  hasTable(players: number): boolean {
    return this.loaded.has(players);
  }

  /** Start a game under the house rules; returns its handle. */
  newGame(players: number, seed: number | bigint): number {
    const s = BigInt.asUintN(64, BigInt(seed));
    const h = this.x.pal_new_game(players, Number(s & 0xffffffffn), Number(s >> 32n));
    if (h === 0) throw new EngineError('players must be 2, 3 or 4');
    return h;
  }

  freeGame(game: number): void {
    this.x.pal_free_game(game);
  }

  /** What `seat` can see. Pass -1 to see everything (watch mode). */
  view(game: number, seat: number): GameView {
    return this.json(this.x.pal_view(game, seat));
  }

  /** Apply legal move number `index` (from `view().moves`) for the seat to act. */
  apply(game: number, index: number): GameEvent {
    return this.json(this.x.pal_apply(game, index));
  }

  /** Let a built-in player (see POLICIES) move for the seat to act. */
  step(game: number, policy: number, samples = 150): GameEvent {
    return this.json(this.x.pal_step(game, policy, samples));
  }

  /** Win chance of every legal move for `seat`, which must be the seat to act. */
  evaluate(game: number, seat: number, samples: number): Evaluation {
    return this.json(this.x.pal_evaluate(game, seat, samples));
  }

  /**
   * Wins and draws of all 455 face-up sets (ranks a <= b <= c, in that order) over
   * `games` games each. Call it in small batches and add the results up.
   */
  faceupBatch(players: number, games: number, seed: number): FaceupBatch {
    return this.json(
      this.x.pal_faceup_batch(players, games, seed >>> 0, Math.floor(seed / 2 ** 32)),
    );
  }

  /** Win chance of every way to split six cards (ranks 0..12) into face-up and hand. */
  evalHand(players: number, ranks: number[], samples: number, seed: number): HandEvaluation {
    if (ranks.length !== 6) throw new EngineError('pick six cards');
    const packed = ranks.reduce((acc, r, k) => acc | ((r & 15) << (4 * k)), 0);
    return this.json(
      this.x.pal_eval_hand(players, packed, samples, seed >>> 0, Math.floor(seed / 2 ** 32)),
    );
  }

  /** The facts the table strategy looks at and its weight for every legal move. */
  think(game: number): Thinking {
    return this.json(this.x.pal_think(game));
  }

  /** Which face-up set the solver's strategy chooses, over `deals` random deals. */
  choiceBatch(players: number, deals: number, seed: number): ChoiceBatch {
    return this.json(
      this.x.pal_choice_batch(players, deals, seed >>> 0, Math.floor(seed / 2 ** 32)),
    );
  }

  /** What the solver plays from the hand in each in-game spot, over `games` games. */
  spotBatch(players: number, games: number, seed: number): SpotBatch {
    return this.json(this.x.pal_spot_batch(players, games, seed >>> 0, Math.floor(seed / 2 ** 32)));
  }
}
