/** Shapes of the JSON the wasm engine returns (see wasm/src/api.rs). */

/** Counts per rank; index 0..12 is 2..Ace. */
export type RankCounts = number[];

export const RANK_NAMES = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A'];

export type Stage = 'setup' | 'play' | 'over';

export interface SeatView {
  handN: number;
  upN: number;
  down: number;
  zone: 'hand' | 'up' | 'down' | 'out';
  /** null when the viewer may not see this hand */
  hand: RankCounts | null;
  /** cards in this hand that everyone watched being picked up */
  known: RankCounts;
  /** face-up choices are secret until every player has chosen */
  upHidden: boolean;
  up: RankCounts;
}

export type Move =
  | { i: number; kind: 'setup'; cards: RankCounts; label: string }
  | { i: number; kind: 'play'; rank: number; n: number; up: number; label: string }
  | { i: number; kind: 'pickup'; label: string }
  | { i: number; kind: 'take'; rank: number; label: string }
  | { i: number; kind: 'flip'; label: string };

export interface GameView {
  players: number;
  /** the seat this view was made for; -1 = everything visible */
  seat: number;
  stage: Stage;
  turn: number;
  /** winning seat, or -1 (not over, or drawn after 400 actions) */
  winner: number;
  ply: number;
  deck: number;
  burned: number;
  burnedCards: RankCounts;
  pile: {
    n: number;
    top: number;
    run: number;
    eff: number;
    need: 'any' | 'low' | 'min';
    needText: string;
    cards: RankCounts;
  };
  /** cards the viewer has not seen (deck, face-down cards, hidden hand cards) */
  unseen: RankCounts;
  seats: SeatView[];
  /** legal moves, only when it is the viewer's turn (or everything is visible) */
  moves: Move[] | null;
}

export interface GameEvent {
  seat: number;
  kind: 'setup' | 'play' | 'pickup' | 'take' | 'flip';
  rank: number;
  count: number;
  /** cards taken into the hand */
  took: number;
  flipPlayed: boolean;
  burn: boolean;
  over: boolean;
  winner: number;
  label: string;
}

export interface MoveEval {
  i: number;
  /** estimated win chance in percent */
  win: number;
  /** points of win chance worse than the best move (paired difference) */
  loss: number;
  /** standard error of `loss` */
  se: number;
  /** index into GRADES if this move were chosen */
  grade: number;
}

export interface Evaluation {
  samples: number;
  best: number;
  moves: MoveEval[];
}

/** Results for every face-up set, in the order of `faceupSets()` (see lib/faceup.ts). */
export interface FaceupBatch {
  players: number;
  /** games played per set in this batch */
  games: number;
  wins: number[];
  draws: number[];
}

/** How the table strategy sees the position of the seat to act. */
export interface Thinking {
  seat: number;
  zone: 'setup' | 'hand' | 'up' | 'down';
  /** false when the table has never met this situation and a rule of thumb decides */
  known: boolean;
  /** only one move is considered */
  forced: boolean;
  /** the few facts the strategy table is looked up by */
  sees: { name: string; value: string }[];
  /** one entry per legal move, in the order of `GameView.moves` */
  moves: { i: number; cand: boolean; raw: number; p: number }[];
}

/** How often each face-up set could be chosen and was chosen (order of `faceupSets()`). */
export interface ChoiceBatch {
  players: number;
  deals: number;
  avail: number[];
  chosen: number[];
}

/**
 * What the solver plays from the hand. Flat arrays indexed [phase][column][row]:
 * phase 0 = cards left in the deck, 1 = deck empty; column 0 = nothing to beat, column
 * 1 + r = rank r must be beaten; row r = play rank r, row 13 = pick up the pile.
 */
export interface SpotBatch {
  players: number;
  games: number;
  /** summed probability of the move */
  freq: number[];
  /** decisions in which the move was legal */
  avail: number[];
}

export interface HandEvaluation {
  samples: number;
  best: number;
  /** one entry per distinct choice; `cards` are the face-up cards as rank counts */
  moves: (MoveEval & { cards: RankCounts })[];
}

export const GRADES = ['Best', 'Good', 'Inaccuracy', 'Mistake', 'Blunder'] as const;

export const POLICIES = [
  {
    id: 'search',
    code: 1,
    name: 'Solver + search',
    blurb: 'looks ahead on every move; the strongest player measured (for two players)',
  },
  { id: 'table', code: 0, name: 'Solver', blurb: 'the trained strategy table' },
  { id: 'casual', code: 2, name: 'Casual', blurb: 'a sensible everyday player' },
  { id: 'lowest', code: 3, name: 'Lowest card', blurb: 'always plays its lowest card' },
  { id: 'random', code: 4, name: 'Random', blurb: 'any legal move' },
] as const;

export type PolicyId = (typeof POLICIES)[number]['id'];

export function policyCode(id: PolicyId): number {
  return POLICIES.find((p) => p.id === id)!.code;
}
export function policyName(id: PolicyId): string {
  return POLICIES.find((p) => p.id === id)!.name;
}
