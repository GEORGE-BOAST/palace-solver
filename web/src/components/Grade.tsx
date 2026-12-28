import type { Evaluation, Move } from '../engine/types';
import { GRADES } from '../engine/types';
import { expand, rankName } from '../lib/cards';
import { tooClose, winMargin, type Graded, type Session } from '../lib/play';
import { Card } from './Card';

const gradeStyle = [
  'bg-emerald-300 text-emerald-950',
  'bg-lime-300 text-lime-950',
  'bg-amber-300 text-amber-950',
  'bg-orange-400 text-orange-950',
  'bg-rose-500 text-white',
];

/** What the grades mean, in points of win chance lost against the top move. */
export const GRADE_SCALE =
  'Good: under 2 points lost. Inaccuracy: under 5. Mistake: under 10. Blunder: 10 or more. Under half a point, or a gap inside the margin of error, counts as no loss.';

/**
 * `close` marks a move that is not the look-ahead's top move but cannot be told apart
 * from it: it costs nothing in the summary, but calling it "Best" would be wrong.
 */
export function GradeBadge({ grade, close }: { grade: number; close?: boolean }) {
  const near = close && grade === 0;
  return (
    <span
      data-testid="grade-label"
      title={GRADE_SCALE}
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-sm font-bold ${
        near ? 'bg-felt-100 text-felt-900' : gradeStyle[grade]
      }`}
    >
      {near ? 'Too close to call' : GRADES[grade]}
    </span>
  );
}

/** A move in plain words, for tooltips and screen readers. */
export function moveTitle(move: Move): string {
  switch (move.kind) {
    case 'setup':
      return `Put ${expand(move.cards).map(rankName).join(', ')} face-up`;
    case 'play': {
      const n = move.n + move.up;
      const name = rankName(move.rank);
      const what =
        n === 1 ? `${name === 'A' || name === '8' ? 'an' : 'a'} ${name}` : `${n} × ${name}`;
      return move.up > 0 && move.n > 0
        ? `Play ${what} (${move.up} from your face-up cards)`
        : move.up > 0
          ? `Play ${what} from your face-up cards`
          : `Play ${what}`;
    }
    case 'pickup':
      return 'Pick up the pile';
    case 'take':
      return `Take the pile and your face-up ${rankName(move.rank)}`;
    case 'flip':
      return 'Flip a face-down card';
  }
}

/** A move drawn as small cards plus words. */
export function MoveLabel({ move, verbose }: { move: Move; verbose?: boolean }) {
  switch (move.kind) {
    case 'setup':
      return (
        <span className="inline-flex items-center gap-1">
          <span className="sr-only">Face-up: </span>
          {expand(move.cards).map((r, k) => (
            <Card key={k} rank={r} copy={k} size="xs" />
          ))}
        </span>
      );
    case 'play': {
      const n = move.n + move.up;
      return (
        <span className="inline-flex items-center gap-1">
          <span className={verbose ? '' : 'sr-only'}>Play </span>
          <Card rank={move.rank} size="xs" />
          {n > 1 && <span className="font-bold tabular-nums">×{n}</span>}
          {move.up > 0 && move.n > 0 && (
            <span className="text-xs font-normal opacity-80">incl. {move.up} face-up</span>
          )}
        </span>
      );
    }
    case 'pickup':
      return <span>Pick up the pile</span>;
    case 'take':
      return (
        <span className="inline-flex items-center gap-1">
          Take the pile and <Card rank={move.rank} size="xs" />
        </span>
      );
    case 'flip':
      return <span>Flip a face-down card</span>;
  }
}

/**
 * Win chance of each option, best first: the top eight, plus the chosen move if it is
 * further down (the same list the terminal trainer prints). Win chances are whole
 * percents; the right-hand figure is the gap to the top move with its 95% margin.
 */
export function EvalList({
  moves,
  evaluation,
  chosen,
  onPick,
}: {
  moves: Move[];
  evaluation: Evaluation;
  chosen?: number;
  onPick?: (index: number) => void;
}) {
  const order = evaluation.moves.toSorted(
    (a, b) => Number(b.i === evaluation.best) - Number(a.i === evaluation.best) || b.win - a.win,
  );
  const top = order.slice(0, 8);
  if (chosen !== undefined && !top.some((m) => m.i === chosen)) {
    top.push(evaluation.moves[chosen]!);
  }
  const hiddenCount = order.length - top.length;
  return (
    <div>
      <ul className="flex flex-col gap-1" data-testid="eval-list">
        {top.map((m) => {
          const move = moves[m.i]!;
          const mine = m.i === chosen;
          const row = (
            <>
              <span className="w-10 flex-none text-right font-bold tabular-nums">
                {m.win.toFixed(0)}%
              </span>
              <span className="flex min-w-0 flex-1 flex-wrap items-center gap-1">
                <MoveLabel move={move} />
              </span>
              {mine && <span className="flex-none text-xs font-bold text-gold">← you</span>}
              {m.i === evaluation.best ? (
                <span className="flex-none text-xs font-semibold text-emerald-300">top</span>
              ) : (
                <span
                  className="flex-none text-xs text-felt-300 tabular-nums"
                  title="Points of win chance behind the top move, with the 95% margin on that gap"
                >
                  {tooClose(evaluation, m.i) ? 'too close · ' : ''}−{Math.max(0, m.loss).toFixed(0)}{' '}
                  ±{(2 * m.se).toFixed(0)}
                </span>
              )}
            </>
          );
          const cls = `flex w-full items-center gap-2 rounded-lg px-2 py-1 text-left text-sm ${
            mine ? 'bg-white/15 ring-1 ring-gold/60' : 'bg-white/5'
          }`;
          return (
            <li key={m.i}>
              {onPick ? (
                <button
                  type="button"
                  className={`${cls} hover:bg-white/15 focus-visible:outline-2 focus-visible:outline-gold`}
                  onClick={() => onPick(m.i)}
                >
                  {row}
                </button>
              ) : (
                <div className={cls}>{row}</div>
              )}
            </li>
          );
        })}
      </ul>
      {hiddenCount > 0 && (
        <p className="mt-1 text-xs text-felt-300">… {hiddenCount} more options not shown</p>
      )}
    </div>
  );
}

export function GradePanel({ graded }: { graded: Graded }) {
  const { evaluation, moves, chosen, grade, loss, hinted, close, gap, margin } = graded;
  const each = winMargin(evaluation.moves[chosen]!.win, evaluation.samples);
  return (
    <div data-testid="grade" data-grade={grade} data-close={close}>
      <div className="mb-2 flex flex-wrap items-center gap-x-2 gap-y-1">
        <GradeBadge grade={grade} close={close} />
        {grade === 0 ? (
          <span className="text-sm text-felt-100/90">
            {close
              ? `Not the look-ahead’s top move, but the gap (${gap.toFixed(0)} ±${margin.toFixed(0)} points) is inside the margin of error. Counted as no loss.`
              : 'The solver agrees with your move.'}
          </span>
        ) : (
          <span className="inline-flex flex-wrap items-center gap-1 text-sm text-felt-100/90">
            Costs about{' '}
            <b className="tabular-nums">
              {loss.toFixed(0)} ±{margin.toFixed(0)}
            </b>{' '}
            points of win chance. Better: <MoveLabel move={moves[evaluation.best]!} />
          </span>
        )}
      </div>
      <EvalList moves={moves} evaluation={evaluation} chosen={chosen} />
      {graded.deck === 0 && grade >= 2 && (
        <p className="mt-1.5 rounded-lg bg-white/5 p-2 text-xs" data-testid="endgame-note">
          With the deck empty, the lowest card is often not the best play. No simple rule for when
          to play higher has held up in testing, so these spots have to be judged one at a time.
        </p>
      )}
      <p className="mt-1.5 text-xs text-felt-300">
        Estimates from {evaluation.samples} simulated games per move: each win chance is good to
        about ±{each.toFixed(0)} points, and the right-hand figure is the gap to the top move.
        {graded.players > 2 &&
          ' The look-ahead was measured for two players; with three or four it is a rougher guide.'}
        {hinted && ' Hint used: not counted in your summary.'}
      </p>
      <p className="mt-1 text-xs text-felt-300">{GRADE_SCALE}</p>
    </div>
  );
}

export function SessionSummary({ session, onReset }: { session: Session; onReset: () => void }) {
  const { decisions, counts, lost, games, wins, draws } = session;
  const labels = ['no loss', 'good', 'inaccuracies', 'mistakes', 'blunders'];
  return (
    <div data-testid="summary">
      <div className="flex items-baseline justify-between gap-2">
        <p className="text-sm">
          <b className="tabular-nums" data-testid="summary-decisions">
            {decisions}
          </b>{' '}
          graded decision{decisions === 1 ? '' : 's'}
          {decisions > 0 && (
            <>
              {' · average cost '}
              <b className="tabular-nums">{(lost / decisions).toFixed(2)}</b> points
            </>
          )}
        </p>
        {(decisions > 0 || games > 0) && (
          <button
            type="button"
            onClick={onReset}
            className="text-xs text-felt-300 underline underline-offset-2 hover:text-felt-100"
          >
            reset
          </button>
        )}
      </div>
      <ul className="mt-2 grid grid-cols-5 gap-1 text-center">
        {counts.map((c, g) => (
          <li key={g} className="rounded-lg bg-white/5 px-1 py-1.5">
            <div className="text-base font-bold tabular-nums">{c}</div>
            <div className="text-[0.6rem] text-felt-300">{labels[g]}</div>
          </li>
        ))}
      </ul>
      <p className="mt-2 text-xs text-felt-300">
        Games won: {wins} of {games}
        {draws > 0 && ` (${draws} drawn at the 400-action limit)`}. Cost is measured in points of
        win chance per decision; hinted moves are left out. Kept on this device.
      </p>
    </div>
  );
}
