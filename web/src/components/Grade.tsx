import type { Evaluation, Move } from '../engine/types';
import { GRADES } from '../engine/types';
import { expand } from '../lib/cards';
import type { Graded, Session } from '../lib/play';
import { Card } from './Card';

const gradeStyle = [
  'bg-emerald-300 text-emerald-950',
  'bg-lime-300 text-lime-950',
  'bg-amber-300 text-amber-950',
  'bg-orange-400 text-orange-950',
  'bg-rose-500 text-white',
];

export function GradeBadge({ grade }: { grade: number }) {
  return (
    <span
      data-testid="grade-label"
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-sm font-bold ${gradeStyle[grade]}`}
    >
      {GRADES[grade]}
    </span>
  );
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
    case 'play':
      return (
        <span className="inline-flex items-center gap-1">
          <span className={verbose ? '' : 'sr-only'}>Play </span>
          <span className="fan fan-xs">
            {Array.from({ length: move.n + move.up }, (_, k) => (
              <Card key={k} rank={move.rank} copy={k} size="xs" />
            ))}
          </span>
          {move.up > 0 && move.n > 0 && (
            <span className="text-xs font-normal opacity-80">incl. {move.up} face-up</span>
          )}
        </span>
      );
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
 * further down (the same list the terminal trainer prints).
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
  const order = evaluation.moves.toSorted((a, b) => b.win - a.win);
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
              <span className="w-14 flex-none text-right font-bold tabular-nums">
                {m.win.toFixed(1)}%
              </span>
              <span className="flex min-w-0 flex-1 flex-wrap items-center gap-1">
                <MoveLabel move={move} />
              </span>
              {m.i === evaluation.best && (
                <span className="flex-none text-xs font-semibold text-emerald-300">best</span>
              )}
              {mine && <span className="flex-none text-xs font-bold text-gold">← you</span>}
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
  const { evaluation, moves, chosen, grade, loss, hinted } = graded;
  return (
    <div data-testid="grade" data-grade={grade}>
      <div className="mb-2 flex flex-wrap items-center gap-x-2 gap-y-1">
        <GradeBadge grade={grade} />
        {grade === 0 ? (
          <span className="text-sm text-felt-100/90">
            {chosen === evaluation.best
              ? 'The solver agrees with your move.'
              : 'As good as the top move, within the margin of error.'}
          </span>
        ) : (
          <span className="inline-flex flex-wrap items-center gap-1 text-sm text-felt-100/90">
            Costs about <b className="tabular-nums">{loss.toFixed(1)}</b> points of win chance.
            Better: <MoveLabel move={moves[evaluation.best]!} />
          </span>
        )}
      </div>
      <EvalList moves={moves} evaluation={evaluation} chosen={chosen} />
      <p className="mt-1.5 text-xs text-felt-300">
        Solver&apos;s estimate from {evaluation.samples} simulated games per move.
        {hinted && ' Hint used: not counted in your summary.'}
      </p>
    </div>
  );
}

export function SessionSummary({ session, onReset }: { session: Session; onReset: () => void }) {
  const { decisions, counts, lost, games, wins } = session;
  const labels = ['best', 'good', 'inaccuracies', 'mistakes', 'blunders'];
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
        Games won: {wins} of {games}. Cost is measured in points of win chance per decision; hinted
        moves are left out.
      </p>
    </div>
  );
}
