import { useQuery } from '@tanstack/react-query';
import { Layers, Lightbulb, LoaderCircle, RotateCcw, Settings2, Trophy } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Card, CardBack, EmptySlot } from '../components/Card';
import {
  EvalList,
  GradeBadge,
  GradePanel,
  MoveLabel,
  moveTitle,
  SessionSummary,
} from '../components/Grade';
import { Centre, EventLog, SeatPanel } from '../components/Table';
import { Button, Field, Panel, Picker, Segmented, Sheet } from '../components/ui';
import { POLICIES, type Evaluation, type GameView, type Move } from '../engine/types';
import { expand, rankName, total } from '../lib/cards';
import { ACTION_LIMIT, ACTION_WARNING, playController } from '../lib/play';
import { tableQuery } from '../lib/query';
import { updateSettings, useSettings, type Pace, type Settings } from '../lib/settings';
import { useStore } from '../lib/store';

const playerOptions = [2, 3, 4].map((n) => ({ value: String(n), label: String(n) }));
const opponentOptions = POLICIES.filter(
  (p) => p.id === 'search' || p.id === 'table' || p.id === 'casual',
).map((p) => ({ value: p.id as Settings['opponent'], label: p.name, hint: p.blurb }));

function GameOptions() {
  const s = useSettings();
  return (
    <div className="grid grid-cols-[auto_1fr] items-end gap-3">
      <Field label="Players">
        <Segmented
          label="Number of players"
          value={String(s.players)}
          onChange={(v) => updateSettings({ players: Number(v) })}
          options={playerOptions}
        />
      </Field>
      <Field label="Opponents">
        <Picker
          label="Opponent strength"
          testId="opponent"
          value={s.opponent}
          onChange={(opponent) => updateSettings({ opponent })}
          options={opponentOptions}
        />
      </Field>
    </div>
  );
}

function SettingsSheet() {
  const s = useSettings();
  return (
    <Sheet
      title="Settings"
      description="Players and opponents apply from the next game."
      trigger={
        <Button variant="ghost" aria-label="Settings" className="px-3">
          <Settings2 className="size-5" />
        </Button>
      }
    >
      <div className="flex flex-col gap-4">
        <GameOptions />
        <Field label="Opponent pace">
          <Segmented<Pace>
            label="Opponent pace"
            value={s.pace}
            onChange={(pace) => updateSettings({ pace })}
            options={[
              { value: 'slow', label: 'Slow' },
              { value: 'normal', label: 'Normal' },
              { value: 'fast', label: 'Fast' },
              { value: 'instant', label: 'Instant' },
            ]}
          />
        </Field>
        <Field label="Grading accuracy (simulated games per move)">
          <Segmented
            label="Grading accuracy"
            value={String(s.gradeSamples)}
            onChange={(v) => updateSettings({ gradeSamples: Number(v) })}
            options={[
              { value: '200', label: '200' },
              { value: '600', label: '600' },
              { value: '1500', label: '1500' },
            ]}
          />
          <span className="text-xs text-felt-300">
            More games give steadier numbers and take longer.
          </span>
        </Field>
      </div>
    </Sheet>
  );
}

function CountSheet({ view }: { view: GameView }) {
  const n = total(view.unseen);
  return (
    <Sheet
      title="Card count"
      description="Cards you have not seen yet: the deck, face-down cards and hidden hand cards."
      trigger={
        <Button data-testid="count-button">
          <Layers className="size-4" />
          Count
        </Button>
      }
    >
      <ul className="grid grid-cols-5 gap-x-2 gap-y-3 sm:grid-cols-7" data-testid="count-panel">
        {view.unseen.map((c, r) => (
          <li key={r} className={`flex flex-col items-center gap-1 ${c === 0 ? 'opacity-35' : ''}`}>
            <Card rank={r} size="sm" />
            <span
              className="text-sm font-bold tabular-nums"
              aria-label={`${c} unseen ${rankName(r)}`}
            >
              ×{c}
            </span>
          </li>
        ))}
      </ul>
      <p className="mt-4 text-sm text-felt-300">
        {n} unseen in total · {view.burned} burned · {view.deck} left in the deck
      </p>
    </Sheet>
  );
}

function WinTag({ evaluation, index }: { evaluation: Evaluation | null; index: number }) {
  if (!evaluation) return null;
  const m = evaluation.moves[index]!;
  return (
    <span
      className={`rounded-md px-1.5 py-0.5 text-xs font-bold tabular-nums ${
        index === evaluation.best ? 'bg-emerald-300 text-emerald-950' : 'bg-black/30 text-felt-100'
      }`}
    >
      {m.win.toFixed(0)}%
    </span>
  );
}

/** Choose three of six cards to put face-up by tapping them. */
function SetupChooser({
  moves,
  hand,
  hint,
  disabled,
}: {
  moves: Move[];
  hand: number[];
  hint: Evaluation | null;
  disabled: boolean;
}) {
  const [picked, setPicked] = useState<boolean[]>(() => hand.map(() => false));
  const count = picked.filter(Boolean).length;
  const index = useMemo(() => {
    const want = Array.from({ length: 13 }, () => 0);
    hand.forEach((r, k) => {
      if (picked[k]) want[r]! += 1;
    });
    return moves.findIndex((m) => m.kind === 'setup' && m.cards.every((c, r) => c === want[r]));
  }, [moves, hand, picked]);

  const toggle = (k: number) =>
    setPicked((p) => {
      if (!p[k] && p.filter(Boolean).length >= 3) return p;
      return p.map((v, j) => (j === k ? !v : v));
    });
  const pickMove = (i: number) => {
    const m = moves[i];
    if (!m || m.kind !== 'setup') return;
    const left = [...m.cards];
    setPicked(
      hand.map((r) => {
        if (left[r]! > 0) {
          left[r]! -= 1;
          return true;
        }
        return false;
      }),
    );
  };

  return (
    <div className="flex flex-col gap-3">
      <div>
        <h2 className="text-base font-bold">Choose three cards to put face-up</h2>
        <p className="text-sm text-felt-300">
          The other three are your starting hand. Face-up cards are played late in the game.
        </p>
      </div>
      <div
        className="setup-cards flex justify-center gap-1.5 pt-3 sm:gap-2"
        data-testid="setup-cards"
      >
        {hand.map((r, k) => (
          <Card
            key={k}
            rank={r}
            copy={k}
            size="lg"
            selected={picked[k]}
            onClick={() => toggle(k)}
            testId={`setup-card-${k}`}
          />
        ))}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-sm text-felt-300">{count} of 3 chosen</span>
        <div className="flex items-center gap-2">
          {index >= 0 && <WinTag evaluation={hint} index={index} />}
          <Button
            variant="primary"
            data-testid="confirm-setup"
            disabled={disabled || index < 0}
            onClick={() => void playController.choose(index)}
          >
            Put these face-up
          </Button>
        </div>
      </div>
      {hint && (
        <div>
          <p className="mb-1 text-xs font-semibold tracking-wide text-felt-300 uppercase">
            Hint · win chance by choice (tap to select)
          </p>
          <EvalList moves={moves} evaluation={hint} onPick={pickMove} />
        </div>
      )}
    </div>
  );
}

function MoveButtons({
  moves,
  hint,
  disabled,
}: {
  moves: Move[];
  hint: Evaluation | null;
  disabled: boolean;
}) {
  return (
    <div className="flex flex-wrap gap-2" data-testid="moves">
      {moves.map((m) => (
        <button
          key={m.i}
          type="button"
          disabled={disabled}
          data-testid={`move-${m.i}`}
          title={moveTitle(m)}
          onClick={() => void playController.choose(m.i)}
          className={`inline-flex min-h-12 items-center gap-2 rounded-xl px-3 py-1.5 text-sm font-semibold ring-1 transition ring-inset focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-gold disabled:cursor-not-allowed disabled:opacity-50 ${
            m.kind === 'pickup' || m.kind === 'take'
              ? 'bg-rose-950/50 text-rose-100 ring-rose-300/30 hover:bg-rose-900/60'
              : 'bg-white/10 text-felt-100 ring-white/25 hover:bg-white/20'
          }`}
        >
          <MoveLabel move={m} verbose />
          <WinTag evaluation={hint} index={m.i} />
        </button>
      ))}
    </div>
  );
}

/** The user's own cards. */
function YourCards({ view }: { view: GameView }) {
  const me = view.seats[view.seat]!;
  const hand = expand(me.hand ?? []);
  return (
    <div className="flex flex-col gap-2">
      <div className="flex gap-5">
        <div>
          <span className="text-[0.65rem] font-semibold tracking-wider text-felt-300 uppercase">
            Face-up
          </span>
          <div className="mt-0.5 flex gap-1">
            {me.upN > 0 ? (
              expand(me.up).map((r, k) => <Card key={k} rank={r} copy={k} size="sm" />)
            ) : (
              <EmptySlot size="sm" />
            )}
          </div>
        </div>
        <div>
          <span className="text-[0.65rem] font-semibold tracking-wider text-felt-300 uppercase">
            Face-down
          </span>
          <div className="mt-0.5 flex gap-1">
            {me.down > 0 ? (
              Array.from({ length: me.down }, (_, k) => <CardBack key={k} size="sm" />)
            ) : (
              <EmptySlot size="sm" />
            )}
          </div>
        </div>
      </div>
      <div>
        <span className="text-[0.65rem] font-semibold tracking-wider text-felt-300 uppercase">
          Your hand · {me.handN}
        </span>
        <div className="mt-0.5 flex min-h-16 flex-wrap gap-1" data-testid="hand">
          {hand.length === 0 && <span className="text-sm text-felt-300">empty</span>}
          {hand.map((r, k) => (
            <Card key={k} rank={r} copy={k} size={hand.length > 12 ? 'sm' : 'md'} />
          ))}
        </div>
      </div>
    </div>
  );
}

/** "New game" while a game is running: asks first, because the game cannot be brought back. */
function AbandonGame() {
  const [asking, setAsking] = useState(false);
  if (!asking) {
    return (
      <Button
        variant="ghost"
        className="ml-auto"
        data-testid="new-game"
        onClick={() => setAsking(true)}
      >
        <RotateCcw className="size-4" /> New game
      </Button>
    );
  }
  return (
    <span className="ml-auto flex flex-wrap items-center gap-2" role="group" aria-label="New game">
      <span className="text-sm">Abandon this game?</span>
      <Button
        variant="primary"
        data-testid="new-game-confirm"
        onClick={() => void playController.newGame()}
      >
        Yes, deal again
      </Button>
      <Button data-testid="new-game-cancel" onClick={() => setAsking(false)}>
        Keep playing
      </Button>
    </span>
  );
}

function StartCard() {
  const s = useSettings();
  const table = useQuery(tableQuery(s.players));
  return (
    <Panel className="mx-auto mt-6 max-w-md p-5">
      <h2 className="text-xl font-bold">Practise against the solver</h2>
      <p className="mt-1 mb-4 text-sm text-felt-300">
        Play a seat of Palace. After each of your moves you see the win chance of every option and
        what your choice cost.
      </p>
      <GameOptions />
      <Button
        variant="primary"
        className="mt-5 w-full"
        data-testid="deal"
        onClick={() => void playController.newGame()}
      >
        Deal
      </Button>
      <p className="mt-3 text-xs text-felt-300" data-testid="table-status">
        {table.isPending && 'Loading the strategy table…'}
        {table.isError && `Could not load the strategy table: ${table.error.message}`}
        {table.isSuccess &&
          `Strategy table ready: ${table.data.nodes.toLocaleString()} decision points.`}
      </p>
    </Panel>
  );
}

export function PlayPage() {
  const st = useStore(playController.store);
  const { view, seat, busy, hint, last, status } = st;
  if (status === 'idle') return <StartCard />;
  if (status === 'error') {
    return (
      <Panel className="mx-auto mt-6 max-w-md p-5">
        <h2 className="text-lg font-bold">Something went wrong</h2>
        <p className="mt-1 text-sm text-rose-200" role="alert">
          {st.error}
        </p>
        <Button className="mt-4" variant="primary" onClick={() => void playController.newGame()}>
          Try again
        </Button>
      </Panel>
    );
  }
  if (!view) {
    return (
      <p className="mt-10 flex items-center justify-center gap-2 text-felt-300" role="status">
        <LoaderCircle className="size-5 animate-spin" /> Loading the strategy table…
      </p>
    );
  }

  const myTurn = status === 'playing' && view.turn === seat && view.moves !== null;
  const moves = view.moves ?? [];
  const name = (q: number) => (q === seat ? 'You' : `Player ${q + 1}`);
  const others = view.seats.map((s, q) => ({ s, q })).filter(({ q }) => q !== seat);
  const canHint = myTurn && !busy && !hint && moves.length > 1;

  let prompt: string;
  if (status === 'over') {
    prompt =
      view.winner < 0
        ? `Game drawn: it reached the ${ACTION_LIMIT}-action limit.`
        : view.winner === seat
          ? 'You win!'
          : `${name(view.winner)} wins.`;
  } else if (busy === 'grading') prompt = 'Grading your move…';
  else if (busy === 'hint') prompt = 'Working out the numbers…';
  else if (myTurn) prompt = moves.length === 1 ? 'Your turn: only one option.' : 'Your turn.';
  else if (view.stage === 'setup') prompt = `${name(view.turn)} is choosing face-up cards…`;
  else prompt = `${name(view.turn)} is thinking…`;

  return (
    <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_22rem] lg:items-start">
      <div className="flex min-w-0 flex-col gap-3">
        <div
          className={`grid gap-2 ${others.length === 1 ? 'grid-cols-1' : others.length === 2 ? 'grid-cols-2' : 'grid-cols-3'}`}
        >
          {others.map(({ s, q }) => (
            <SeatPanel
              key={q}
              name={name(q)}
              seat={s}
              active={status === 'playing' && view.turn === q}
              winner={status === 'over' && view.winner === q}
              compact={others.length > 1}
            />
          ))}
        </div>

        {view.stage !== 'setup' && <Centre view={view} />}

        <Panel
          className={`${myTurn ? 'ring-gold/80' : ''} ${status === 'over' && view.winner === seat ? 'ring-2 ring-gold' : ''}`}
        >
          <div className="mb-2 flex items-center justify-between gap-2">
            <p
              className="flex items-center gap-2 text-base font-bold"
              role="status"
              data-testid="prompt"
              data-status={status}
              data-my-turn={myTurn && !busy}
              data-ply={view.ply}
            >
              {status === 'over' && view.winner === seat && <Trophy className="size-5 text-gold" />}
              {busy && (
                <span className="late">
                  <LoaderCircle className="size-4 animate-spin text-felt-300" />
                </span>
              )}
              {prompt}
            </p>
            <span className="flex-none text-xs text-felt-300">
              You are seat {seat + 1} of {view.players}
            </span>
          </div>

          {status === 'playing' && view.ply >= ACTION_WARNING && (
            <p
              className="mb-2 rounded-lg bg-amber-300/15 px-2.5 py-1.5 text-sm text-amber-100 ring-1 ring-amber-300/40"
              role="status"
              data-testid="limit-warning"
            >
              Action {view.ply} of {ACTION_LIMIT}. A game that reaches {ACTION_LIMIT} actions is
              called a draw.
            </p>
          )}

          {last && view.stage !== 'setup' && (
            <p
              className="mb-2 flex flex-wrap items-center gap-2 text-sm lg:hidden"
              data-testid="grade-inline"
            >
              <span className="text-felt-300">Last move:</span>
              <GradeBadge grade={last.grade} close={last.close} />
              {last.grade > 0 && (
                <span className="text-felt-100/90">
                  −{last.loss.toFixed(0)} ±{last.margin.toFixed(0)} points
                </span>
              )}
              <button
                type="button"
                className="text-felt-300 underline underline-offset-2"
                onClick={() =>
                  document.getElementById('last-decision')?.scrollIntoView({ behavior: 'smooth' })
                }
              >
                details
              </button>
            </p>
          )}

          {view.stage === 'setup' ? (
            myTurn ? (
              <SetupChooser
                key={st.game}
                moves={moves}
                hand={expand(view.seats[seat]!.hand ?? [])}
                hint={hint}
                disabled={busy !== null}
              />
            ) : (
              <YourCards view={view} />
            )
          ) : (
            <>
              <YourCards view={view} />
              {myTurn && (
                <div className="mt-3">
                  <MoveButtons moves={moves} hint={hint} disabled={busy !== null} />
                </div>
              )}
            </>
          )}

          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-white/10 pt-3">
            {status === 'over' ? (
              <Button
                variant="primary"
                data-testid="new-game"
                onClick={() => void playController.newGame()}
              >
                <RotateCcw className="size-4" /> New game
              </Button>
            ) : (
              <>
                <Button
                  data-testid="hint-button"
                  disabled={!canHint}
                  onClick={() => void playController.requestHint()}
                  title="Show the solver's numbers before you choose (the move is then not counted)"
                >
                  <Lightbulb className="size-4" />
                  {hint ? 'Hint shown' : 'Hint'}
                </Button>
                <CountSheet view={view} />
                <AbandonGame key={st.game} />
              </>
            )}
            <SettingsSheet />
          </div>
        </Panel>
      </div>

      <div className="flex min-w-0 flex-col gap-3">
        <Panel>
          <h2
            id="last-decision"
            className="mb-2 scroll-mt-4 text-xs font-semibold tracking-wide text-felt-300 uppercase"
          >
            Your last decision
          </h2>
          {last ? (
            <GradePanel graded={last} />
          ) : (
            <p className="text-sm text-felt-300">
              Make a move with more than one option and its grade appears here.
            </p>
          )}
        </Panel>
        <Panel>
          <h2 className="mb-2 text-xs font-semibold tracking-wide text-felt-300 uppercase">
            Session
          </h2>
          <SessionSummary session={st.session} onReset={() => playController.resetSession()} />
        </Panel>
        <Panel>
          <h2 className="mb-2 text-xs font-semibold tracking-wide text-felt-300 uppercase">
            What happened
          </h2>
          <EventLog log={st.log} limit={12} />
        </Panel>
      </div>
    </div>
  );
}
