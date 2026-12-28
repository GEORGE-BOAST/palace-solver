import { useQuery } from '@tanstack/react-query';
import { Link } from '@tanstack/react-router';
import { LoaderCircle, Shuffle, StepForward } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { MoveLabel } from '../components/Grade';
import { Centre, SeatPanel } from '../components/Table';
import { Button, Panel } from '../components/ui';
import { engineClient, randomSeed } from '../engine/client';
import type { Evaluation, GameView, Thinking } from '../engine/types';
import { queryClient, tableQuery } from '../lib/query';

const PLAYERS = 2;
const SAMPLES = 300;
/** moves listed before "show all" (choosing face-up cards can have 20) */
const LIMIT = 6;

interface Spot {
  game: number;
  view: GameView;
  think: Thinking | null;
  /** decisions with a single legal move that were played without stopping */
  skipped: number;
}

/** The three ideas behind the solver, in the order it uses them. */
function Ideas({ situations }: { situations: number | undefined }) {
  const ideas = [
    {
      title: '1 · It learned by playing itself',
      body: (
        <>
          Nobody told it how to play. It played millions of games against copies of itself, and
          after every game asked of each decision: “would another move have done better?” Moves it
          regretted not making get played more next time. What is left at the end is a table of
          habits:{' '}
          {situations ? (
            <b className="tabular-nums">{situations.toLocaleString()}</b>
          ) : (
            'hundreds of thousands of'
          )}{' '}
          situations for the two-player game, each with a weight for every move.
        </>
      ),
    },
    {
      title: '2 · It squints at the table',
      body: (
        <>
          Palace has far too many exact positions to learn one by one, so the table only looks at a
          handful of facts: the lowest card it can play, what the pile asks for, how big its hand,
          the deck and the pile are, and how close the next player is to going out. Positions that
          share those facts are treated as the same situation.
        </>
      ),
    },
    {
      title: '3 · Before it moves, it imagines the hidden cards',
      body: (
        <>
          The table is a habit, not a calculation. For a sharper answer the solver deals the cards
          it cannot see in hundreds of ways that fit everything it has seen, plays each legal move
          out to the end of the game in every one of those worlds, and counts how often each move
          wins. This look-ahead is what grades your moves on the Play page.
        </>
      ),
    },
  ];
  return (
    <div className="grid gap-3 md:grid-cols-3">
      {ideas.map((i) => (
        <Panel key={i.title}>
          <h3 className="font-bold">{i.title}</h3>
          <p className="mt-1.5 text-sm text-felt-100/90">{i.body}</p>
        </Panel>
      ))}
    </div>
  );
}

function Bar({ value, tone }: { value: number; tone: 'table' | 'win' }) {
  return (
    <span className="block h-2 overflow-hidden rounded-full bg-black/40" aria-hidden="true">
      <span
        className={`block h-full rounded-full ${tone === 'table' ? 'bg-[#4592ea]' : 'bg-felt-100'}`}
        style={{ width: `${Math.max(0, Math.min(100, value))}%` }}
      />
    </span>
  );
}

/** A live position seen through the solver's eyes, one decision at a time. */
function Thinker() {
  const table = useQuery(tableQuery(PLAYERS));
  const [spot, setSpot] = useState<Spot | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);
  const token = useRef(0);
  const game = useRef(0);

  /** Move on to the next position with a real choice, then look at it both ways. */
  const show = useCallback(async (start: { game: number; view: GameView }, mine: number) => {
    const engine = engineClient();
    let all = start.view;
    let skipped = 0;
    for (;;) {
      if (all.stage === 'over') {
        if (mine === token.current) setSpot({ game: start.game, view: all, think: null, skipped });
        return;
      }
      const think = await engine.call('think', { game: start.game });
      if (mine !== token.current) return;
      if (think.moves.length > 1) {
        const view = await engine.call('view', { game: start.game, seat: all.turn });
        if (mine !== token.current) return;
        setSpot({ game: start.game, view, think, skipped });
        const ev = await engine.call('evaluate', {
          game: start.game,
          seat: all.turn,
          samples: SAMPLES,
        });
        if (mine === token.current) setEvaluation(ev);
        return;
      }
      // nothing to decide (a blind flip, a forced pick-up): play it and carry on
      all = (await engine.call('step', { game: start.game, policy: 0, samples: 0, seat: -1 })).view;
      skipped++;
    }
  }, []);

  const run = useCallback((work: (mine: number) => Promise<void>) => {
    const mine = ++token.current;
    setEvaluation(null);
    setError(null);
    work(mine).catch((e: unknown) => {
      if (mine === token.current) setError(e instanceof Error ? e.message : String(e));
    });
  }, []);

  const deal = useCallback(() => {
    run(async (mine) => {
      await queryClient.ensureQueryData(tableQuery(PLAYERS));
      const engine = engineClient();
      if (game.current) void engine.call('freeGame', { game: game.current });
      const started = await engine.call('newGame', {
        players: PLAYERS,
        seed: randomSeed(),
        seat: -1,
      });
      game.current = started.game;
      await show(started, mine);
    });
  }, [run, show]);

  const play = (index: number) => {
    if (!spot) return;
    run(async (mine) => {
      const next = await engineClient().call('apply', { game: spot.game, index, seat: -1 });
      await show({ game: spot.game, view: next.view }, mine);
    });
  };

  useEffect(() => {
    deal();
    // cancel whatever is still being worked out when the page is left
    const live = token;
    return () => {
      live.current++;
    };
  }, [deal]);

  if (table.isError || error) {
    return (
      <Panel>
        <p role="alert" className="text-sm text-rose-200">
          {error ?? 'The strategy could not be loaded.'}
        </p>
        <Button className="mt-2" onClick={deal}>
          <Shuffle className="size-4" /> Try again
        </Button>
      </Panel>
    );
  }
  if (!spot) {
    return (
      <Panel>
        <p className="flex items-center gap-2 text-sm">
          <LoaderCircle className="size-4 animate-spin" /> Dealing a game…
        </p>
      </Panel>
    );
  }

  const { view, think } = spot;
  const over = view.stage === 'over';
  const me = think?.seat ?? 0;
  const moves = view.moves ?? [];
  const tablePick = think ? think.moves.toSorted((a, b) => b.p - a.p)[0]!.i : -1;
  const best = evaluation?.best ?? -1;
  const agree = evaluation && think ? tablePick === best : null;
  // the moves that matter first: the habit's choices, then by look-ahead win chance
  const win = (i: number) => evaluation?.moves.find((x) => x.i === i)?.win ?? 0;
  const ordered = think
    ? moves.toSorted(
        (a, b) => think.moves[b.i]!.p - think.moves[a.i]!.p || win(b.i) - win(a.i) || a.i - b.i,
      )
    : moves;
  const shown = showAll ? ordered : ordered.slice(0, LIMIT);
  const bestWin = evaluation?.moves.find((m) => m.i === best)?.win ?? 0;
  const tableWin = evaluation?.moves.find((m) => m.i === tablePick)?.win ?? 0;

  return (
    <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)] lg:items-start">
      <Panel>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-bold">
            {over
              ? view.winner < 0
                ? 'Game drawn'
                : `Player ${view.winner + 1} won`
              : `What player ${me + 1} can see`}
          </h3>
          <Button onClick={deal} data-testid="how-deal">
            <Shuffle className="size-4" /> New game
          </Button>
        </div>
        {!over && (
          <p className="mt-1 text-xs text-felt-300">
            The other player’s hand is hidden from it, exactly as it would be from you.
            {spot.skipped > 0 &&
              ` (${spot.skipped} forced ${spot.skipped === 1 ? 'move was' : 'moves were'} played to get here.)`}
          </p>
        )}
        <div className="mt-2 flex flex-col gap-2">
          {view.seats.map((seat, q) => (
            <SeatPanel
              key={q}
              name={q === me && !over ? `Player ${q + 1} · deciding` : `Player ${q + 1}`}
              seat={seat}
              active={!over && q === me}
              winner={over && view.winner === q}
              compact
            />
          ))}
          <Centre view={view} />
        </div>
      </Panel>

      {think && (
        <div className="flex min-w-0 flex-col gap-3">
          <Panel>
            <h3 className="font-bold">Step 1 · What the table looks at</h3>
            <p className="mt-1 text-xs text-felt-300">
              Everything else about the position is ignored at this step.
            </p>
            <dl className="mt-2 grid gap-1.5 sm:grid-cols-2" data-testid="how-sees">
              {think.sees.map((s) => (
                <div key={s.name} className="rounded-lg bg-white/5 px-2.5 py-1.5">
                  <dt className="text-[0.7rem] tracking-wide text-felt-300 uppercase">{s.name}</dt>
                  <dd className="text-sm font-semibold">{s.value}</dd>
                </div>
              ))}
            </dl>
          </Panel>

          <Panel>
            <h3 className="font-bold">Step 2 and 3 · Habit, then look-ahead</h3>
            <p className="mt-1 text-xs text-felt-300">
              <span className="mr-1 inline-block size-2.5 rounded-full bg-[#4592ea] align-middle" />
              Habit: how often the table plays the move in this kind of situation.{' '}
              <span className="mr-1 ml-1 inline-block size-2.5 rounded-full bg-felt-100 align-middle" />
              Look-ahead: win chance of the move over {SAMPLES} imagined deals of the hidden cards.
              Tap a move to play it.
            </p>
            {!think.known && (
              <p className="mt-2 rounded-lg bg-white/5 p-2 text-xs">
                The table never met this situation in training, so here the habit is a simple rule
                of thumb.
              </p>
            )}
            <ul className="mt-2 flex flex-col gap-1.5" data-testid="how-moves">
              {shown.map((m) => {
                const t = think.moves[m.i]!;
                const e = evaluation?.moves.find((x) => x.i === m.i);
                return (
                  <li key={m.i}>
                    <button
                      type="button"
                      onClick={() => play(m.i)}
                      data-testid={`how-move-${m.i}`}
                      className="grid w-full grid-cols-2 items-center gap-x-3 gap-y-1 rounded-xl bg-white/5 px-2.5 py-2 text-left ring-1 ring-white/10 hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-gold"
                    >
                      <span className="col-span-2 flex flex-wrap items-center gap-2 text-sm font-semibold">
                        <MoveLabel move={m} verbose />
                        {m.i === tablePick && (
                          <span className="rounded bg-[#27548b] px-1.5 py-0.5 text-[0.65rem] font-bold">
                            habit
                          </span>
                        )}
                        {m.i === best && (
                          <span className="rounded bg-felt-100 px-1.5 py-0.5 text-[0.65rem] font-bold text-felt-900">
                            look-ahead
                          </span>
                        )}
                      </span>
                      <span>
                        <span className="flex justify-between text-xs">
                          <span className="text-felt-300">habit</span>
                          <span className="tabular-nums">
                            {t.cand ? `${(100 * t.p).toFixed(0)}%` : 'not considered'}
                          </span>
                        </span>
                        <Bar value={100 * t.p} tone="table" />
                      </span>
                      <span>
                        <span className="flex justify-between text-xs">
                          <span className="text-felt-300">wins</span>
                          <span className="tabular-nums">{e ? `${e.win.toFixed(0)}%` : '…'}</span>
                        </span>
                        <Bar value={e?.win ?? 0} tone="win" />
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
            {moves.length > LIMIT && (
              <button
                type="button"
                className="mt-1.5 text-xs text-felt-300 underline underline-offset-2 hover:text-felt-100"
                onClick={() => setShowAll(!showAll)}
              >
                {showAll ? 'Show fewer' : `Show all ${moves.length} moves`}
              </button>
            )}
            <p className="mt-2 min-h-10 text-sm" role="status" data-testid="how-verdict">
              {agree === null ? (
                <span className="flex items-center gap-2 text-felt-300">
                  <LoaderCircle className="size-4 animate-spin" /> Imagining {SAMPLES} deals of the
                  hidden cards…
                </span>
              ) : agree ? (
                'Habit and look-ahead agree here.'
              ) : bestWin - tableWin < 1 ? (
                'They pick different moves, but the look-ahead finds less than a point between them: either is fine.'
              ) : (
                `They disagree: the look-ahead finds a move worth ${(bestWin - tableWin).toFixed(0)} points more than the habit. With look-ahead on, the solver plays that one.`
              )}
            </p>
            <Button
              variant="primary"
              className="mt-1"
              disabled={!evaluation}
              onClick={() => play(best)}
              data-testid="how-next"
            >
              <StepForward className="size-4" /> Play the look-ahead move
            </Button>
          </Panel>
        </div>
      )}
    </div>
  );
}

export function HowPage() {
  const table = useQuery(tableQuery(PLAYERS));
  return (
    <div className="flex flex-col gap-3">
      <Panel>
        <h2 className="text-lg font-bold">How the solver thinks</h2>
        <p className="mt-1 max-w-3xl text-sm text-felt-100/90">
          Three ideas, then a real game below where you can watch them work on every decision.
        </p>
      </Panel>
      <Ideas situations={table.data?.nodes} />
      <Thinker />
      <Panel>
        <h3 className="font-bold">How good is it, and what is not proven</h3>
        <ul className="mt-1.5 list-disc space-y-1 pl-5 text-sm text-felt-100/90">
          <li>
            On habit alone it beats a sensible casual player 64% of the time in a two-player game,
            39% with three players (chance is 33%) and 29% with four (chance is 25%).
          </li>
          <li>
            With look-ahead it beat its own habit 74% of the time in two-player games. That is the
            version that grades you. It was measured for two players only: with three or four
            players its grades are a rougher guide.
          </li>
          <li>
            A neural network trained later by self-play beats the habit table 61% of the time on its
            own (40,000 two-player games). This trainer still uses the table, and table plus
            look-ahead is still the strongest player measured.
          </li>
          <li>
            It is not a proof of perfect play. The method is proven to reach the unbeatable strategy
            on a tiny 8-card version of the game, where that can be checked exactly. For the real
            game its strength is measured, not proven, and its win chances are estimates against
            opponents who play as it does.
          </li>
        </ul>
        <p className="mt-2 text-sm">
          See what it learned in{' '}
          <Link to="/study" className="underline">
            Study
          </Link>
          , or test yourself against it in{' '}
          <Link to="/" className="underline">
            Play
          </Link>
          .
        </p>
      </Panel>
    </div>
  );
}
