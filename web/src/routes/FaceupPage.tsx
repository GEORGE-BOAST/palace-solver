import { useQuery } from '@tanstack/react-query';
import { Eraser, LoaderCircle, Pause, Play, Shuffle } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { Card, EmptySlot } from '../components/Card';
import { GradeBadge } from '../components/Grade';
import { Button, Field, Panel, Segmented } from '../components/ui';
import { engineClient, randomSeed } from '../engine/client';
import { expand, rankName } from '../lib/cards';
import {
  containsAll,
  faceupController,
  rankAverages,
  rankSets,
  ROUND,
  type SetRow,
} from '../lib/faceup';
import { queryClient, tableQuery } from '../lib/query';
import { HEAT_COLOURS, heatStep, heatStyle } from '../lib/heat';
import { winMargin } from '../lib/play';
import { useSettings } from '../lib/settings';
import { SpotGrid } from './SpotGrid';
import { useStore } from '../lib/store';

const RANKS = Array.from({ length: 13 }, (_, r) => r);

/** Pick up to `max` cards by rank (at most four of each). */
function RankPicker({
  value,
  onChange,
  max,
  label,
  testId,
}: {
  value: number[];
  onChange: (v: number[]) => void;
  max: number;
  label: string;
  testId: string;
}) {
  const count = (r: number) => value.filter((x) => x === r).length;
  const add = (r: number) => {
    if (value.length < max && count(r) < 4) onChange([...value, r].toSorted((a, b) => a - b));
  };
  const removeAt = (k: number) => onChange(value.filter((_, j) => j !== k));
  return (
    <div className="flex flex-col gap-2" data-testid={testId}>
      <div
        className="flex min-h-12 flex-wrap items-center gap-1.5"
        aria-label={`${label}: chosen cards`}
      >
        {value.map((r, k) => (
          <Card
            key={k}
            rank={r}
            copy={k}
            size="sm"
            onClick={() => removeAt(k)}
            testId={`${testId}-chosen`}
          />
        ))}
        {Array.from({ length: max - value.length }, (_, k) => (
          <EmptySlot key={k} size="sm" />
        ))}
      </div>
      <div className="flex flex-wrap gap-1" role="group" aria-label={`${label}: add a card`}>
        {RANKS.map((r) => (
          <button
            key={r}
            type="button"
            disabled={value.length >= max || count(r) >= 4}
            onClick={() => add(r)}
            data-testid={`${testId}-add-${r}`}
            aria-label={`Add ${rankName(r)}`}
            className="min-h-10 min-w-9 rounded-lg bg-white/10 px-2 text-sm font-bold ring-1 ring-white/20 transition ring-inset hover:bg-white/20 focus-visible:outline-2 focus-visible:outline-gold disabled:opacity-30"
          >
            {rankName(r)}
          </button>
        ))}
      </div>
    </div>
  );
}

function Cards({ ranks }: { ranks: number[] }) {
  return (
    <span className="inline-flex gap-0.5">
      {ranks.map((r, k) => (
        <Card key={k} rank={r} copy={k} size="xs" />
      ))}
    </span>
  );
}

/** Part 1: the six cards in front of you, every way to split them. */
function SixCards({ players }: { players: number }) {
  const [six, setSix] = useState<number[]>([]);
  const samples = useSettings().gradeSamples;
  const ready = six.length === 6;
  const result = useQuery({
    queryKey: ['eval-hand', players, six.join('.'), samples],
    queryFn: async () => {
      await queryClient.ensureQueryData(tableQuery(players));
      return engineClient().call('evalHand', { players, ranks: six, samples, seed: randomSeed() });
    },
    enabled: ready,
    staleTime: Infinity,
  });

  const randomDeal = () => {
    const deck = RANKS.flatMap((r) => [r, r, r, r]);
    const out: number[] = [];
    for (let k = 0; k < 6; k++)
      out.push(deck.splice(Math.floor(Math.random() * deck.length), 1)[0]!);
    setSix(out.toSorted((a, b) => a - b));
  };

  const best = result.data?.best;
  // best first; ties in the estimate keep the engine's pick on top
  const rows = result.data
    ? result.data.moves.toSorted(
        (a, b) => Number(b.i === best) - Number(a.i === best) || b.win - a.win,
      )
    : [];
  return (
    <Panel>
      <h2 className="text-lg font-bold">Your six cards</h2>
      <p className="mt-1 mb-3 text-sm text-felt-300">
        Enter the six cards you were dealt to see every way of choosing three to go face-up, best
        first. Worked out on the spot from {samples} simulated games per choice.
      </p>
      <RankPicker value={six} onChange={setSix} max={6} label="Your six cards" testId="six" />
      <div className="mt-3 flex flex-wrap gap-2">
        <Button onClick={randomDeal} data-testid="six-random">
          <Shuffle className="size-4" /> Random deal
        </Button>
        <Button variant="ghost" onClick={() => setSix([])} disabled={six.length === 0}>
          <Eraser className="size-4" /> Clear
        </Button>
      </div>

      <div className="mt-3" aria-live="polite">
        {!ready && (
          <p className="text-sm text-felt-300">
            {six.length === 0 ? 'Pick six cards above.' : `${6 - six.length} more to go.`}
          </p>
        )}
        {ready && result.isPending && (
          <p className="flex items-center gap-2 text-sm text-felt-300" role="status">
            <LoaderCircle className="size-4 animate-spin" /> Simulating…
          </p>
        )}
        {result.isError && (
          <p className="text-sm text-rose-200" role="alert">
            {result.error.message}
          </p>
        )}
        {ready && result.data && (
          <>
            <div className="mb-1 hidden grid-cols-[3rem_1fr_1fr_8.5rem] gap-2 px-2 text-[0.65rem] font-semibold tracking-wider text-felt-300 uppercase sm:grid">
              <span className="text-right">Win</span>
              <span>Face-up</span>
              <span>Keep in hand</span>
              <span className="text-right">Behind the top</span>
            </div>
            <ol className="flex flex-col gap-1" data-testid="six-results">
              {rows.map((m) => {
                const upRanks = expand(m.cards);
                const hand = [...six];
                for (const r of upRanks) hand.splice(hand.indexOf(r), 1);
                const isBest = m.i === result.data.best;
                return (
                  <li
                    key={m.i}
                    className={`grid grid-cols-[2.75rem_auto_1fr] items-center gap-x-2 gap-y-1 rounded-lg px-2 py-1 text-sm sm:grid-cols-[3rem_1fr_1fr_8.5rem] ${
                      isBest ? 'bg-white/15 ring-1 ring-gold/60' : 'bg-white/5'
                    }`}
                  >
                    <span className="text-right font-bold tabular-nums">{m.win.toFixed(0)}%</span>
                    <Cards ranks={upRanks} />
                    {/* on a phone the kept cards go on a second line, so nothing overlaps */}
                    <span className="col-span-2 col-start-2 row-start-2 flex items-center gap-1.5 sm:col-span-1 sm:col-start-auto sm:row-start-auto">
                      <span className="text-[0.65rem] tracking-wider text-felt-300 uppercase sm:hidden">
                        keep
                      </span>
                      <Cards ranks={hand} />
                    </span>
                    <span className="col-start-3 row-start-1 flex flex-wrap items-center justify-end gap-x-1.5 text-xs tabular-nums sm:col-start-auto sm:row-start-auto">
                      {isBest ? (
                        <span className="font-semibold text-emerald-300">best</span>
                      ) : (
                        <>
                          <span>
                            −{Math.max(0, m.loss).toFixed(0)} ±{(2 * m.se).toFixed(0)}
                          </span>
                          {m.grade === 0 ? (
                            <span
                              className="text-felt-300"
                              title="The gap to the best choice is inside the margin of error"
                            >
                              too close to call
                            </span>
                          ) : (
                            <GradeBadge grade={m.grade} />
                          )}
                        </>
                      )}
                    </span>
                  </li>
                );
              })}
            </ol>
            <p className="mt-2 text-xs text-felt-300">
              The right-hand figure is points of win chance behind the best choice, with the 95%
              margin on that gap; the label is the grade the choice would get in a game. Win chances
              themselves are good to about ±{winMargin(50, result.data.samples).toFixed(0)} points
              at {result.data.samples} games per choice.
            </p>
          </>
        )}
      </div>
    </Panel>
  );
}

const HIGH_TO_LOW = RANKS.toReversed();
type Metric = 'win' | 'picked' | 'dealt';

/**
 * A 13 x 13 grid in the style of a poker starting-hand chart. A face-up set has three
 * cards, so one card is fixed (the anchor) and the rows and columns are the other two.
 */
function SetGrid({ ranked }: { ranked: SetRow[] }) {
  const [anchor, setAnchor] = useState(8);
  const [picked, setPicked] = useState<[number, number]>([12, 12]);
  const [metric, setMetric] = useState<Metric>('win');
  const value = (r: SetRow) =>
    metric === 'win' ? r.win : metric === 'picked' ? r.picked : r.dealt;
  const byKey = useMemo(
    () => new Map(ranked.map((r, k) => [r.ranks.join('-'), { row: r, place: k + 1 }])),
    [ranked],
  );
  const values = ranked.map(value).filter((v): v is number => v !== null);
  const lo = metric === 'win' ? Math.min(...values) : 0;
  const hi = Math.max(...values, lo + 1e-6);
  const findWith = (a: number, x: number, y: number) =>
    byKey.get([a, x, y].toSorted((p, q) => p - q).join('-'))!;
  const find = (x: number, y: number) => findWith(anchor, x, y);
  const heat = (v: number | null) => heatStyle(v === null ? null : heatStep(v, lo, hi));
  // what a cell's number means, for the caption, tooltips and screen readers
  const meaning =
    metric === 'win'
      ? 'Win chance'
      : metric === 'picked'
        ? 'How often the solver picks it when it can'
        : 'Share of deals in which it is possible';
  const spoken = (v: number | null) => (v === null ? 'never dealt so far' : `${show(v)}%`);
  const show = (v: number | null) =>
    v === null ? '·' : metric === 'dealt' && v < 1 ? v.toFixed(1) : v.toFixed(0);
  const sel = find(picked[0], picked[1]);

  return (
    <div data-testid="set-grid">
      <h3 className="mt-4 text-xs font-semibold tracking-wide text-felt-300 uppercase">
        Grid · one face-up card fixed, rows and columns are the other two
      </h3>
      <div className="mt-1.5">
        <Segmented<Metric>
          label="What the cells show"
          value={metric}
          onChange={setMetric}
          options={[
            { value: 'win', label: 'Win chance' },
            { value: 'picked', label: 'Solver picks it' },
            { value: 'dealt', label: 'How often dealt' },
          ]}
        />
        <p className="mt-1 text-xs text-felt-300">
          {metric === 'win' &&
            'Win chance in percent with this face-up set and three random cards in hand.'}
          {metric === 'picked' &&
            'When a deal allows this set, how often the solver’s strategy chooses it, in percent. The strategy treats 4/5/6, 8/9 and J/Q alike and takes the higher card of a group.'}
          {metric === 'dealt' &&
            'Percent of random six-card deals in which you could choose this set.'}
        </p>
      </div>
      <p className="mt-3 text-xs text-felt-300">
        All 455 sets at once: one small grid per fixed card, laid out like the large grid below
        (rows and columns are the other two cards, ace first). Tap one to enlarge it.
      </p>
      <div
        className="mt-1.5 grid grid-cols-[repeat(auto-fill,minmax(4.75rem,1fr))] gap-2"
        data-testid="set-overview"
      >
        {HIGH_TO_LOW.map((a) => (
          <button
            key={a}
            type="button"
            aria-pressed={anchor === a}
            aria-label={`Sets with a ${rankName(a)}`}
            data-testid={`overview-${a}`}
            onClick={() => setAnchor(a)}
            className="rounded-lg p-1 ring-1 ring-white/15 ring-inset hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-gold aria-pressed:bg-white/10 aria-pressed:ring-2 aria-pressed:ring-gold"
          >
            <span className="block pb-0.5 text-left text-xs font-bold">{rankName(a)} +</span>
            <span className="grid grid-cols-[repeat(13,1fr)] gap-px" aria-hidden="true">
              {HIGH_TO_LOW.map((x) =>
                HIGH_TO_LOW.map((y) => (
                  <span
                    key={`${x}-${y}`}
                    className="aspect-square rounded-[1px]"
                    style={{ backgroundColor: heat(value(findWith(a, x, y).row)).backgroundColor }}
                  />
                )),
              )}
            </span>
          </button>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-1" role="group" aria-label="Fixed card">
        <span className="mr-1 text-sm">With a</span>
        {HIGH_TO_LOW.map((r) => (
          <button
            key={r}
            type="button"
            aria-pressed={anchor === r}
            data-testid={`anchor-${r}`}
            onClick={() => setAnchor(r)}
            className="min-h-9 min-w-8 rounded-lg bg-white/10 px-1.5 text-sm font-bold ring-1 ring-white/20 ring-inset hover:bg-white/20 focus-visible:outline-2 focus-visible:outline-gold aria-pressed:bg-felt-100 aria-pressed:text-felt-900"
          >
            {rankName(r)}
          </button>
        ))}
        <span className="ml-1 text-sm">face-up, plus:</span>
      </div>

      <div className="-mx-1 mt-2 overflow-x-auto px-1 pb-1">
        <table className="w-full min-w-[21rem] border-separate border-spacing-[2px] text-center">
          <caption className="sr-only">
            {meaning}, in percent, for the face-up set made of a {rankName(anchor)}, the row card
            and the column card
          </caption>
          <thead>
            <tr>
              <td />
              {HIGH_TO_LOW.map((y) => (
                <th key={y} scope="col" className="text-xs font-bold sm:text-sm">
                  {rankName(y)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {HIGH_TO_LOW.map((x) => (
              <tr key={x}>
                <th scope="row" className="pr-1 text-right text-xs font-bold sm:text-sm">
                  {rankName(x)}
                </th>
                {HIGH_TO_LOW.map((y) => {
                  const { row } = find(x, y);
                  const on = picked[0] === x && picked[1] === y;
                  return (
                    <td key={y} className="p-0">
                      <button
                        type="button"
                        onClick={() => setPicked([x, y])}
                        aria-pressed={on}
                        aria-label={`${rankName(anchor)}, ${rankName(x)}, ${rankName(y)}: ${spoken(value(row))}`}
                        title={`${row.ranks.map(rankName).join(' ')} · ${meaning}: ${spoken(value(row))}`}
                        data-value={value(row) ?? ''}
                        style={heat(value(row))}
                        className={`block h-7 w-full rounded text-[0.68rem] font-semibold tabular-nums sm:h-8 sm:text-xs ${
                          x === y ? 'ring-1 ring-white/40 ring-inset' : ''
                        } ${on ? 'outline-2 outline-offset-1 outline-gold' : ''} focus-visible:outline-2 focus-visible:outline-gold`}
                      >
                        {show(value(row))}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-felt-300">
        <span className="tabular-nums">{lo.toFixed(0)}%</span>
        <span className="flex gap-[2px]" aria-hidden="true">
          {HEAT_COLOURS.map((c) => (
            <span key={c} style={{ backgroundColor: c }} className="h-3 w-6 rounded-sm" />
          ))}
        </span>
        <span className="tabular-nums">{hi.toFixed(0)}%</span>
        <span>· outlined cells on the diagonal are pairs</span>
      </div>

      <p
        className="mt-2 flex flex-wrap items-center gap-2 rounded-xl bg-white/5 p-2.5 text-sm"
        role="status"
        data-testid="grid-detail"
      >
        <Cards ranks={sel.row.ranks} />
        <span>
          <b className="tabular-nums">{sel.row.win.toFixed(1)}%</b>{' '}
          <span className="text-felt-300">±{sel.row.margin.toFixed(1)}</span> · number{' '}
          <b className="tabular-nums">{sel.place}</b> of {ranked.length} sets
          <span className="text-felt-300">
            {' '}
            · possible in {sel.row.dealt.toFixed(sel.row.dealt < 1 ? 2 : 1)}% of deals
            {sel.row.picked !== null && ` · solver picks it ${sel.row.picked.toFixed(0)}% of those`}
          </span>
        </span>
      </p>
    </div>
  );
}

/** Part 2: all 455 possible face-up sets, ranked by simulation running in the page. */
function SetRanking({ players }: { players: number }) {
  const st = useStore(faceupController.store);
  const [need, setNeed] = useState<number[]>([]);
  const [all, setAll] = useState(false);

  useEffect(() => {
    // saved results if there are any, otherwise a first round straight away
    void faceupController.open(players);
    return () => faceupController.stop();
  }, [players]);

  const current = st.players === players;
  const ranked = useMemo(
    () => (current ? rankSets(st.totals, players) : []),
    [current, st.totals, players],
  );
  const position = useMemo(() => new Map(ranked.map((r, k) => [r.index, k + 1])), [ranked]);
  const shown = ranked.filter((r) => containsAll(r.ranks, need));
  const visible = all ? shown : shown.slice(0, 25);
  const averages = useMemo(() => rankAverages(ranked), [ranked]);
  const byCard = RANKS.toSorted((a, b) => averages[b]! - averages[a]!);
  const games = current ? st.totals.games : 0;
  const margin = ranked.length ? ranked[Math.floor(ranked.length / 2)]!.margin : 0;
  const top = ranked[0]?.win ?? 100;

  return (
    <Panel>
      <h2 className="text-lg font-bold">Every face-up set, ranked</h2>
      <p className="mt-1 text-sm text-felt-300">
        Win chance when your three face-up cards are exactly these, your hand is three random other
        cards, and everyone plays the solver&apos;s strategy.{' '}
        {st.saved > 0 && current
          ? `Starts from ${st.saved.toLocaleString()} games per set simulated in advance with this version of the solver; press Simulate to add more in your browser.`
          : 'All 455 possible sets are simulated in your browser; the numbers sharpen as more games are played.'}
      </p>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button
          variant="primary"
          data-testid="rank-toggle"
          onClick={() => (st.running ? faceupController.stop() : void faceupController.start())}
        >
          {st.running ? <Pause className="size-4" /> : <Play className="size-4" />}
          {st.running ? 'Pause' : games >= st.target ? `Simulate ${ROUND} more` : 'Simulate'}
        </Button>
        <p className="text-sm" role="status" data-testid="rank-progress" data-games={games}>
          <b className="tabular-nums">{games.toLocaleString()}</b> games per set
          {games > 0 && (
            <span className="text-felt-300">
              {' '}
              · each number is good to about ±{margin.toFixed(1)}
            </span>
          )}
        </p>
        {games > 0 && !st.running && (
          <button
            type="button"
            className="ml-auto text-xs text-felt-300 underline underline-offset-2 hover:text-felt-100"
            onClick={() => faceupController.reset()}
          >
            start over
          </button>
        )}
      </div>
      <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-black/40" aria-hidden="true">
        <div
          className="h-full rounded-full bg-gold transition-[width]"
          style={{ width: `${Math.min(100, (100 * games) / st.target)}%` }}
        />
      </div>
      {st.error && (
        <p className="mt-2 text-sm text-rose-200" role="alert">
          {st.error}
        </p>
      )}

      {ranked.length > 0 && (
        <>
          <h3 className="mt-4 text-xs font-semibold tracking-wide text-felt-300 uppercase">
            By card · average of the sets that contain it
          </h3>
          <ol className="mt-1.5 flex flex-wrap gap-x-2 gap-y-2" data-testid="by-card">
            {byCard.map((r) => (
              <li key={r} className="flex flex-col items-center gap-0.5" data-rank={r}>
                <Card rank={r} size="xs" />
                <span className="text-[0.7rem] font-semibold tabular-nums">
                  {averages[r]!.toFixed(0)}%
                </span>
              </li>
            ))}
          </ol>

          <SetGrid ranked={ranked} />

          <h3 className="mt-5 text-xs font-semibold tracking-wide text-felt-300 uppercase">
            Full list
          </h3>
          <div className="mt-1.5">
            <Field label="Only sets that contain (up to three cards)">
              <RankPicker value={need} onChange={setNeed} max={3} label="Filter" testId="need" />
            </Field>
          </div>

          <div className="mt-3 mb-1 flex items-baseline justify-between text-xs text-felt-300">
            <span>
              {shown.length} of {ranked.length} sets
            </span>
            <span>chance level is {(100 / players).toFixed(0)}%</span>
          </div>
          <ol className="flex flex-col gap-1" data-testid="rank-list">
            {visible.map((row) => (
              <li
                key={row.index}
                data-set={row.ranks.join('-')}
                className="grid grid-cols-[2rem_auto_1fr_auto] items-center gap-2 rounded-lg bg-white/5 px-2 py-1 text-sm"
              >
                <span className="text-right text-xs text-felt-300 tabular-nums">
                  {position.get(row.index)}
                </span>
                <span className="flex gap-0.5">
                  {row.ranks.map((r, k) => (
                    <Card key={k} rank={r} copy={k} size="xs" />
                  ))}
                </span>
                <span className="h-2 overflow-hidden rounded-full bg-black/30" aria-hidden="true">
                  <span
                    className="block h-full rounded-full bg-felt-300"
                    style={{ width: `${(100 * row.win) / top}%` }}
                  />
                </span>
                <span className="text-right tabular-nums">
                  <b>{row.win.toFixed(1)}%</b>{' '}
                  <span className="text-xs text-felt-300">±{row.margin.toFixed(1)}</span>
                </span>
              </li>
            ))}
          </ol>
          {shown.length > 25 && (
            <Button variant="ghost" className="mt-2" onClick={() => setAll(!all)}>
              {all ? 'Show the top 25' : `Show all ${shown.length}`}
            </Button>
          )}
        </>
      )}
    </Panel>
  );
}

export function FaceupPage() {
  const settings = useSettings();
  const [players, setPlayers] = useState(settings.players);
  const [view, setView] = useState<'faceup' | 'spots'>('faceup');
  return (
    <div className="flex flex-col gap-3">
      <Panel>
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="max-w-2xl">
            <h2 className="text-lg font-bold">Study the solver</h2>
            <p className="mt-1 text-sm text-felt-300">
              Every number here comes from simulated games. The page opens with games simulated in
              advance with this version of the solver, and Simulate adds more in your browser.
            </p>
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <Field label="Study">
              <Segmented
                label="What to study"
                value={view}
                onChange={setView}
                options={[
                  { value: 'faceup', label: 'Face-up choice' },
                  { value: 'spots', label: 'In-play spots' },
                ]}
              />
            </Field>
            <Field label="Players">
              <Segmented
                label="Number of players"
                value={String(players)}
                onChange={(v) => setPlayers(Number(v))}
                options={[2, 3, 4].map((n) => ({ value: String(n), label: String(n) }))}
              />
            </Field>
          </div>
        </div>
      </Panel>
      {view === 'faceup' ? (
        <div className="grid gap-3 lg:grid-cols-2 lg:items-start">
          <SixCards key={players} players={players} />
          <SetRanking players={players} />
        </div>
      ) : (
        <SpotGrid players={players} />
      )}
    </div>
  );
}
