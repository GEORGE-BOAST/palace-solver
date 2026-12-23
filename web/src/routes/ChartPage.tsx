import { useState } from 'react';
import { Card } from '../components/Card';
import { Field, Panel, Segmented } from '../components/ui';
import { rankName } from '../lib/cards';
import { gainStep, priorityOrder, rankScores, setupChart, signed } from '../lib/chart';
import { useSettings } from '../lib/settings';

// diverging scale: blue = better face-up, red = better kept in hand, grey = no real difference
const STEP_BG: Record<number, string> = {
  [-4]: '#e25555',
  [-3]: '#b33a3a',
  [-2]: '#7f3030',
  [-1]: '#4f2c2c',
  0: '#2e3531',
  1: '#243d57',
  2: '#2b5687',
  3: '#2f6db3',
  4: '#3b8eea',
};
const LEGEND: [number, string][] = [
  [-4, '−12'],
  [-3, '−7'],
  [-2, '−3'],
  [-1, '−1'],
  [0, '≈0'],
  [1, '+1'],
  [2, '+3'],
  [3, '+7'],
  [4, '+12'],
];

export function ChartPage() {
  const settings = useSettings();
  const [players, setPlayers] = useState(settings.players);
  const [picked, setPicked] = useState<[number, number] | null>(null);
  const chart = setupChart(players);
  if (!chart) return <p className="mt-10 text-center text-felt-300">No chart data.</p>;

  const order = priorityOrder(chart);
  const scores = rankScores(chart);
  const [px, py] = picked ?? [order[0]!, order[order.length - 1]!];
  const g = chart.gain[px]![py]!;
  const se = chart.se[px]![py]!;
  const clear = gainStep(g, se) !== 0;
  const [better, worse] = g >= 0 ? [px, py] : [py, px];

  return (
    <div className="flex flex-col gap-3">
      <Panel>
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="max-w-2xl">
            <h2 className="text-lg font-bold">Which cards to put face-up</h2>
            <p className="mt-1 text-sm text-felt-300">
              Before play you choose three of your six cards to go face-up. This chart is the
              solver&apos;s answer to &ldquo;I hold both of these and only one can go up: which one,
              and how much does it matter?&rdquo;
            </p>
          </div>
          <Field label="Players">
            <Segmented
              label="Number of players"
              value={String(players)}
              onChange={(v) => {
                setPlayers(Number(v));
                setPicked(null);
              }}
              options={[2, 3, 4].map((n) => ({ value: String(n), label: String(n) }))}
            />
          </Field>
        </div>
      </Panel>

      <Panel>
        <h3 className="text-xs font-semibold tracking-wide text-felt-300 uppercase">
          Priority order · best face-up card first
        </h3>
        <ol className="mt-2 flex flex-wrap gap-x-2 gap-y-3" data-testid="priority">
          {order.map((r, k) => (
            <li key={r} className="flex flex-col items-center gap-1" data-rank={r}>
              <span className="text-[0.65rem] text-felt-300 tabular-nums">{k + 1}</span>
              <Card rank={r} size="sm" />
              <span className="text-xs font-bold tabular-nums">{signed(scores[r]!)}</span>
              <span
                className="text-[0.65rem] text-felt-300 tabular-nums"
                title={`When dealt a ${rankName(r)}, the solver's best choice puts one face-up this often`}
              >
                {chart.held[r] ? Math.round((100 * chart.up[r]!) / chart.held[r]!) : 0}%
              </span>
            </li>
          ))}
        </ol>
        <p className="mt-2 text-xs text-felt-300">
          Under each card: its average gain in points of win chance over the other ranks, and how
          often the solver&apos;s best choice puts it face-up when it is dealt.
        </p>
      </Panel>

      <Panel>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-xs font-semibold tracking-wide text-felt-300 uppercase">
            Row card face-up, column card kept in hand
          </h3>
          <span className="text-xs text-felt-300">points of win chance · tap a cell</span>
        </div>

        <div className="-mx-1 mt-2 overflow-x-auto px-1 pb-1">
          <table className="w-full min-w-[21rem] border-separate border-spacing-[2px] text-center">
            <caption className="sr-only">
              Gain in points of win chance from putting the row card face-up and keeping the column
              card in hand, rather than the other way round
            </caption>
            <thead>
              <tr>
                <th scope="col" className="w-7 text-[0.6rem] font-normal text-felt-300">
                  up ╲ hand
                </th>
                {order.map((y) => (
                  <th key={y} scope="col" className="text-xs font-bold sm:text-sm">
                    {rankName(y)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody data-testid="matrix">
              {order.map((x) => (
                <tr key={x}>
                  <th scope="row" className="pr-1 text-right text-xs font-bold sm:text-sm">
                    {rankName(x)}
                  </th>
                  {order.map((y) => {
                    if (x === y) return <td key={y} className="rounded bg-black/20" />;
                    const v = chart.gain[x]![y]!;
                    const step = gainStep(v, chart.se[x]![y]!);
                    const on = px === x && py === y;
                    return (
                      <td key={y} className="p-0">
                        <button
                          type="button"
                          onClick={() => setPicked([x, y])}
                          aria-pressed={on}
                          aria-label={`${rankName(x)} face-up, ${rankName(y)} in hand: ${signed(v)} points`}
                          title={`${rankName(x)} up, ${rankName(y)} in hand: ${signed(v)} ±${chart.se[x]![y]!.toFixed(1)}`}
                          data-step={step}
                          style={{ backgroundColor: STEP_BG[step] }}
                          className={`block h-7 w-full rounded text-[0.62rem] font-semibold tabular-nums sm:h-9 sm:text-sm ${
                            step === 0 ? 'text-white/55' : 'text-white'
                          } ${on ? 'outline-2 outline-offset-1 outline-gold' : ''} focus-visible:outline-2 focus-visible:outline-gold`}
                        >
                          <span className="sm:hidden">{signed(v, 0)}</span>
                          <span className="hidden sm:inline">{signed(v)}</span>
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-felt-300">
          <span>Keep the row card in hand</span>
          <span className="flex gap-[2px]" aria-hidden="true">
            {LEGEND.map(([step, label]) => (
              <span
                key={step}
                style={{ backgroundColor: STEP_BG[step] }}
                className="grid h-5 w-8 place-items-center rounded text-[0.6rem] font-semibold text-white"
              >
                {label}
              </span>
            ))}
          </span>
          <span>Put the row card face-up</span>
        </div>

        <div
          className="mt-3 flex flex-wrap items-center gap-3 rounded-xl bg-white/5 p-3"
          role="status"
          data-testid="cell-detail"
        >
          <span className="flex gap-1">
            <Card rank={px} size="sm" />
            <Card rank={py} size="sm" />
          </span>
          <p className="min-w-0 flex-1 text-sm">
            {clear ? (
              <>
                Holding both a {rankName(px)} and a {rankName(py)}:{' '}
                <b>
                  put the {rankName(better)} face-up and keep the {rankName(worse)}
                </b>
                . Worth about <b className="tabular-nums">{Math.abs(g).toFixed(1)}</b> points of win
                chance.
              </>
            ) : (
              <>
                Holding both a {rankName(px)} and a {rankName(py)}:{' '}
                <b>it makes no clear difference</b> which one goes face-up (
                <span className="tabular-nums">{signed(g)}</span> points for the {rankName(px)}).
              </>
            )}{' '}
            <span className="text-felt-300">
              ±{se.toFixed(1)}, from {chart.n[px]![py]} deals.
            </span>
          </p>
        </div>
      </Panel>

      <p className="px-1 text-xs text-felt-300">
        How this was made: {chart.deals.toLocaleString()} random deals for {players} players. For
        each deal every way of choosing three face-up cards was played out{' '}
        {chart.samples.toLocaleString()} times with the solver&apos;s strategy, and choices that
        differ by one card were compared. Numbers are averages over the other cards you might hold,
        so a particular hand can differ: in a game, use Hint on the face-up choice for the exact
        figures. Grey cells are differences under 1 point or within the margin of error.
      </p>
    </div>
  );
}
