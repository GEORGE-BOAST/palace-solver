import { Pause, Play } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Button, Panel, Segmented } from '../components/ui';
import { rankName } from '../lib/cards';
import { HEAT_COLOURS, HEAT_STEPS, heatStyle } from '../lib/heat';
import {
  PICK_UP,
  SPOT_ROUND,
  spotCell,
  spotColumns,
  spotController,
  SPOT_ROWS,
} from '../lib/spots';
import { useStore } from '../lib/store';

const ROWS = Array.from({ length: SPOT_ROWS }, (_, r) => r).toReversed();

const rowName = (row: number) => (row === PICK_UP ? 'Pick up' : rankName(row));

/** What the pile asks for, as a column header and as a phrase. */
function demand(column: number): { head: string; phrase: string } {
  if (column === 0)
    return { head: 'any', phrase: 'there is nothing to beat (empty pile, or only 3s)' };
  const r = column - 1;
  if (r === 0) return { head: '2', phrase: 'a 2 is on top, so anything can be played' };
  if (r === 5) return { head: '≤7', phrase: 'the pile needs a 7 or lower' };
  return { head: `${rankName(r)}+`, phrase: `the pile needs ${rankName(r)} or higher` };
}

/**
 * In-play spots, laid out like a strategy chart: columns are what the pile demands, rows
 * are the move, and each cell is how often the solver makes that move when it is legal.
 */
export function SpotGrid({ players }: { players: number }) {
  const st = useStore(spotController.store);
  const [phase, setPhase] = useState<'0' | '1'>('0');
  const [picked, setPicked] = useState<[number, number] | null>(null);

  useEffect(() => {
    void spotController.open(players);
    return () => spotController.stop();
  }, [players]);

  const current = st.players === players;
  const games = current ? st.totals.games : 0;
  const ph = Number(phase);
  const columns = current ? spotColumns(st.totals, ph) : [];
  const sel = picked && columns.includes(picked[0]) ? picked : null;
  const selCell = sel ? spotCell(st.totals, ph, sel[0], sel[1]) : null;

  return (
    <Panel>
      <h2 className="text-lg font-bold">What the solver plays from its hand</h2>
      <p className="mt-1 text-sm text-felt-300">
        Columns are what the pile demands, rows are the move. Each cell is how often the solver
        makes that move when it is legal, in percent, counted over games it plays against itself. A
        column can add up to more than 100 because several moves are usually legal at once. “Pick
        up” counts only the times it was a choice: pick-ups forced by having no playable card are
        left out.{' '}
        {st.saved > 0 && current
          ? `Starts from ${st.saved.toLocaleString()} games simulated in advance with this version of the solver; press Simulate to add more in your browser.`
          : 'Simulated in your browser.'}
      </p>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button
          variant="primary"
          data-testid="spot-toggle"
          onClick={() => (st.running ? spotController.stop() : void spotController.start())}
        >
          {st.running ? <Pause className="size-4" /> : <Play className="size-4" />}
          {st.running
            ? 'Pause'
            : games >= st.target
              ? `Simulate ${SPOT_ROUND.toLocaleString()} more`
              : 'Simulate'}
        </Button>
        <p className="text-sm" role="status" data-testid="spot-progress" data-games={games}>
          <b className="tabular-nums">{games.toLocaleString()}</b> games
        </p>
        <Segmented
          label="Stage of the game"
          value={phase}
          onChange={setPhase}
          options={[
            { value: '0', label: 'Deck has cards' },
            { value: '1', label: 'Deck empty' },
          ]}
        />
        {games > 0 && !st.running && (
          <button
            type="button"
            className="ml-auto text-xs text-felt-300 underline underline-offset-2 hover:text-felt-100"
            onClick={() => spotController.reset()}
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

      {columns.length > 0 && (
        <>
          <div className="-mx-1 mt-3 overflow-x-auto px-1 pb-1">
            <table
              className="w-full min-w-[21rem] border-separate border-spacing-[2px] text-center"
              data-testid="spot-grid"
            >
              <caption className="sr-only">
                How often the solver makes each move when it is legal, by what the pile demands
              </caption>
              <thead>
                <tr>
                  <th scope="col" className="text-[0.6rem] font-normal text-felt-300">
                    play ╲ pile
                  </th>
                  {columns.map((c) => (
                    <th key={c} scope="col" className="text-xs font-bold sm:text-sm">
                      {demand(c).head}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {ROWS.map((row) => (
                  <tr key={row}>
                    <th
                      scope="row"
                      className="pr-1 text-right text-xs font-bold whitespace-nowrap sm:text-sm"
                    >
                      {rowName(row)}
                    </th>
                    {columns.map((c) => {
                      const cell = spotCell(st.totals, ph, c, row);
                      if (cell.n === 0) return <td key={c} className="rounded bg-black/20" />;
                      const on = sel?.[0] === c && sel?.[1] === row;
                      const step =
                        cell.pct === null
                          ? null
                          : Math.min(HEAT_STEPS - 1, Math.floor((HEAT_STEPS * cell.pct) / 100));
                      return (
                        <td key={c} className="p-0">
                          <button
                            type="button"
                            onClick={() => setPicked([c, row])}
                            aria-pressed={on}
                            aria-label={`${rowName(row)} when ${demand(c).phrase}: ${
                              cell.pct === null ? 'too few spots' : `${cell.pct.toFixed(0)}%`
                            }`}
                            data-cell={`${c}-${row}`}
                            style={heatStyle(step)}
                            className={`block h-7 w-full rounded text-[0.68rem] font-semibold tabular-nums sm:h-8 sm:text-xs ${
                              on ? 'outline-2 outline-offset-1 outline-gold' : ''
                            } focus-visible:outline-2 focus-visible:outline-gold`}
                          >
                            {cell.pct === null ? '·' : cell.pct.toFixed(0)}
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
            <span>0%</span>
            <span className="flex gap-[2px]" aria-hidden="true">
              {HEAT_COLOURS.map((c) => (
                <span key={c} style={{ backgroundColor: c }} className="h-3 w-6 rounded-sm" />
              ))}
            </span>
            <span>100% of the times it was legal</span>
            <span>· empty cells cannot happen · a dot means too few spots yet</span>
          </div>

          <p
            className="mt-2 rounded-xl bg-white/5 p-2.5 text-sm"
            role="status"
            data-testid="spot-detail"
          >
            {sel && selCell ? (
              <>
                When {demand(sel[0]).phrase} and{' '}
                {sel[1] === PICK_UP
                  ? 'the pile can be picked up'
                  : `you hold a playable ${rankName(sel[1])}`}
                :{' '}
                {selCell.pct === null ? (
                  <b>too few spots so far</b>
                ) : (
                  <>
                    the solver {sel[1] === PICK_UP ? 'picks up' : `plays the ${rankName(sel[1])}`}{' '}
                    <b className="tabular-nums">{selCell.pct.toFixed(0)}%</b> of the time
                  </>
                )}
                <span className="text-felt-300">
                  {' '}
                  ({selCell.n.toLocaleString()} spots,{' '}
                  {phase === '0' ? 'cards left in the deck' : 'deck empty'}).
                </span>
              </>
            ) : (
              <span className="text-felt-300">Tap a cell to read it as a sentence.</span>
            )}
          </p>
        </>
      )}
    </Panel>
  );
}
