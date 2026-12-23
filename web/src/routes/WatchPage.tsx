import * as Slider from '@radix-ui/react-slider';
import { useQuery } from '@tanstack/react-query';
import { LoaderCircle, Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import { useEffect } from 'react';
import { Centre, EventLog, SeatPanel } from '../components/Table';
import { Button, Field, Panel, Picker, Segmented } from '../components/ui';
import { POLICIES, policyName, type PolicyId } from '../engine/types';
import { tableQuery } from '../lib/query';
import { updateSettings, useSettings, WATCH_DELAYS } from '../lib/settings';
import { useStore } from '../lib/store';
import { watchController } from '../lib/watch';

const policyOptions = POLICIES.map((p) => ({ value: p.id, label: p.name, hint: p.blurb }));
const speedNames = ['Slow', 'Steady', 'Brisk', 'Fast', 'Max'];

export function WatchPage() {
  const s = useSettings();
  const st = useStore(watchController.store);
  const table = useQuery(tableQuery(s.watchPlayers));
  const { view, status, running } = st;

  // deal the first game on arrival; pause when leaving the page
  useEffect(() => {
    if (watchController.store.get().status === 'idle') void watchController.newGame(false);
    return () => watchController.setRunning(false);
  }, []);

  const setPolicy = (seat: number, id: PolicyId) => {
    const next = [...s.watchPolicies];
    next[seat] = id;
    updateSettings({ watchPolicies: next });
  };
  const setPlayers = (n: number) => {
    updateSettings({ watchPlayers: n });
    void watchController.newGame();
  };

  const over = status === 'over';
  let headline = 'Dealing…';
  if (status === 'error') headline = st.error ?? 'Something went wrong';
  else if (view && over) {
    headline = view.winner < 0 ? 'Game drawn (too long).' : `Player ${view.winner + 1} wins.`;
  } else if (view) {
    headline =
      view.stage === 'setup'
        ? `Player ${view.turn + 1} is choosing face-up cards`
        : `Player ${view.turn + 1} to play`;
  }

  return (
    <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_22rem] lg:items-start">
      <div className="flex min-w-0 flex-col gap-3">
        <Panel>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="primary"
              data-testid="watch-toggle"
              disabled={status === 'loading' || status === 'error'}
              onClick={() => watchController.setRunning(!running)}
            >
              {running ? <Pause className="size-4" /> : <Play className="size-4" />}
              {running ? 'Pause' : over ? 'Play next game' : 'Play'}
            </Button>
            <Button
              data-testid="watch-step"
              disabled={running || status !== 'ready' || st.thinking}
              onClick={() => void watchController.step()}
            >
              <StepForward className="size-4" /> Step
            </Button>
            <Button data-testid="watch-new" onClick={() => void watchController.newGame()}>
              <RotateCcw className="size-4" /> New game
            </Button>
            <div className="ml-auto flex min-w-44 flex-1 items-center gap-3 sm:flex-none">
              <span className="w-12 flex-none text-xs font-semibold text-felt-300">
                {speedNames[s.watchSpeed]}
              </span>
              <Slider.Root
                className="relative flex h-11 w-full touch-none items-center select-none sm:w-40"
                min={0}
                max={WATCH_DELAYS.length - 1}
                step={1}
                value={[s.watchSpeed]}
                onValueChange={([v]) => updateSettings({ watchSpeed: v ?? 0 })}
              >
                <Slider.Track className="relative h-1.5 grow rounded-full bg-black/40">
                  <Slider.Range className="absolute h-full rounded-full bg-gold" />
                </Slider.Track>
                <Slider.Thumb
                  aria-label="Speed"
                  className="block size-6 rounded-full bg-felt-100 shadow-md ring-1 ring-black/30 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-gold"
                />
              </Slider.Root>
            </div>
          </div>
          <p
            className="mt-3 flex items-center gap-2 text-base font-bold"
            role="status"
            data-testid="watch-status"
            data-status={status}
          >
            {st.thinking && running && s.watchSpeed < 4 && (
              <LoaderCircle className="size-4 animate-spin text-felt-300" />
            )}
            {headline}
            {view && <span className="text-xs font-normal text-felt-300">move {view.ply}</span>}
          </p>
        </Panel>

        {view && view.stage !== 'setup' && <Centre view={view} />}

        {view && (
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {view.seats.map((seat, q) => (
              <SeatPanel
                key={q}
                name={`Player ${q + 1}`}
                subtitle={policyName(s.watchPolicies[q] ?? 'casual')}
                seat={seat}
                active={!over && view.turn === q}
                winner={over && view.winner === q}
              />
            ))}
          </div>
        )}
      </div>

      <div className="flex min-w-0 flex-col gap-3">
        <Panel>
          <h2 className="mb-2 text-xs font-semibold tracking-wide text-felt-300 uppercase">
            Players
          </h2>
          <div className="flex flex-col gap-3">
            <Field label="How many">
              <Segmented
                label="Number of players"
                value={String(s.watchPlayers)}
                onChange={(v) => setPlayers(Number(v))}
                options={[2, 3, 4].map((n) => ({ value: String(n), label: String(n) }))}
              />
            </Field>
            {Array.from({ length: s.watchPlayers }, (_, q) => (
              <Field key={q} label={`Player ${q + 1}`}>
                <Picker
                  label={`Player ${q + 1} strategy`}
                  testId={`watch-policy-${q}`}
                  value={s.watchPolicies[q] ?? 'casual'}
                  onChange={(id) => setPolicy(q, id)}
                  options={policyOptions}
                />
              </Field>
            ))}
            <label className="flex min-h-11 items-center gap-2 text-sm">
              <input
                type="checkbox"
                className="size-5 accent-[var(--color-gold)]"
                checked={s.watchAuto}
                onChange={(e) => updateSettings({ watchAuto: e.target.checked })}
              />
              Keep dealing new games
            </label>
            {table.isError && (
              <p className="text-sm text-rose-200" role="alert">
                Could not load the strategy table: {table.error.message}
              </p>
            )}
          </div>
        </Panel>
        <Panel>
          <div className="mb-2 flex items-baseline justify-between">
            <h2 className="text-xs font-semibold tracking-wide text-felt-300 uppercase">
              Results · {st.tally.games} game{st.tally.games === 1 ? '' : 's'}
            </h2>
            {st.tally.games > 0 && (
              <button
                type="button"
                className="text-xs text-felt-300 underline underline-offset-2 hover:text-felt-100"
                onClick={() => watchController.resetTally()}
              >
                reset
              </button>
            )}
          </div>
          <ul className="flex flex-col gap-1 text-sm" data-testid="tally">
            {Array.from({ length: s.watchPlayers }, (_, q) => (
              <li key={q} className="flex justify-between gap-2">
                <span>
                  Player {q + 1}{' '}
                  <span className="text-felt-300">
                    · {policyName(s.watchPolicies[q] ?? 'casual')}
                  </span>
                </span>
                <b className="tabular-nums">{st.tally.wins[q]}</b>
              </li>
            ))}
            {st.tally.draws > 0 && (
              <li className="flex justify-between gap-2 text-felt-300">
                <span>Drawn</span>
                <b className="tabular-nums">{st.tally.draws}</b>
              </li>
            )}
          </ul>
        </Panel>
        <Panel>
          <h2 className="mb-2 text-xs font-semibold tracking-wide text-felt-300 uppercase">
            What happened
          </h2>
          <EventLog log={st.log} limit={14} />
        </Panel>
      </div>
    </div>
  );
}
