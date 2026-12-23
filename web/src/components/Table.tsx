import { Flame } from 'lucide-react';
import type { ReactNode } from 'react';
import type { GameView, SeatView } from '../engine/types';
import { cardsText, groups, rankName, total } from '../lib/cards';
import type { LogEntry } from '../lib/narrate';
import { BackRow, Card, CardBack, CardRow, EmptySlot, type CardSize } from './Card';

function Label({ children }: { children: ReactNode }) {
  return (
    <span className="text-[0.65rem] font-semibold tracking-wider text-felt-300 uppercase">
      {children}
    </span>
  );
}

/** A hand the viewer cannot see: the cards they watched being picked up, the rest as backs. */
function HiddenHand({ seat, size }: { seat: SeatView; size: CardSize }) {
  const known = total(seat.known);
  const hidden = seat.handN - known;
  if (seat.handN === 0) return <span className="text-sm text-felt-300">no cards</span>;
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {hidden > 0 && <CardBack size={size} count={hidden} label={`${hidden} hidden hand cards`} />}
      {known > 0 && (
        <div title="You saw these being picked up" className="flex flex-wrap gap-1">
          <CardRow counts={seat.known} size={size} />
        </div>
      )}
    </div>
  );
}

export function SeatPanel({
  name,
  subtitle,
  seat,
  active,
  winner,
  compact,
}: {
  name: string;
  subtitle?: string;
  seat: SeatView;
  active: boolean;
  winner: boolean;
  compact?: boolean;
}) {
  const size: CardSize = compact ? 'xs' : 'sm';
  return (
    <section
      data-testid="seat"
      data-active={active}
      className={`rounded-2xl p-2.5 ring-1 transition ${
        active ? 'bg-white/12 ring-gold/80' : 'bg-black/20 ring-white/10'
      } ${winner ? 'ring-2 ring-gold' : ''}`}
    >
      <header className="mb-1.5 flex items-baseline justify-between gap-2">
        <h3 className="truncate text-sm font-bold">
          {name}
          {winner && <span className="ml-1.5 text-gold">wins</span>}
        </h3>
        {subtitle && <span className="truncate text-xs text-felt-300">{subtitle}</span>}
      </header>
      <div className="flex flex-col gap-1.5">
        <div>
          <Label>
            Hand · {seat.handN}
            {seat.hand === null && total(seat.known) > 0 && ` (${total(seat.known)} seen)`}
          </Label>
          <div className="mt-0.5 min-h-8">
            {seat.hand ? (
              <CardRow
                counts={seat.hand}
                size={size}
                empty={<span className="text-sm text-felt-300">no cards</span>}
              />
            ) : (
              <HiddenHand seat={seat} size={size} />
            )}
          </div>
        </div>
        <div className={compact ? 'flex flex-col gap-1.5' : 'flex gap-4'}>
          <div>
            <Label>Face-up</Label>
            <div className="mt-0.5 flex min-h-8 gap-1">
              {seat.upHidden ? (
                <BackRow n={seat.upN} size={size} label="face-up cards, not revealed yet" />
              ) : (
                <CardRow counts={seat.up} size={size} empty={<EmptySlot size={size} />} />
              )}
            </div>
          </div>
          <div>
            <Label>Face-down</Label>
            <div className="mt-0.5 flex min-h-8 gap-1">
              {seat.down > 0 ? (
                Array.from({ length: seat.down }, (_, k) => <CardBack key={k} size={size} />)
              ) : (
                <EmptySlot size={size} />
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

/** Deck, pile and burned cards. */
export function Centre({ view }: { view: GameView }) {
  const { pile } = view;
  const under = pile.top === 1 && pile.n > 0;
  return (
    <section
      aria-label="Table"
      className="grid grid-cols-[auto_1fr_auto] items-center gap-3 rounded-2xl bg-felt-950/40 p-3 ring-1 ring-white/10"
    >
      <div className="flex flex-col items-center gap-1">
        {view.deck > 0 ? (
          <CardBack count={view.deck} label={`deck: ${view.deck} cards`} />
        ) : (
          <EmptySlot />
        )}
        <Label>Deck</Label>
      </div>
      <div className="flex min-w-0 items-center gap-3">
        <div className="relative flex-none" data-testid="pile" data-count={pile.n}>
          {pile.n > 0 ? (
            <div className="fan">
              {Array.from({ length: Math.min(pile.run, 4) }, (_, k) => (
                <Card key={k} rank={pile.top} copy={k} size="lg" />
              ))}
            </div>
          ) : (
            <EmptySlot size="lg" />
          )}
        </div>
        <div className="min-w-0">
          <p className="text-sm leading-snug font-semibold" data-testid="need">
            {pile.needText}
          </p>
          <p className="mt-0.5 text-xs text-felt-300">
            {pile.n === 0
              ? 'Pile is empty'
              : `Pile: ${pile.n} card${pile.n === 1 ? '' : 's'}${
                  under
                    ? pile.eff < 0
                      ? ' · 3 on top, nothing under it'
                      : ` · invisible 3 on a ${rankName(pile.eff)}`
                    : ''
                }`}
          </p>
          {pile.n > 1 && (
            <div className="mt-1 flex flex-wrap gap-x-1.5 gap-y-0.5 text-xs text-felt-100/90">
              {groups(pile.cards).map(([r, n]) => (
                <span key={r} className="rounded bg-white/10 px-1 font-semibold tabular-nums">
                  {rankName(r)}
                  {n > 1 && <span className="font-normal text-felt-300">×{n}</span>}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
      <div
        className="flex flex-col items-center gap-1 text-felt-300"
        title={`Burned: ${cardsText(view.burnedCards)}`}
      >
        <div className="flex h-10 items-center gap-1 text-lg font-bold text-felt-100 tabular-nums">
          <Flame className="size-5 text-orange-300" aria-hidden="true" />
          {view.burned}
        </div>
        <Label>Burned</Label>
      </div>
    </section>
  );
}

const tone: Record<LogEntry['tone'], string> = {
  plain: 'text-felt-100/90',
  burn: 'text-orange-200',
  bad: 'text-rose-200',
  win: 'text-gold font-semibold',
};

export function EventLog({ log, limit = 30 }: { log: LogEntry[]; limit?: number }) {
  const shown = log.slice(-limit).toReversed();
  return (
    <ol
      aria-label="Game log"
      aria-live="polite"
      className="flex flex-col gap-1 text-sm"
      data-testid="log"
    >
      {shown.length === 0 && <li className="text-felt-300">Nothing has happened yet.</li>}
      {shown.map((e, k) => (
        <li key={e.id} className={`${tone[e.tone]} ${k === 0 ? '' : 'opacity-75'}`}>
          {e.text}
        </li>
      ))}
    </ol>
  );
}
