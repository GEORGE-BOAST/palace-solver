import type { GameEvent } from '../engine/types';
import { rankName } from './cards';

export interface LogEntry {
  id: number;
  seat: number;
  text: string;
  tone: 'plain' | 'burn' | 'bad' | 'win';
}

const times = (n: number) => (n > 1 ? ` ×${n}` : '');

/** One line of commentary for an event. `name` maps a seat to "You" / "Player 2" ... */
export function narrate(ev: GameEvent, name: (seat: number) => string): Omit<LogEntry, 'id'> {
  const who = name(ev.seat);
  const you = who === 'You';
  const r = rankName(ev.rank);
  let text: string;
  let tone: LogEntry['tone'] = 'plain';
  switch (ev.kind) {
    case 'setup':
      text = `${who} chose face-up cards.`;
      break;
    case 'play':
      text = `${who} played ${r}${times(ev.count)}.`;
      break;
    case 'pickup':
      text = `${who} picked up the pile (${ev.took} card${ev.took === 1 ? '' : 's'}).`;
      tone = 'bad';
      break;
    case 'take':
      text = `${who} could not play: took the pile and the face-up ${r} (${ev.took} cards).`;
      tone = 'bad';
      break;
    case 'flip':
      if (ev.flipPlayed) text = `${who} flipped a face-down ${r}: it plays.`;
      else {
        text = `${who} flipped a face-down ${r}: no good, ${you ? 'you take' : 'takes'} it and the pile (${ev.took} cards).`;
        tone = 'bad';
      }
      break;
  }
  if (ev.burn) {
    text += ` The pile burns! ${who} ${you ? 'go' : 'goes'} again.`;
    tone = 'burn';
  }
  if (ev.over) {
    tone = 'win';
    text +=
      ev.winner < 0
        ? ' Game drawn (too long).'
        : ` ${name(ev.winner)} ${name(ev.winner) === 'You' ? 'win' : 'wins'}!`;
  }
  return { seat: ev.seat, text, tone };
}
