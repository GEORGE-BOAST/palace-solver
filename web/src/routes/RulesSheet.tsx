import { BookOpen } from 'lucide-react';
import type { ReactNode } from 'react';
import { Button, Sheet } from '../components/ui';

const rules = [
  'Each player gets 3 face-down cards and 6 more, and chooses 3 of those to put face-up. The other 3 are the hand.',
  'Play a card equal to or higher than the top of the pile. Several cards of one rank may go together. Draw back up to 3 while the deck lasts.',
  '2 resets: it plays on anything and anything plays on it.',
  '3 is invisible: it plays on anything and the next player must beat the card under it.',
  '10 burns the pile and plays on anything; the same player goes again.',
  '7: the next player must play a 7 or lower (or a 2, 3 or 10), even if a 3 is put on the 7.',
  'Four of a kind on top of the pile burns it; whoever completes it goes again.',
  'You may pick up the pile even when you could play.',
  'Face-up cards are played once hand and deck are empty. If none can be played you take the pile plus one face-up card. Last hand cards matching a face-up card may be played together with it.',
  'Face-down cards are flipped blind; one that cannot be played is taken with the pile.',
  'First to get rid of everything wins. A game still running after 400 actions is a draw.',
];

export function RulesSheet() {
  return (
    <Sheet
      title="House rules"
      description="The rules the solver was trained for."
      trigger={
        <Button variant="ghost" aria-label="Rules" className="px-3">
          <BookOpen className="size-5" />
          <span className="hidden sm:inline">Rules</span>
        </Button>
      }
    >
      <ul className="flex list-disc flex-col gap-2 pl-5 text-sm leading-snug">
        {rules.map((r) => (
          <li key={r}>{r}</li>
        ))}
      </ul>
      <p className="mt-3 text-xs text-felt-300">
        A gold dot marks the cards with a special rule (2, 3, 7, 10). Suits are decoration only.
      </p>
    </Sheet>
  );
}

/** The nine rules of thumb from FINDINGS.md ("The short version"), in the same order. */
const strategy: { rule: string; detail?: string }[] = [
  {
    rule: 'Face-up cards: a 10 first, then an ace or a 3, then a king or a 2, then the highest of the rest.',
    detail:
      'Never keep a 10 in hand rather than putting it face-up, and avoid putting a 4, 5 or 6 face-up.',
  },
  {
    rule: 'Play your lowest ordinary card, all copies of it.',
    detail: 'Keep 2s, 3s and 10s until you have no ordinary card to play.',
  },
  {
    rule: 'When you must use a special card, use the 2 first, then the 3, and the 10 last.',
    detail: 'Do not burn a big pile with a 10 if you can simply play onto it.',
  },
  {
    rule: 'Do not pick up the pile by choice once the deck is down to 12 cards or fewer, and never once it is empty.',
    detail:
      'The most expensive common mistake: 4 to 12 points of win chance while the deck is low, 10 to 26 once it is gone.',
  },
  {
    rule: 'Early in a two-player game, with plenty of deck left, picking up is roughly free.',
    detail:
      'It is right in two spots: rather than spend an ace, and rather than spend your only playable card when that card is a 10 on a small pile.',
  },
  { rule: 'Play aces one at a time in a two-player game.' },
  {
    rule: 'Do not “block” with your highest card when an opponent is nearly out.',
    detail: 'Keep playing the lowest card. Blocking was the worst rule tested.',
  },
  {
    rule: 'Nothing in the first half of the deck matters much.',
    detail:
      'Almost every early decision is worth less than half a point. The game is decided by the face-up choice, the last dozen cards of the deck and the endgame.',
  },
  {
    rule: 'In the endgame the lowest card is not always best, but no simple rule for when to play higher has survived testing.',
    detail:
      'Four plain-words versions were tried and none helped. The one small gain: with the deck empty, play a 7 ahead of your 4s, 5s and 6s. Otherwise keep following rule 2.',
  },
];

/** The strategy the solver found, as rules a person can follow. */
export function StrategySheet({ trigger }: { trigger: ReactNode }) {
  return (
    <Sheet
      title="Strategy in short"
      description="What the solver found, as rules of thumb for these house rules."
      trigger={trigger}
    >
      <ol
        className="flex list-decimal flex-col gap-2 pl-5 text-sm leading-snug"
        data-testid="strategy"
      >
        {strategy.map((s) => (
          <li key={s.rule}>
            <b>{s.rule}</b>
            {s.detail && <span className="text-felt-100/85"> {s.detail}</span>}
          </li>
        ))}
      </ol>
      <p className="mt-3 text-xs text-felt-300">
        Measured, not proven. Following rules 1 to 6 took a casual player from 50% to 58% against
        another casual player in two-player games. “Points” are percentage points of win chance. The
        full findings are linked at the foot of the page.
      </p>
    </Sheet>
  );
}
