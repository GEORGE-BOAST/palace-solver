import { BookOpen } from 'lucide-react';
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
