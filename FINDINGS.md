# Palace: what the solver found

All numbers are for the house rules in [README.md](README.md). "Points" always means
percentage points of win chance. Raw output for every figure is in `logs/`.

## The short version

1. **Face-up cards: 10 first, then ace or 3, then king or 2, then the highest of the
   rest.** Never keep a 10 in hand in preference to putting it face-up, and never put a
   4, 5 or 6 face-up if you can avoid it.
2. **Play your lowest ordinary card, all copies of it.** Keep 2s, 3s and 10s until you
   have no ordinary card to play.
3. **When you must use a special, use the 2 first, then the 3, and the 10 last.** Do not
   burn a big pile with a 10 if you can simply play onto it.
4. **Do not pick up the pile by choice once the deck is getting low (12 or fewer) and
   never once it is empty.** That is the most expensive common mistake: 4 to 12 points
   while the deck is low, 10 to 26 points once it is gone.
5. **Early in a two-player game (plenty of deck left) picking up is roughly free**, and
   there are two spots where it is right: rather than spend an ace, and rather than spend
   your only playable card when that card is a 10 on a small pile.
6. **Play aces one at a time** in a two-player game.
7. **Do not "block" with your highest card when the opponent is nearly out.** Keep
   playing the lowest card. Blocking was the worst rule tested.
8. **Nothing you do in the first half of the deck matters much.** Almost every early
   decision is worth less than half a point. The game is decided by how you handle the
   last dozen cards of the deck and the endgame, and by which cards you put face-up.
9. **The neural network wins its endgames by sometimes playing above its lowest card,
   but no simple rule for when has survived testing (2026-12-28).** Four plain-words
   versions were played over 40,000 games each: three made no difference or lost, and
   "always play your highest card when the opponent is flipping face-down cards" lost
   4 points. The one small gain: with the deck empty, play a 7 ahead of your 4s, 5s and
   6s (+1 point against the table, nothing against other opponents). Keep following
   rule 2. See "The endgame: when to play above your lowest card".

Following rules 1 to 6 exactly takes a casual player from 50% to 58% against another
casual player in a two-player game (table below).

## How strong is the solver?

Win rate over 40,000 games each, solver in rotating seats, every other seat played by the
named baseline. 95% confidence intervals in brackets.

| Players | Chance | vs random | vs lowest-card | vs casual heuristic |
| --- | --- | --- | --- | --- |
| 2 | 50.0% | 99.6% (99.5-99.6) | 82.9% (82.5-83.2) | 63.9% (63.4-64.4) |
| 3 | 33.3% | 97.0% (96.8-97.1) | 57.0% (56.5-57.5) | 38.7% (38.2-39.2) |
| 4 | 25.0% | 87.5% (87.2-87.8) | 42.4% (41.9-42.8) | 28.9% (28.5-29.4) |

That is the strategy table on its own (`logs/eval-*.txt`). The baselines are: random
legal moves; always the lowest card (which wastes 2s and 3s); and a casual heuristic that
puts 10/2/3 and high cards face-up, plays the lowest ordinary card, saves specials and
never picks up by choice.

Adding look-ahead at decision time (sample the hidden cards from what has been seen, play
each move out 80 times with the table strategy) is clearly stronger in the two-player
game: it beat the plain table **74.1%** of the time (71.8-76.2, 1,500 games) and the
casual heuristic 65.7% (63.3-68.1). This search player is what grades your moves in
practice mode. It was measured for two players only.

With three or four players the edge over casual opponents is smaller. Part of that is
real (one player controls less of the game) and part is that the multi-player tables are
less refined.

## Which cards to put face-up

For 3,000 random two-player deals every possible choice was played out 300 times. The
table shows the gain from putting the row card face-up and keeping the column card in
hand, rather than the other way round (`logs/study-setup-2p.txt`).

| face-up \ in hand | 2 | 3 | 10 | 7 | A | K | Q/J | 8/9 | 4-6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **10** | +13.9 | +10.5 | . | +18.5 | +10.7 | +14.4 | +17.0 | +19.6 | +22.5 |
| **A** | +3.5 | 0.0 | -10.7 | +7.5 | . | +3.2 | +6.0 | +8.6 | +12.0 |
| **3** | +3.7 | . | -10.5 | +7.5 | 0.0 | +3.5 | +6.1 | +8.8 | +12.1 |
| **K** | +0.3 | -3.5 | -14.4 | +4.1 | -3.2 | . | +2.8 | +5.2 | +8.5 |
| **2** | . | -3.7 | -13.9 | +4.0 | -3.5 | -0.3 | +2.5 | +5.2 | +8.6 |
| **Q/J** | -2.5 | -6.1 | -17.0 | +1.4 | -6.0 | -2.8 | . | +2.4 | +5.6 |
| **7** | -4.0 | -7.5 | -18.5 | . | -7.5 | -4.1 | -1.4 | +1.2 | +4.3 |
| **8/9** | -5.2 | -8.8 | -19.6 | -1.2 | -8.6 | -5.2 | -2.4 | . | +3.1 |

- A face-up 10 is worth 10 to 22 points more than any other use of that slot. It is by
  far the biggest single decision in the game.
- Ace and 3 are equal second. King and 2 are equal third: a 2 is slightly *more* useful
  in your hand than face-up, which is the one place the common "10, 2, 3" habit is wrong.
- A 7 is a poor face-up card (below queens and jacks) because it is hard to play late.
- "Keep the specials in hand and put high cards face-up" costs about 13 points per game
  compared with a good order. "Just the highest cards by face value" costs about 5.
- The best fixed order found, **10, A, 3, K, 2, then highest**, loses nothing measurable
  to choosing deal by deal (1.66 vs 1.64 points, both inflated equally by noise). The
  casual 10, 2, 3 order is about 0.25 points worse.
- With three and four players the order is the same at the top (10, then A/3, then 2/K);
  the differences shrink (a face-up 10 is worth about 8 to 15 points with three players)
  and the table's deal-by-deal choice beats any fixed order by 0.4 points (three players)
  and about 2 points (four players), so a fixed order is a rougher guide there.

## Rules of thumb and what each is worth

Each rule was added to a rule-following player and played 40,000 games against the casual
heuristic and against the solver's table (`logs/ladder-*.txt`). Intervals are about
plus or minus 0.5 points, so single steps smaller than that are not significant.

Two players:

| Rule set | vs casual | vs solver table |
| --- | --- | --- |
| 0. Casual baseline | 50.1% | 36.5% |
| 1. + face-up order 10, A, 3, K, 2, then high cards | 51.0% | 37.0% |
| 2. + forced to use a special: 2 first, then 3, 10 last (never "10 first on a big pile") | 53.6% | 42.2% |
| 3. + last hand cards all the same special: play them together | 54.0% | 41.9% |
| 4. + play aces one at a time | 55.2% | 43.4% |
| 5. + while 7 or more cards remain in the deck: pick up a pile of 8 or fewer rather than play an ace | 57.8% | 44.8% |
| 6. + only a 10 can be played, pile of 8 or fewer, deck not empty: pick up and keep the 10 | 58.2% | 46.9% |

Things that were tested on top of rule set 6 and made it worse (two players):

| Change | vs casual | vs solver table |
| --- | --- | --- |
| Opponent nearly out: play your highest card instead of your lowest | -12.6 | -11.2 |
| Burn any pile of 9+ with a 10 even when you could play normally | -0.9 | -3.2 |
| Spend a 2 or 3 before an ace | -1.6 | -1.3 |
| Rule 6 for any pile size | -0.9 | -2.6 |
| Early: pick up any pile of 8 or fewer that holds a 2, 3 or 10 | -1.3 | -1.6 |
| Early: pick up any pile of 3 or fewer that holds a 2, 3 or 10 | -0.3 | -1.1 |
| Go back to playing aces together | -2.5 | -2.2 |

In an earlier run, picking up any small pile holding a special for as long as the deck
lasted (not only early) lost about 13 points.

Three and four players: rules 1 and 2 still help (three players: 33.2% to 35.8% against
casual opponents; four players: 24.9% to 26.3%). Rules 4, 5 and 6, the ace-splitting and
pick-up rules, made no measurable difference (slightly negative with four players), no
wider pick-up variant helped, and the widest ones lost 2.5 to 5 points. With more players,
do not pick up by choice at all.

## When is picking up the pile right?

From 32,759 decisions sampled from two-player solver games, each option played out 250
times (`logs/study-play-2p.txt`). Gain of playing your lowest card over picking up:

| Deck left | Typical gain from playing rather than picking up |
| --- | --- |
| 13 or more | about -0.2 to +0.9 points for cards up to a queen, about zero for a king; **-0.5 to -1.1 when the card you would have to play is an ace** |
| 1 to 12 | +2 to +12 points, more the bigger the pile (aces: 0 to +6) |
| empty | +6 to +26 points |

- A 2, 3 or 10 sitting in the pile barely changes these numbers. Early on it moves the
  answer by a fraction of a point either way; later it never makes picking up right.
  So "pick up early if the pile has good cards in it" is at best break-even, and the
  rule versions of it tested above all lost slightly.
- The useful early pick-up is the opposite idea: pick up to *avoid spending* an ace or
  your only 10, not to collect what is in the pile.
- With no ordinary card to play: early (13+ in deck) using a special and picking up are
  about equal; with 1 to 12 left use the special (+2 to +7), except a lone 10 on a pile
  of 8 or fewer where picking up is as good or slightly better; with the deck empty
  always use the special (+7 to +27).
- With three players picking up by choice costs about twice as much on average (9 points
  per occasion against 4.5) and about 10.7 with four.

## Holding special cards

Gain from playing an ordinary card and keeping the special (two players):

| | Overall | Deck 13+ | Deck 1 to 12 | Deck empty |
| --- | --- | --- | --- | --- |
| keep a 3 | +2.4 | 0 to +0.5 | +1 to +4 | +3 to +13 |
| keep a 2 | +1.2 | -0.4 to +0.3 | 0 to +2.6 | +2 to +9 |
| keep a 10 | +3.1 | +0.2 to +1.3 | +3.5 to +7 | +4.5 to +5.6 |

(Ranges are across the rank of the ordinary card you would play instead, aces excluded;
the low end is when that card is a king.)

- The exception in the rollout numbers is when your only ordinary play is an ace: there
  the 2 or 3 looked better by 0.5 to 3 points. As a blanket rule it did **not** hold up in
  actual play (the "spend a 2 or 3 before an ace" row above lost), so treat it as
  situational at most.
- Holding both and forced to choose: the 2 or the 3 before the 10 (+2 to +4 points).
  Between 2 and 3 the difference is small (use the 2 first mid-game).
- A 10 is worth keeping even when the pile is big: playing an ordinary card onto a pile
  of 9+ was 5 to 6 points better than burning it.

## Pairs

Playing all copies of your lowest card rather than one is worth +2.4 points for 4s to 6s
and +1.6 for 8s and 9s while the deck is low, and more once it is empty. It makes no
difference early. Jacks and queens are neutral. For kings and aces the one-at-a-time play
was better by 1 to 2.6 points (two players), and the ace version is confirmed in the
rule table above. With three and four players playing all copies is better overall
(+3.6 and +4.2) and splitting aces showed no benefit.

## Going first

The same player in every seat, 200,000 games per player count, random starting player
(`logs/first-player.txt`). Win rate by position in the turn order, solver table:

| Players | 1st | 2nd | 3rd | 4th |
| --- | --- | --- | --- | --- |
| 2 | 49.8% | 50.1% | | |
| 3 | 34.1% | 33.0% | 32.7% | |
| 4 | 27.1% | 24.4% | 24.3% | 24.2% |

Going first is worth nothing in a two-player game, about 0.8 points above a fair share
with three players and about 2.1 points with four. The casual heuristic gives the same
picture (27.5% for the first seat of four). In the 8-card mini-game going first is worth
a great deal, so this is a property of the full deck, not of the rules.

## Card counting

"Counting" here means remembering which cards have been played or burned and which cards
an opponent was seen to pick up. The look-ahead player was run with that memory and
without it (the forgetful version only uses its own hand and the face-up cards, and
imagines everything else is still out there). Two players, 1,500 games per match,
80 play-outs per move (`logs/counting-2p.txt`, `logs/eval-2p-search.txt`).

| Match | Win rate of the first-named |
| --- | --- |
| counting look-ahead vs solver table | 74.1% (71.8-76.2) |
| counting look-ahead vs casual heuristic | 65.7% (63.3-68.1) |
| counting look-ahead vs forgetful look-ahead | 56.3% (53.8-58.8), with 8.2% of games unfinished |
| forgetful look-ahead vs solver table | 29.7% (27.5-32.1) |
| forgetful look-ahead vs casual heuristic | 42.2% (39.7-44.7) |

- Thinking ahead only pays if you know which cards are left. The same look-ahead that
  wins 74% against the table with counting loses 70% against it without.
- Thinking ahead from wrong beliefs is worse than not thinking ahead at all: the forgetful
  look-ahead does worse against the casual heuristic (42%) than the plain rule-following
  table does (64%). Against a casual opponent the difference between counting and not is
  about 23 points for this player.
- This does not isolate what counting adds for a person who otherwise follows the rules
  of thumb above; it shows that the look-ahead player's whole edge depends on it. The
  forgetful player is a harsh model (it forgets burned 10s too). The practical reading:
  track the 10s, 2s, 3s and aces that have gone, and what your opponent picked up.

## Neural network, longer run (2026-12-27)

The same method as the first network below, trained for 32.2 million games (about ten
times longer) on one 8-vCPU AWS spot machine for under $1. **Played on its own, this
network beats the strategy table.** Raw output: `logs/nn-2p-aws-train.txt` and
`logs/nn-2p-aws-eval.txt`. Files: `strategy/nn/2p-aws-q.pnn` (value network) and
`strategy/nn/2p-aws-pi.pnn` (averaged policy), 0.47 MB each.

Win rate over 40,000 games per match, 95% intervals in brackets:

| Opponent | Value network | Averaged policy | Strategy table, for comparison | Target |
| --- | --- | --- | --- | --- |
| random | 97.7% (97.5-97.8) | 97.3% (97.1-97.4) | 99.6% | |
| lowest-card | 87.4% (87.0-87.7) | 85.9% (85.5-86.2) | 82.9% | |
| casual heuristic | 69.2% (68.8-69.7) | 66.5% (66.0-66.9) | 63.9% | above 70%: missed, narrowly |
| strategy table | 61.2% (60.7-61.7) | 57.3% (56.9-57.8) | 50% | above 60%: **met** |

What this does and does not show:

- The table was never a training opponent, so the 61.2% is a clean comparison. The
  casual heuristic played one seat in half of the training games, so the 69.2% against
  it is flattered.
- It is one full run on one seed, and it was interrupted once by AWS and resumed from a
  checkpoint (the sample buffers restart empty on a resume).
- A second seed on a laptop was stopped early at 10.25 million games
  (`logs/nn-2p-long.txt`). Its 4,000-game checks against the table rose steadily:
  34.9% at 1M games, 46.5% at 4M, 52.5% at 7M, 56.3% at 10M. That agrees with the AWS
  run's direction, and it is not a finished network; no weights from it are kept.
- Neither run had levelled off when it ended. The AWS run's checks against the table
  went from about 50% at 9M games to 55% at 20M and 60% at 31M, so more games would
  probably still help. That is an extrapolation, not a measurement.
- The value network is the stronger of the two here (61.2% against 57.3%), the
  opposite of the 8-card game, where the averaged policy was the reliable one.
- Look-ahead built on this network has not been measured: a 300-game match was started
  and stopped before it produced a result. Look-ahead on the table is still the
  strongest player measured, and with the first network look-ahead did badly (see
  below), so "the network is the better solver" is not established.
- What the network does differently from the table is studied in the next section.
- The web trainer still uses the table.
- Nothing here is proof of optimal play in the full game.

## What the network does differently from the table (2026-12-27)

`palace nn-study` plays the value network against the table and asks both for their
move at every decision. Where they differ, a 5% sample is judged by 100 rollouts per
move, twice: once with the network playing out the rest of the game and once with the
table. A difference counts here only when both judges agree on its sign and it is well
clear of its standard error. Raw output: `logs/nn-study-2p.txt` (20,000 games, 62,765
judged disagreements, run on AWS for about $0.05; the network won 61.1% of these games).

Gains are in points of win chance, network's move minus table's move, shown as
"network as judge / table as judge".

**They disagree at 54% of decisions, and most of it does not matter.** With 13 or more
cards in the deck they pick the same move only 35% of the time, yet the commonest
disagreements there are worth nothing measurable:

| Disagreement (deck 13+) | Share of all disagreements | Gain |
| --- | --- | --- |
| table plays its lowest card, network a higher one | 15.8% | -0.01 / +0.07 |
| table picks up the pile, network plays its lowest card | 5.5% | -0.01 / -0.21 |
| table plays a 2, network its lowest card | 3.7% | -0.10 / -0.26 |
| table plays a 3, network its lowest card | 3.7% | -0.22 / +0.01 |
| table plays its lowest card, network picks up | 2.9% | -0.01 / -0.12 |

So the early game is forgiving. In particular the table picks up by choice far more
often early (39.7% against the network's 9.8% when its lowest playable card is J-K and
the pile is 4-8 cards), and the rollouts cannot separate the two habits.

**Where the network is better: the endgame, once the deck is empty.**

| Disagreement (deck empty) | Share | Judged | Gain |
| --- | --- | --- | --- |
| table plays its lowest card, network a higher one | 4.6% | 2,907 | +6.4 / +4.1 |
| table plays its lowest card, network an ace | 0.8% | 539 | +4.0 / +4.4 |
| both play a 3, but a different number of copies | 1.2% | 786 | +3.4 / +3.9 |
| table plays a 3, network a 2 | 0.5% | 309 | +2.4 / +2.2 |

The table almost never considers a card above its lowest (about 1% of its moves; the
network does it 12% of the time with the deck empty and 26% early). With cards still to
draw that costs nothing. With the deck empty it is the largest single difference found.
What the study does not show is *which* higher card and against what; that needs a
closer look at those positions.

**Where the table is better: the network wastes 10s, and plays the face-up row worse.**

| Disagreement | Share | Judged | Gain |
| --- | --- | --- | --- |
| deck 1-12: table plays its lowest card, network a 10 | 0.4% | 278 | -2.3 / -6.1 |
| deck 1-12: table plays a 2, network a 10 | 0.1% | 76 | -3.0 / -5.7 |
| deck empty: both play 10s, a different number | 0.2% | 140 | -6.2 / -6.3 |
| playing the face-up row | 0.8% | 511 | -1.8 / -2.1 |
| deck 1-12: table keeps a copy of a pair back, network plays both | 3.0% | 1,888 | -0.6 / -0.7 |

This supports the existing advice to hold the 10, from a player that was not trained
on that advice and loses when it ignores it.

**Face-up cards.** Both always put a 10 face-up and nearly always an ace. The network
puts 7s, queens and kings face-up more often than the table (7: 38.6% against 26.7%;
Q: 84.0% against 74.1%; K: 95.7% against 86.7%) and 8s, 9s and jacks less. The judges
split on whether that is better (+1.8 by the network, +0.3 +- 0.3 by the table), so it
is not established.

**Not settled.** With the deck empty the network picks up by choice more often (for
example 14.7% against 1.5% when its lowest playable card is an ace and the pile is
4-8). The judges disagree on the sign.

Limits of this study:

- Each judge finishes the game in its own style, which favours its own move. Requiring
  both to agree guards against that, at the cost of leaving some real differences
  unreported.
- The categories are coarse. "A higher card" covers many different plays.
- Positions come from network-against-table games only, two players only.
- Rollout gains do not add up across a game: averaged over all disagreements the
  network's move is +0.5 / +0.3 points better, at about 31 disagreements per player
  per game, which is far more than its 11-point edge.

## The endgame: when to play above your lowest card (2026-12-27)

A closer look at the largest difference above. `palace nn-study --what endgame` takes
every position with the deck empty where the player to move holds both a lowest
playable ordinary card and a higher one (579,931 positions in 40,000 games), and
judges all 139,200 where the table plays its lowest card and the network a higher
one. Raw output: `logs/nn-study-2p-endgame.txt` (run on AWS for about $0.04). Gains
are again "network as judge / table as judge", in points of win chance.

The network plays the higher card in 28% of these positions, and across the judged
ones it is worth **+5.7 / +4.4**. It is not a blanket habit: what matters is what the
move leaves the opponent able to do.

| The lowest card would let the opponent... | ...the higher card leaves them | Judged | Gain |
| --- | --- | --- | --- |
| answer with an ordinary card | forced to pick up | 29,210 | +10.9 / +12.2 |
| flip a face-down card blind | flipping blind, onto a higher card | 26,206 | +9.7 / +7.6 |
| answer with an ordinary card | only a 2, 3 or 10 to answer with | 20,366 | +6.4 / +4.2 |
| answer with an ordinary card | still able to answer with one | 43,627 | +2.3 / -0.4 |
| forced to pick up anyway | forced to pick up | 2,913 | -1.9 / -1.9 |
| forced to pick up | able to answer with an ordinary card | 305 | -8.1 / -10.8 |

These rows use the opponent's true cards. That is less of a cheat than it sounds: with
the deck empty the player to move knows the opponent's whole hand in 55% of these
positions (they picked the cards up in view), and a face-up row is always visible.

By the opponent's position:

| Opponent | Network goes higher | Gain when it does |
| --- | --- | --- |
| flipping face-down cards | 46% | +9.3 / +7.4 |
| on the face-up row | 30% | +7.7 / +5.9 |
| holds 1-2 cards | 33% | +6.4 / +5.0 |
| holds 3-5 cards | 28% | +3.7 / +4.0 |
| holds 6-9 cards | 20% | +3.4 / +1.7 |
| holds 10+ cards | 18% | +3.4 / -0.4 (judges split) |

By the card:

- **The 7 is the commonest choice**: a 7 in place of a 4, 5 or 6 is a third of all
  cases and worth +6.8 / +5.2. Under the house rules the next player must then play a
  7 or lower.
- An 8, 9, jack, queen or king in place of a 4-6 is worth +5.8 to +6.9 / +4.2 to +7.6.
- An ace in place of a king is worth nothing (+0.7 / +0.1), and a higher card that
  burns the pile with four of a kind is worth nothing extra (+0.4 / -0.1).
- The gain is about the same whatever the pile size and however many cards you hold.

### Tested as rules a person can follow: they do not hold up (2026-12-28)

The tables above suggested four rules for the deck-empty endgame. Each was written
using only what a player can see, added to rules 1 to 6 of the short version
(`palace ladder`, steps 8 to 11), and played for 40,000 games against the casual
heuristic, the table and the network. Raw output: `logs/ladder-2p-endgame.txt` (run on
AWS for about $0.02). Intervals are about +-0.5.

| Rule set | vs casual | vs table | vs network |
| --- | --- | --- | --- |
| rules 1 to 6 (the baseline) | 58.2% | 46.6% | 39.1% |
| + opponent flipping face-down cards: play your highest ordinary card | 54.4% | 42.8% | 34.7% |
| + the same, but never an ace, one copy | 57.4% | 45.3% | 37.4% |
| + all the opponent's cards in view: play the lowest card they cannot answer | 58.5% | 46.5% | 38.6% |
| + ... or the lowest card they can answer only with a 2, 3 or 10 | 57.3% | 46.1% | 38.1% |
| + play a 7 ahead of your 4s, 5s and 6s | 58.4% | 47.7% | 39.1% |
| + all four together | 54.3% | 43.5% | 34.4% |

- **Playing high against blind flips loses about 4 points**, and still loses about 1
  when softened. It is the same mistake as blanket blocking (rule 7).
- **Forcing a pick-up when you can see their cards changes nothing measurable.**
- **Forcing them onto a special loses about half a point to a point.**
- **The 7 ahead of 4s, 5s and 6s gains about 1 point against the table** and nothing
  against the other two opponents.

Why the tables and the test disagree: the tables cover only the 28% of positions where
the network *chose* the higher card, and each move was then played out by a strong
player. A rule fires in every position that fits its wording, including the many
where the network kept its lowest card, and the rest of the game is played by the
simple rules. The network's endgame skill is real (it is where its edge over the table
comes from), but it depends on more of the position than these rules describe.

What stands: the network's choices are worth +5.7 / +4.4 where it makes them. What does
not: any of the four rules as advice. Two players only, and both judges in the tables
are imperfect players.

## About the first network

The section below describes the first, short run and is kept as the record of it.

## Neural network (experimental)

A first two-player network for the full game was trained on a laptop on 2026-12-25
(stage 1a of [docs/neural-solver-design.md](docs/neural-solver-design.md)). **It is
weaker than the strategy table and misses both targets. The table stays the solver.**
Nothing in the web trainer uses the network. Raw output: `logs/nn-2p-train.txt` (every
training run, the failed one included) and `logs/nn-2p-eval.txt` (the matches).

What was trained: two networks of 235,009 weights each (0.47 MB per file), 3.1 million
games in 111 minutes on 6 threads. `strategy/nn/2p-q.pnn` scores a position together
with a move and plays the best-scoring move; `strategy/nn/2p-pi.pnn` is a second
network trained to imitate the first one's choices over the whole run.

Win rate of the finished networks over 40,000 games per match, 95% intervals in
brackets, on deals not used in training:

| Opponent | Value network (`2p-q`) | Averaged policy (`2p-pi`) | Strategy table, for comparison | Target |
| --- | --- | --- | --- | --- |
| random | 98.1% (98.0-98.2) | 96.0% (95.8-96.2) | 99.6% | |
| lowest-card | 76.6% (76.2-77.1) | 75.5% (75.1-76.0) | 82.9% | |
| casual heuristic | 55.0% (54.5-55.5) | 55.0% (54.5-55.5) | 63.9% | above 70%: **missed** |
| strategy table | 43.6% (43.1-44.1) | 42.7% (42.3-43.2) | 50% | above 60%: **missed** |

With look-ahead (80 play-outs per move), fewer games because these matches are slow:

| Match | Win rate of the first-named | Games |
| --- | --- | --- |
| look-ahead on the value network vs look-ahead on the table | 20.3% (16.2-25.2), 23.3% unfinished; target above 55%: **missed** | 300 (1,500 were planned; one game takes 22 seconds) |
| value network alone vs look-ahead on the table | 46.9% (44.4-49.5), 2.9% unfinished | 1,500 |
| averaged policy alone vs look-ahead on the table | 48.1% (45.5-50.6), 2.7% unfinished | 1,500 |
| strategy table alone vs look-ahead on the table (from the section on card counting) | 25.9% | 1,500 |

What this shows:

- **The method learns the full game, slowly.** The value network went from 44% against the
  casual heuristic and 32% against the table early in the run to 55% and 44% at the end. Against the table
  both networks were still gaining 2 to 4 points per million games over the last 1.5
  million games when the time ran out; against the casual heuristic the averaged policy
  had nearly flattened. Part of the late gain may come from the learning rate being
  lowered towards the end of the run, so this is not a forecast for a longer run.
- **Look-ahead does not rescue it.** Look-ahead built on the value network loses to
  look-ahead built on the table: 20% of the games won, 56% lost, 23% not finished within
  400 actions.
- **It is clearly below the table.** The table was trained on 100 million games (50
  minutes); the network saw 3.1 million and has to learn from win-or-lose results what
  the table gets from its hand-made summary of the position. Asked 3,000 games' worth
  of decisions against the casual heuristic, the value network picks the pile up in
  16.4% of the spots where it could have played (the table: 10.6%) and plays an
  ordinary card that is not its lowest in 23.5% (the table: 3.7%). Rule 2 of the short
  version, the simplest one, is not yet learned reliably.
- **The look-ahead player's 74% against the table does not carry over to an opponent
  that plays differently.** The networks lose to the table alone, yet come within a few
  points of even against the table with look-ahead, which the table itself loses to 3
  to 1. The look-ahead imagines the opponent answering as the table would; against the
  networks that picture is wrong. This is a finding about the look-ahead player (its
  edge depends on knowing how the opponent plays), not evidence that the networks are
  strong: every other row above says they are not.

What this does not show, and what was changed along the way:

- **It was not plain self-play.** With the planned settings the network got worse the
  longer it played itself (18% against the casual heuristic after 700,000 games, down
  from 38%): both sides took to hoarding cards and neither punished the other. That run
  was stopped after 18 minutes. The run reported here has the casual heuristic sitting
  in one seat in half of the games and a five times lower learning rate. The casual
  heuristic is therefore an opponent the network trained against; the table and the
  look-ahead player were never seen in training.
- **One run, one seed, settings chosen after two short pilots.** There is no repeat, so
  the run-to-run spread is unknown; the intervals above cover the luck of the deal in
  the matches only.
- **Nothing about how exploitable the network is.** In the 8-card mini-game the same
  code reaches 0.0006 against an exact best response (last section). For the 52-card
  game no such check exists, and a network that hoards more than the table is unlikely
  to be hard to exploit.
- **Whether more games would get there.** At the last measured rate the table is
  another 1.5 to 3.5 million games away, about one to two more hours of this laptop;
  whether the rise continues that far is untested. The design note's larger runs on
  rented machines were not made (no cloud resources were used).
- **Three and four players:** no network was trained.

## What is proven and what is only measured

**Proven (exactly computed):** only for the 8-card mini-game (`logs/exact.txt`).
- CFR+ on the full game tree reaches exploitability 0.0005 game points after 200
  iterations, i.e. an equilibrium to within 0.03 points of win chance. The game is worth
  +0.43 game points to the first player at equilibrium (a large first-move advantage).
- The same two self-play trainers used for the real game, given complete information
  sets, converge to that equilibrium: 0.0001 (rollout version) and 0.0013 (fast
  value-table version) from an exact best response.
- A neural network trained by self-play alone (no table, no hand-made summary of the
  position; `logs/nn-mini.txt`) reaches 0.0006, and 0.0006 and 0.0032 in two repeats.
  For the 52-card game a first network exists and is weaker than the table (section
  "Neural network (experimental)" above).
- In that mini-game the casual heuristic can be exploited for 0.107 game points
  (5.4 points of win chance) and a table trained with the coarse abstraction for 0.083
  (4.1 points). So the abstraction used for the real game is known to leave real money
  on the table against a perfect opponent; the mini-game is dominated by card counting,
  which the table cannot do.

**Not proven, only measured (everything about the 52-card game):**
- The two-player table is the output of regret-matching self-play in an abstracted game.
  It is an approximation with no bound on how far it is from equilibrium. The fact that
  the look-ahead player beats it 74% of the time shows it is far from unexploitable.
- The look-ahead player is the strongest player here, but it has no guarantee either,
  and its exploitability was not measured.
- For three and four players no equilibrium guarantee exists even in principle. Those
  results are strong heuristics from self-play, tested only against the baseline players.
- The rule-of-thumb tables come from two kinds of evidence. The win-rate tables are
  direct head-to-head measurements and are reliable for the opponents tested (casual
  heuristic and solver table). The "gain per decision" numbers assume both players
  continue with the solver's table strategy; where the two disagreed (spending a 2 or 3
  before an ace) the head-to-head result is the one to trust.
- All strategy advice is for these house rules. Changing what the 7, 3 or 10 does, or
  disallowing voluntary pick-ups, would need retraining (`palace train`).
