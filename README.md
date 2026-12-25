# Palace solver and trainer

A strategy solver and practice trainer for the card game Palace (also called Shithead),
for 2 to 4 players. The main results are in [FINDINGS.md](FINDINGS.md).

## The rules it plays

These are the house rules the solver was built for (`Rules::house` in `src/engine.rs`;
every item is a switch in the `Rules` struct):

- 52 cards, 2 to 4 players. Each player gets 3 face-down cards, then 6 cards from which
  they choose 3 to put face-up; the other 3 are the hand. (This is the same as dealing
  3 face-up and 3 in hand and allowing swaps.)
- Play a card equal to or higher than the top of the pile. Several cards of one rank may
  be played together. Draw back up to 3 while the deck lasts.
- **2** resets: playable on anything, anything goes on it.
- **3** is invisible: playable on anything; the next player must beat the card under it.
- **10** burns the pile, playable on anything; the same player goes again.
- **7**: the next player must play a 7 or lower (or a 2, 3 or 10). This still applies
  if a 3 is put on the 7.
- **Four of a kind** on top of the pile burns it; the player who completes it goes again.
- You may pick up the pile even when you could play.
- Face-up cards are played once the hand and deck are empty. If none can be played you
  take the pile plus one face-up card of your choice. If your last hand cards match a
  face-up card you may play them together.
- Face-down cards are flipped blind; a card that cannot be played is taken with the pile.
- The first player to get rid of everything wins.

Assumptions made where the rules were not specified (change them in `Rules` if your table
differs): the starting player is random; a 3 between cards of the same rank breaks a
four-of-a-kind; you may not voluntarily pick up while playing from face-up cards; a game
still running after 400 actions is scored as a draw.

## Quick start

Rust is required (`cargo`). From this folder:

```bash
cargo build --release
```

Play against the solver and have every decision graded:

```bash
./target/release/palace play --players 2
```

In practice mode type the number of a move, `h` for a hint (the solver's win-chance
estimate for every move), `c` for a count of the cards you have not seen, `q` to quit.
After each move you see the estimated win chance of every option and how many points of
win chance your choice cost. Options: `--players 2|3|4`, `--samples N` (rollouts per move
for grading, default 600), `--opp search|table|casual` (how strong the opponents are).

Other commands:

| Command | What it does |
| --- | --- |
| `cargo test --release` | engine tests (rules, phases, burns, pick-ups, end of game) |
| `palace exact` | solve the 8-card mini-game exactly and check the trainers against it |
| `palace train --players N --iters G` | train a strategy table by self-play (`strategy/blueprint-Np.bin`) |
| `palace eval --players N [--search S]` | win rates against the baseline players, with confidence intervals |
| `palace study --players N` | face-up selection study and in-play audit |
| `palace ladder --players N` | value of each plain-English rule, added one at a time |
| `palace nn-train --rules tiny\|house [--players N] [--games G] [--hours H]` | train a neural network by self-play (experimental, see below) |
| `palace nn-bench --rules tiny\|house` | speed of self-play, of the learner and of the whole training loop |
| `palace nn-exact [--pi FILE --q FILE]` | exact mini-game exploitability of a trained network, and a check that it uses no hidden information |
| `palace eval --players N --net FILE [--search S] [--opp-search S]` | a network against the baselines, the table and the look-ahead |

Trained tables for 2, 3 and 4 players are included in `strategy/`, and the raw output of
every experiment quoted in the findings is in `logs/`.

## How it works

- **Engine** (`src/engine.rs`). Cards are tracked by rank. Cards nobody has seen (deck and
  face-down cards) are one pool that is drawn from at random, which is exactly equivalent
  to shuffling and makes it easy to re-sample hidden cards.
- **Exact mini-game** (`src/exact.rs`). An 8-card, two-player Palace (two each of 2, 5,
  10, A; one face-down, one face-up, two in hand; draw after 16 actions) is small enough
  to build the whole game tree (523,041 positions). CFR+ solves it and an exact
  best-response calculation measures how far any strategy is from equilibrium.
- **Self-play trainer** (`src/train.rs`). Regret matching at every information set, with
  the value of each move learned from the outcomes of self-play games. Two versions: a
  slow one that values every candidate move with its own rollout (a Monte Carlo CFR
  variant), and a fast one that keeps a running value estimate per move and learns from
  every decision of every game. Both are checked against the exact mini-game solution.
- **Abstraction** (`src/abs.rs`). For the full game the table does not see the whole
  history. A decision is described by: which kinds of move are available, the lowest
  playable ordinary card, what the pile demands, hand size, deck size, pile size and
  whether it holds a 2/3/10, and how close the next opponent is to going out. Candidate
  moves are: lowest card (all copies or one), highest card if king or ace, complete a four
  of a kind, a 2, a 3, a 10, pick up.
- **Search** (`src/search.rs`). At decision time every legal move is valued by sampling
  the hidden cards consistently with what the player has seen (including cards the
  opponent was seen to pick up) and playing the game out with the table strategy. This is
  what grades your moves in practice mode, and it is also the strongest player here.
- **Baselines** (`src/policy.rs`): random; always play the lowest card; a casual heuristic
  (10/2/3 and high cards face-up, play the lowest ordinary card, keep specials for when
  nothing else works, never pick up by choice).
- **Rule player** (`src/rules_player.rs`): a player built only from rules a person can
  follow, each switchable, used to measure what each rule of thumb is worth.

## Neural-network solver (work in progress)

A network that sees the whole visible position instead of the table's coarse summary.
The design is in [docs/neural-solver-design.md](docs/neural-solver-design.md) and the
spec, with a section on what is built so far, in
[docs/neural-solver-spec.md](docs/neural-solver-spec.md). The code is in `src/obs.rs`
(what a player can see, turned into network inputs), `src/nn.rs` (the network and its
weight file) and `src/nntrain.rs` (self-play, the learner, checkpoints). It has no
dependencies either.

```bash
# the 8-card mini-game, then the exact check of the result
./target/release/palace nn-train --rules tiny --games 8000000 --threads 6
./target/release/palace nn-exact --pi strategy/nn/tiny-pi.pnn --q strategy/nn/tiny-q.pnn

# the same method with a lookup table in place of the network (no approximation), one minute
./target/release/palace nn-feat

# two players, four hours of plain self-play, then matches against the baselines and the table
./target/release/palace nn-train --rules house --players 2 --hours 4 --threads 6
./target/release/palace eval --players 2 --net strategy/nn/2p-q.pnn --games 40000 --threads 6

# the run behind the committed two-player networks (not plain self-play: the casual
# heuristic plays one seat in half of the games)
./target/release/palace nn-train --rules house --players 2 --secs 6600 --threads 6 --seed 1 \
    --warm-games 100000 --vs-heuristic 0.5 --lr 2e-4 --lr-end 2e-5 --eval-every 100000

# look-ahead on the network against look-ahead on the table; the network alone against it
./target/release/palace eval --players 2 --net strategy/nn/2p-q.pnn --search 80 --opp-search 80 --games 300
./target/release/palace eval --players 2 --net strategy/nn/2p-q.pnn --opp-search 80 --games 1500

# how a network plays: pick-up and lowest-card habits beside the table's
cargo run --release --example nndiag -- strategy/nn/2p-q.pnn strategy/nn/2p-pi.pnn

# carry on from the last checkpoint with a larger budget
./target/release/palace nn-train --resume strategy/nn/2p --hours 8
```

A run writes `strategy/nn/NAME-q.pnn` and `NAME-pi.pnn` (the finished networks, about
0.5 MB each, 0.2 MB for the mini-game) plus a checkpoint (`NAME.opt`, one file, replaced
in one step, so a run killed while saving resumes from the checkpoint before) and
full-precision copies of the two networks; those stay out of git.

**Mini-game result.** Trained from random weights on the 8-card mini-game (8 million
games, 7 minutes on a laptop), the network's averaged policy can be exploited for 0.0006
game points by a perfect opponent, against a target of 0.02; two repeats with other
seeds gave 0.0006 and 0.0032. For scale: exact CFR+ 0.0005, the coarse table 0.083, the
casual heuristic 0.107. The curve is in `logs/nn-mini.txt`, the networks of all three
runs are in `strategy/nn/tiny-*.pnn`, and `palace nn-exact` re-checks any of them in a
second. This proves the method on a game small enough to check exactly; it is not a
claim about the 52-card game.

**Two-player result (full game): weaker than the table.** A first network trained for
111 minutes on a laptop (3.1 million games) wins 55.0% against the casual heuristic
(the table: 63.9%; target above 70%) and 43.6% against the table (target above 60%)
over 40,000 games each. Both targets are missed and the table stays the solver. Plain
self-play with the planned settings got worse instead of better and was stopped; the
committed networks (`strategy/nn/2p-q.pnn`, `2p-pi.pnn`) come from a run in which the
casual heuristic plays one seat in half of the games. The curve was still rising
against the table when the time ran out. Details and limits: the section "Neural
network (experimental)" of [FINDINGS.md](FINDINGS.md), `logs/nn-2p-train.txt` and
`logs/nn-2p-eval.txt`.

## What is proven and what is not

See the last section of [FINDINGS.md](FINDINGS.md). In short: the equilibrium is proven
only for the 8-card mini-game. For the real game the strategy is the result of self-play
with an abstraction, and its strength is measured, not proven.

## Licence

MIT. See [LICENSE](LICENSE).
