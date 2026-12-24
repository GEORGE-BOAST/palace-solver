# Design: a neural-network solver, trained on AWS

Status: proposal, nothing built. Written 2026-12-23.

## Why

The current solver has two parts: a strategy table learned by self-play, and a look-ahead
that plays out each move using the table. The look-ahead beats the bare table 74% of the
time, so the table is the weak part. The table is weak because it only sees a coarse
summary of the position (about 115,000 distinct situations for two players). In the
8-card mini-game that summary alone cost about 4 points of win chance while the learning
method itself was near perfect.

A neural network removes the hand-made summary. It is given the full position, including
the card-counting information the table never sees, and learns for itself what matters.

## Goal and how we will know

One network per player count (2, 3, 4), small enough to run in the browser.

| Test | Target |
| --- | --- |
| Network alone vs current table, 2 players, 40,000 games | above 60% |
| Network alone vs casual heuristic, 2 players | above 70% (table: 63.9%) |
| Look-ahead using the network vs look-ahead using the table | above 55% |
| Mini-game exploitability (exact check) | below 0.02 (coarse table: 0.083) |
| 3 and 4 players vs casual heuristic | above the table's 38.7% and 28.9% |

If the 2-player network cannot beat the table after stage 1, we stop and keep the table.

## Method

Stage 1 follows the approach that worked for Dou Dizhu, a shedding game of the same
family (the "DouZero" method): the network scores a position together with one candidate
move and predicts the final result; self-play picks the best-scoring move most of the
time and a random move occasionally; the network is trained towards the results of the
games it just played. It needs no search and no hand-made features, and it handles the
large, variable set of legal moves naturally.

Stage 2 is optional and builds on stage 1: use the network as the play-out policy in the
existing look-ahead, then train the network to imitate the look-ahead's choices, and
repeat. This is the loop behind the strongest game programs. The look-ahead here deals
the hidden cards at random and so is not exact for hidden-information games, but it is
already the strongest player we have.

What stays honest: neither stage proves optimal play in the full game. The only proof
available is the mini-game exploitability check, which is why it is one of the tests.

### What the network sees

About 330 numbers, all from the acting player's point of view:

- own hand, own face-up cards, number of own face-down cards
- each opponent, in turn order: face-up cards, hand size, face-down count, and the cards
  they were seen to pick up
- unseen cards by rank (the card count)
- the pile: what must be beaten, the top run for four-of-a-kind, how many cards, and how
  many of each rank it contains
- cards left in the deck, and whose turn follows
- the candidate move: rank, how many, from which zone, or pick up

### The network

A plain feed-forward network: 4 layers of 512, about 0.9 million weights, about 1 MB
stored at 8 bits per weight. Scoring one move is under a millisecond in the browser.

### Software

- **Self-play (Rust, this repo):** a new `nn` module with the feature encoder and a
  dependency-free forward pass. Worker threads play games and write the positions and
  results to disk. The same forward pass is compiled to WebAssembly for the web app, so
  the "no dependencies" property of the engine is kept.
- **Learner (Python, PyTorch, CPU):** reads the positions, updates the weights, writes a
  new weight file that the workers pick up. Lives in `train/`, separate from the engine.
  A network this small trains on CPU, so no GPU is needed.
- **Evaluation:** the existing `palace eval`, `palace exact` and `palace ladder`, with the
  network as one more player.

## Plan and cost

Prices are eu-north-1 spot prices looked up on 2026-12-23; spot prices move.

| Stage | Where | What | Time | Cost |
| --- | --- | --- | --- | --- |
| 0 | Laptop | Encoder, forward pass, learner. Prove it on the mini-game against the exact check. | 3-4 days of work | $0 |
| 1a | Laptop or the 8 vCPUs allowed today | Short 2-player run (about 20M games) to see the curve rise | overnight | under $2 |
| 1b | AWS, one 64-vCPU spot machine (c7g.16xlarge, about $0.27/h) | Full runs: 2p, then 3p and 4p, about 300M games each | about 6-10 h each | about $3 per run |
| 2 | Laptop, or AWS only with what is left of the budget | Look-ahead imitation loop, 2 players | days on the laptop | $0 on the laptop |
| | | Storage for checkpoints and games (S3, deleted after) | | under $1 |

**Hard cap: $20 in total**, set by the owner on 2026-12-23. Planned spend is about $12:
three full runs at about $3, one repeat, and storage. Stage 2 runs on the laptop unless
money is left over. When $20 is reached the work stops, whatever state it is in.

The speed figure behind this (about 300 games per second per core with the network in the
loop) is an estimate and is the first thing stage 0 will measure. If it is 3 times slower
each full run costs about $9, so only the 2-player run would be done on AWS and the 3-
and 4-player networks would be trained on the laptop.

### Blockers found in the AWS account

- **Instance limit.** The account may run only 5 vCPUs in eu-west-2 and 8 in eu-north-1,
  for both spot and on-demand. A 64-vCPU machine needs a quota increase, requested in the
  Service Quotas console at no cost. New accounts are often given part of what they ask
  for, so stage 1b may have to start on 16 or 32 vCPUs and take longer for the same money.
- **No GPU allowance** (0 vCPUs). Not needed by this design.
- The account is the same one waiting on CloudFront verification, so it may be treated
  as new in other ways too.

### Guard rails

- An AWS budget of $20 with email alerts at $10 and $15. A budget alert does not stop
  spending by itself, so the limit is enforced by the run length below: every launch
  states its maximum hours and therefore its maximum cost, and the running total is
  tracked in this repo.
- Spot instances only, with a maximum price, in one region.
- The machine stops itself when the run ends or after a fixed number of hours, whichever
  comes first, and checkpoints to S3 every 15 minutes so an interruption loses little.
- No inbound network access; management through AWS Systems Manager. The machine's role
  can read and write one S3 bucket and nothing else.
- All of it in Terraform under `infra/train/`, torn down between runs.

## Risks

- **It may not beat the table.** Self-play of this kind can stall. Stage 0 and 1a are
  free or nearly free and are there to find that out first.
- **Three and four players.** There is no equilibrium guarantee beyond two players for
  any method; the network is judged only by measured win rates.
- **Findings may shift.** Rules of thumb drawn from the table should be re-measured
  against a stronger player. The large effects are unlikely to change.
- **Browser size.** If a larger network is needed, download size and move time grow;
  1 MB and 1 ms are the budget.

## Decisions needed

1. Go-ahead for stage 0 (laptop only, no cost).
2. Before stage 1b: the quota-increase request. The budget cap is settled at $20.
