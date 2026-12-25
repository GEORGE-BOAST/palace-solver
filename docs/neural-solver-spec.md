# Neural solver: technical spec for stages 0 and 1a (laptop only)

Status: spec written 2026-12-23; code built up to the training loop (section 12 says
what exists and where it differs). The mini-game check, goal 1 below, was run on
2026-12-25 and passed (section 13); defects found in review afterwards are fixed and
described in sections 12 and 13, and none of them changed a figure. The two-player
run, goal 2, was made on 2026-12-25 and missed: the network is weaker than the table
(section 14). It implements stages 0 and 1a of
[neural-solver-design.md](neural-solver-design.md) and replaces that note wherever the
two disagree (section 1 lists the differences).

Two goals, in this order:

1. **Mini-game check.** The same code, trained on `Rules::tiny()`, must reach exact
   exploitability below 0.02 game points (coarse table 0.083, casual heuristic 0.107,
   from `logs/exact.txt`).
2. **Head to head.** A two-player network must beat the current table
   (`strategy/blueprint-2p.bin`, played with `purify 0.1`) over 40,000 games, after a
   few hours of training on an 8 GB M1 with 6 threads.

Nothing here proves optimal play in the 52-card game. The only proof is the mini-game
number.

## 1. The approach in brief, and how it differs from the design note

Deep Monte Carlo self-play (the "DouZero" recipe of the design note) plus an averaged
policy:

- A **value network (Q)** scores a position together with one legal move and predicts
  the final result for the player to move. Self-play picks the best-scoring move, with a
  random move now and then, and Q is trained towards the results of those games.
- A second, identical-shaped **policy network (PI)** is trained to imitate the
  best-scoring moves chosen throughout training. It is a running average of the
  self-play policies. It does not affect self-play.
- Both are checked. PI is the pre-declared object for the mini-game check; Q played
  greedily is expected to be the stronger head-to-head player. Both are always reported.

Differences from the design note:

| Design note | This spec | Reason |
| --- | --- | --- |
| Learner in Python (PyTorch) | Learner in Rust, same process as self-play, no dependencies | The machine has Python 3.15 without torch or numpy; a plain feed-forward net needs about 300 lines of backprop and Adam; no files pass between actors and learner |
| One 4x512 network, position and move concatenated | Position trunk run once per decision, small head per move; about 235,000 weights for two players | Measured kernel speed (section 9): the 4x512 form trains at about 6,000 samples/s on this machine, the factored 256-wide form at about 167,000 |
| One network | Two networks of the same shape (Q and PI) | Greedy play on Q alone wandered between 0.006 and 0.041 on the mini-game in a tabular stand-in; the average stayed below 0.013 from 4M games (section 9) |
| No hand-made input | Self-play starts from games of the casual heuristic (full game only, `--prior heuristic`) | Random play does not finish: 68.7% of random two-player games hit the 400-action cap, at 368 actions per game (section 9) |
| "About 300 games per second per core" with 4x512 | Planning figure 300-600 two-player games/s on 6 threads with the smaller network; to be measured by `nn-bench` | The note's figure is too high by a large factor for 4x512. Stage 1b costs must be redone from `nn-bench` before any AWS spend (out of scope here) |

## 2. Files

| File | Contents |
| --- | --- |
| `src/obs.rs` | `Obs` (the only code that reads `State`), feature encoders, `Obs::legal`, `ObsAbs` |
| `src/nn.rs` | `Net`, forward pass, weight file read/write, `NnPolicy` |
| `src/nntrain.rs` | backprop, Adam, buffers, the training loop, benchmark helpers |
| `src/lib.rs`, `src/main.rs` | three `pub mod` lines; the commands of section 7 |
| `tests/nn.rs` | the tests of section 8 |
| `.gitignore` | add `runs/` (checkpoints) |
| `logs/nn-*.txt` | output of every run quoted in a write-up |

Not touched: `web/`, `wasm/`, `infra/`, `.github/`, `strategy/blueprint-*.bin`,
`Cargo.toml` (no dependencies are added). The wasm crate depends on this crate, so
`obs.rs` and `nn.rs` must compile for `wasm32-unknown-unknown`: no `std::time`, no
threads and no file access on the forward path (`Net::from_bytes` is the hook for the
browser later).

## 3. What the network sees

### 3.1 Visibility, field by field (checked against `engine::State`)

| Field | Visible to player `me`? | Use |
| --- | --- | --- |
| `hand[me]`, `up[me]`, `known[me]`, `down_n[me]` | yes | encoded |
| `hand[q]`, q != me | no. Only `hand_n[q]` and `known[q]` are public | never read |
| `known[q]`, `hand_n[q]`, `down_n[q]` | yes | encoded in PLAY |
| `up[q]` | yes in PLAY. **No in SETUP**: earlier seats' choices are already stored in `State.up` but are revealed only by `begin_play` | zero in SETUP |
| `pool` | no (deck plus every face-down card, own included) | never read |
| `pile`, `pile_n`, `top`, `run`, `eff`, `burned`, `deck_n`, `ply`, `stage` | yes | encoded |
| `turn` | yes | only to order opponents |
| `obs`, `winner` | not features | never read |

The card count is derived from visible fields only, never from `pool`:
`unseen[r] = deck[r] - hand[me][r] - up[me][r] - sum_q up[q][r] - pile[r] - burned[r] - sum_q known[q][r]`
(q over opponents). In SETUP this is `deck - hand[me]`.

The features describe the current position, not the order of past moves. In the
mini-game this loses nothing measurable (section 9). In the full game it is untested.

### 3.2 `Obs`: the leak barrier and the replay record

```rust
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Obs {                       // 104 bytes; card vectors in engine::pack format
    pub hand: u64, pub up: u64, pub known: u64,                // own
    pub opp_up: [u64; MAXP - 1], pub opp_known: [u64; MAXP - 1], // slot j-1 = seat (me + j) % n
    pub pile: u64, pub burned: u64,
    pub plies_left: u16,                                       // ru.max_plies - s.ply
    pub opp_hand_n: [u8; MAXP - 1], pub opp_down_n: [u8; MAXP - 1],
    pub n_players: u8, pub setup: bool, pub down_n: u8,
    pub top: i8, pub eff: i8, pub run: u8, pub deck_n: u8,
    pub start_rel: i8,   // SETUP with !ru.random_start: (0 - me) mod n; otherwise -1
}
impl Obs {
    pub fn from_state(ru: &Rules, s: &State, me: usize) -> Obs;   // the ONLY reader of State
    pub fn legal(&self, ru: &Rules, out: &mut Moves);             // same list and order as State::legal
}
pub const FEAT_VERSION: u16 = 1;
pub const ACT_DIM: usize = 106;
pub fn state_dim(n_players: usize) -> usize;                      // 478 / 600 / 722
pub struct Sparse { pub n: usize, pub idx: [u16; 256], pub val: [f32; 256] }
pub fn encode_state(ru: &Rules, o: &Obs, out: &mut Sparse);       // indices strictly increasing
pub fn encode_action(ru: &Rules, o: &Obs, a: Action, out: &mut Sparse);
pub struct ObsAbs;   // impl Abstraction: key = hash of Obs, candidates = every legal move
```

In SETUP every opponent field, `pile`, `burned` and `run` are zero and `top = eff = -1`,
whatever `State` holds. The encoders take `&Obs`, never `&State`. Buffers store `Obs`
(104 bytes), not feature vectors, and re-encode when training.

### 3.3 State features (layout version 1)

`T4(c)`: 52 values, index `4*r + k` is 1 when `c[r] > k` (asserts `ru.deck[r] <= 4`).
`SIZE7(x)`: `x>=1, x>=2, x>=3, x>=4, x>=6, x>=10, min(x,20)/20`. Everything is in
[0, 1]; only non-zero entries are emitted (roughly 70-110 per position, at most 201).

Own block, offset 0, width 169:

| Offset | Width | Content |
| --- | --- | --- |
| 0 | 52 | T4(own hand) |
| 52 | 52 | T4(own face-up) |
| 104 | 52 | T4(own hand cards the others have seen, `known[me]`) |
| 156 | 3 | own face-down count >= 1, 2, 3 |
| 159 | 7 | SIZE7(own hand size) |
| 166 | 3 | own zone one-hot: hand, face-up, face-down (hand in SETUP) |

Opponent block j = 1..n-1 in turn order, offset `169 + 122*(j-1)`, width 122, all zero
in SETUP:

| Offset | Width | Content |
| --- | --- | --- |
| +0 | 52 | T4(their face-up) |
| +52 | 52 | T4(hand cards they were seen to take and still hold, `known[q]`) |
| +104 | 7 | SIZE7(their hand size) |
| +111 | 5 | hand cards I cannot identify, `h = hand_n - sum(known)`: `h>=1, 2, 3, 4`, `min(h,12)/12` |
| +116 | 3 | their face-down count >= 1, 2, 3 |
| +119 | 3 | their zone one-hot |

Shared block, offset `B = 169 + 122*(n-1)`, width 187:

| Offset | Width | Content |
| --- | --- | --- |
| B+0 | 52 | T4(unseen): the card count |
| B+52 | 1 | total unseen / deck total |
| B+53 | 52 | T4(pile) |
| B+105 | 7 | SIZE7(pile size) |
| B+112 | 14 | one-hot `eff` (rank to beat): none, then 13 ranks |
| B+126 | 14 | one-hot `top` (literal top card; differs from `eff` under a 3) |
| B+140 | 3 | `run` >= 1, 2, 3 |
| B+143 | 13 | per rank: playable now (the `can_play` rule applied to `eff`) |
| B+156 | 8 | deck: `deck_n >= 1, 2, 3, 4, 7, 13, 26`, and `deck_n` / initial deck size |
| B+164 | 1 | SETUP flag |
| B+165 | 1 | `plies_left / max_plies` |
| B+166 | 17 | one-hot of `min(plies_left, 16)` (the mini-game's 16-action draw rule) |
| B+183 | 4 | one-hot `start_rel`; all zero unless SETUP with a fixed starter |

Totals: **478** (2 players), **600** (3), **722** (4). One network per player count.
`Rules::tiny()` uses the 2-player layout unchanged. Burned cards have no block: they
equal the deck minus everything listed.

### 3.4 Move features (106 values)

Every legal move from `State::legal` is scored, including every distinct `SetUp`
multiset (up to 20). There is no candidate abstraction. Decisions with one legal move
(always the case for `Flip`) skip the network and produce no training record.

| Offset | Width | Content |
| --- | --- | --- |
| 0 | 4 | kind one-hot: SetUp, Play, Pickup, PickupTake |
| 4 | 13 | rank (Play: rank played; PickupTake: face-up rank taken) |
| 17 | 4 | cards played `n + up` >= 1, 2, 3, 4 |
| 21 | 3 | of which from the face-up row, `up` >= 1, 2, 3 |
| 24 | 1 | played from the face-up row only (`n == 0`) |
| 25 | 1 | burns the pile: a 10 with `burn10`, or `four_burn` and (`run` if `top == rank` else 0) `+ n + up >= 4` |
| 26 | 1 | empties my hand (`n > 0` and `n == hand size`) |
| 27 | 1 | copies of this rank stay in my hand |
| 28 | 39 | SetUp: cards put face-up, per rank `count >= 1, 2, 3` |
| 67 | 39 | SetUp: cards kept in hand, per rank `count >= 1, 2, 3` |

Distinct legal moves always get distinct encodings (tested).

## 4. Network, forward pass, weight file

### 4.1 Shape

```
h1 = relu(b1 + sum over active state inputs i of v_i * W1[i])     W1: [S][t1]
h2 = relu(b2 + h1 * W2)                                            W2: [t1][t2]
zs = bz + h2 * Wz                    (once per decision)           Wz: [t2][h]
for each legal move a:
    f   = relu(zs + sum over active move inputs k of v_k * Wa[k])  Wa: [106][h]
    out = bo + f . wo                                              wo: [h]
```

- Q network: `out` is the predicted final result for the player to move, in
  `State::utility` units (+1 win, 0 draw, -1/(n-1) loss). Linear output.
- PI network: `out` is a logit; probabilities are the softmax over the legal moves.

| Use | Trunk, head | Weights (2 players) | f16 file |
| --- | --- | --- | --- |
| full game (default) | 256, 256; 128 | 235,009 (3p 266,241; 4p 297,473) | 0.47 MB (4p 0.60 MB) |
| mini-game | 128, 128; 64 | 92,929 | 0.19 MB |

Kernel rules (the measured speeds depend on them):

- Weights are stored input-major (`W[i]` is the row of outgoing weights of input i).
  Forward is `out += a_i * W[i]`, skipping `a_i == 0`. This vectorises without
  reordering float additions and skips about half the rows after a ReLU. The sparse
  first layer is roughly 70-110 row additions.
- Backward for row i: `gW[i] += a_i * delta` and `d_i = dot(W[i], delta)`, only where
  `a_i > 0`; dot products use 8 explicit accumulators.
- No heap allocation per call, no `unsafe`. Scratch space is on the stack or in a
  per-thread workspace, so `NnPolicy` is `Sync`.
- Version 1 implements exactly one head layer; the file format allows more.

### 4.2 API

```rust
pub const KIND_Q: u8 = 0;
pub const KIND_PI: u8 = 1;
pub struct Net { pub kind: u8, pub n_players: u8, pub rules_hash: u32, pub state_dim: usize,
                 pub trunk: Vec<usize>, pub head: Vec<usize>, pub games: u64, /* tensors */ }
impl Net {
    pub fn new(kind: u8, ru: &Rules, trunk: &[usize], head: &[usize], seed: u64) -> Net;
    pub fn from_bytes(b: &[u8]) -> Result<Net, String>;     // never panics on bad input
    pub fn to_bytes(&self, dtype: u8) -> Vec<u8>;           // 0 = f32, 1 = f16
    pub fn load(path: &str) -> Result<Net, String>;
    pub fn save(&self, path: &str, dtype: u8) -> std::io::Result<()>;
    pub fn matches(&self, ru: &Rules) -> bool;              // rules hash and player count
    pub fn scores(&self, ru: &Rules, o: &Obs, m: &Moves, out: &mut [f32; 72]);
}
pub fn rules_hash(ru: &Rules) -> u32;   // FNV-1a over every Rules field except track_obs

pub struct NnPolicy<'a> { pub net: &'a Net, pub purify: f32, pub label: String }
impl<'a> NnPolicy<'a> {
    /// Fills `m` with State::legal and `p` with probabilities (same shape as TablePolicy::strategy).
    /// Q net: 1 on the best-scoring move (lowest index on ties). PI net: softmax, then
    /// probabilities below min(purify, max) set to zero and the rest renormalised.
    pub fn strategy(&self, ru: &Rules, s: &State, m: &mut Moves, p: &mut [f32; 72]);
}
impl<'a> Policy for NnPolicy<'a> { /* forced move: no network call */ }
```

`NnPolicy` plugs into `eval::play_match`, `search::SearchPolicy { base: &nn, .. }` and
`exact::exploitability` with no change to those modules.

### 4.3 Weight file `PALNN1` (little-endian)

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | magic `PALNN1\0\0` |
| 8 | 2 | format version = 1 |
| 10 | 2 | feature layout version = 1 (bump on any change to section 3) |
| 12 | 1 | kind: 0 = Q, 1 = PI |
| 13 | 1 | n_players |
| 14 | 1 | dtype: 0 = f32, 1 = IEEE half (f16); 2 reserved for 8-bit |
| 15 | 1 | number of trunk layers T |
| 16 | 1 | number of head layers H (1 in version 1) |
| 17 | 3 | reserved, zero |
| 20 | 4 | rules hash |
| 24 | 2 | state_dim |
| 26 | 2 | act_dim |
| 28 | 8 | games trained |
| 36 | 2*(T+H) | widths: trunk, then head |
| ... | | tensors in order: W1, b1, ..., WT, bT, Wz, bz, Wa, wo, bo; each matrix row-major `[in][out]` |
| end | 8 | FNV-1a (64-bit) of all preceding bytes |

The loader checks magic, versions, dimensions against the layout for `n_players`,
exact length and checksum and returns `Err` on any mismatch. f16 files are expanded to
f32 at load (hand-written bit conversion; no `f16` type is used). Training checkpoints are f32 plus a side file `NAME.opt` (Adam moments,
step count, games played, RNG state, the settings of the run; as built, see section 12, `NAME.opt` is
the whole checkpoint and holds the two networks as well). Buffers are not
checkpointed: after `--resume` they refill, so the average behind PI restarts from the
PI weights (stated in the log).

Files: checkpoints in `runs/` (git-ignored); finished networks
`strategy/nn-tiny-q.pnn`, `strategy/nn-tiny-pi.pnn`, `strategy/nn-2p-q.pnn`,
`strategy/nn-2p-pi.pnn` (f16).

## 5. Training loop (`src/nntrain.rs`)

Synchronous rounds on T threads (`std::thread::scope`), default and maximum T = 6.

1. **Play.** Threads take game numbers from an atomic counter until `round_games` are
   played, reading the frozen Q network. The RNG of a game is seeded from
   (seed, round, game number), so the games do not depend on which thread played them.
   At each decision with more than one legal move: score all moves; `g` = best-scoring
   move; with probability epsilon play a uniformly random legal move, otherwise `g`.
   Record `(Obs, taken index, g index, seat)`. At the end of the game every record gets
   `ret = s.utility(ru, seat)`. All seats are played by the same network and all seats'
   decisions are recorded.
2. **Store.** Records, in game order, go into
   - the **Q ring** (overwrite oldest): `(Obs, taken, ret)`;
   - the **PI reservoir**: `(Obs, g)`. While it is not full, append. Afterwards the
     t-th record offered replaces a random slot with probability
     `min(1, recency * capacity / t)`. `recency = 1` is a uniform average over the
     whole run; the default `recency = 2` weights records in proportion to how late
     they arrived (the same linear weighting the table trainer uses).
3. **Learn.** `ceil(reuse * new_records / batch)` Q steps, and `pi_ratio` times as many
   PI steps. One step: the main thread draws batch indices uniformly from the buffer;
   threads claim chunks of 32 from an atomic counter, re-encode, run forward and
   backward into a per-thread gradient buffer; the main thread sums the buffers,
   divides by the batch size, clips the global norm and applies Adam.
   - Q loss: squared error between `out(taken)` and `ret`. Plain Monte Carlo targets,
     no bootstrapping, no target network.
   - PI loss: cross-entropy of the softmax over all legal moves against `g`.
4. **Report.** Every `--eval-every` games: one log line (games, games/s, Q loss, PI
   loss, epsilon, learning rate, mean actions per game, share of drawn games, buffer
   fill) plus a strength reading. Mini-game: exact exploitability of PI (purify 0.1),
   PI raw and greedy Q. Full game: greedy Q against the casual heuristic and against
   the table, 4,000 games each, with Wilson intervals. Every `--ckpt-secs`: checkpoint.
5. **Finish.** `--final-pi-steps` extra PI steps on the reservoir, then save both
   networks.

**Warm start (full game only, `--prior heuristic`).** For the first `--warm-games`
games every seat plays the casual heuristic with 25% uniformly random moves. Q learns
from these games as usual (they are valid Monte Carlo targets for that behaviour);
nothing is offered to the PI reservoir. Then self-play switches to the Q network. The
mini-game always runs with `--prior none`, so its check involves no hand-made play.

**Machine rules.** At most 6 threads. Long runs go in the background at `nice -n 10`,
one heavy job at a time. `--hours` stops on wall-clock time and writes a checkpoint.

### 5.1 Defaults

| | Full game, 2 players | Mini-game |
| --- | --- | --- |
| trunk; head | 256, 256; 128 | 128, 128; 64 |
| init | uniform +/- sqrt(6 / fan-in), with fan-in 64 for W1 and 8 for Wa; `wo` scaled by 0.1; biases 0 | same |
| Adam | beta 0.9 / 0.999, eps 1e-8 | same |
| learning rate | 1e-3, linear decay to 1e-4 over the run | same |
| batch | 1,024 | 512 |
| gradient clip (global norm) | 5 | 5 |
| round | 256 games | 2,000 games |
| Q ring | 1,000,000 records | 200,000 |
| `reuse` | 1 | 2 |
| PI reservoir; `recency` | 2,000,000 records; 2 | 500,000; 2 |
| `pi_ratio` | 0.25 | 1 |
| final PI steps | 3,000 | 3,000 |
| epsilon, play decisions | 0.05, linear decay to 0.01 over the run | 0.05, constant |
| epsilon, set-up decision | 0.15, linear decay to 0.05 | 0.05, constant |
| prior; warm-up | heuristic; 200,000 games | none |
| run length | `--hours 4` | 8,000,000 games, then 16,000,000 if PI is still falling |

These are starting values. The mini-game column mirrors the tabular stand-in of
section 9 (epsilon 0.05); the rest is untuned.

### 5.2 Memory

Q ring 1M records and PI reservoir 2M records at 112 bytes each are about 0.34 GB. Two networks
with Adam moments and six per-thread gradient buffers are under 20 MB. Expected
resident size is under 0.5 GB (limit 3 GB). `nn-bench` prints the peak. (As built it
prints the resident size at exit; the peak is the "peak memory footprint" line of
`/usr/bin/time -l`, see `logs/nn-bench.txt`.)

### 5.3 Expected speed (estimates until `nn-bench` runs)

- Kernel, measured on this machine with random weights and synthetic inputs (section
  9): 256-wide network about 353,000 decisions/s and 167,000 training samples/s on 6
  threads; 128-wide about 817,000 and 437,000.
- A two-player game has 62 (casual heuristic self-play) to 109 (table self-play)
  decisions with a real choice, about 5-6 legal moves each (measured, section 9).
- Per game at 6 threads: play 0.17-0.31 ms, Q learning 0.36-0.66 ms, PI learning about
  0.12-0.21 ms. That bounds throughput at roughly 850-1,500 games/s. After encoding,
  Adam, thread start-up per step, two efficiency cores and a shared machine, the
  planning figure is **300-600 games/s, so 4-9 million games in 4 hours**. Not measured.
- Mini-game: about 5.5 real decisions per game. Planning figure 5,000-10,000 games/s, so 8M games
  in 15-30 minutes. Not measured. With batch 512 a step is about 1 ms of work, so
  starting threads per step may cost over 10%; if `nn-bench` shows that, use a
  persistent worker pool (`std::sync::Barrier`).
- Exact check: at most about 523,000 network decisions per seat; estimated 10-20 s.

## 6. Mini-game path and gates

`palace nn-train --rules tiny` runs the identical code on `Rules::tiny()`: same `Obs`,
same encoders (2-player layout), same loop, only the defaults column differs.
`track_obs` stays on for `exact.rs` and is ignored by the encoder.

Exact check, with the existing API unchanged:

```rust
let pol = NnPolicy { net: &pi, purify: 0.1, label: String::new() };
let (e, b0, b1) = exploitability(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| pol.strategy(&ru, s, m, p));
```

The best responder in `exact.rs` remembers everything and may use every legal move, so
the number is a true exploitability of the network's policy, provided the encoder does
not leak. A leak would not make the check fail; it would silently report a wrong
number. Tests 1-3 are what make the check valid and must stay in the suite.

**Pre-declared headline:** PI with `purify 0.1` (the same clean-up the table player
uses), stored as f16. Always printed beside it: PI raw, PI f32, greedy Q. Reporting the
best of several would be selection, so the headline is fixed here.

Stage 0 gates, in order:

1. Tests of section 8 pass.
2. `palace nn-feat` reproduces the reference numbers of section 9 from committed code
   (feature floor below 0.005; tabular average policy below 0.02 at 4M games).
3. `palace nn-bench` numbers recorded in `logs/nn-bench.txt`. If the full-game
   end-to-end figure is below 150 games/s, shrink the trunk to 192, 192 and re-measure
   before any long run.
4. Mini-game run, logged to `logs/nn-exact.txt`.
   - Headline below 0.02: go to stage 1a.
   - Between 0.02 and 0.083: go to stage 1a, record the miss, then try the fallbacks.
   - Above 0.083 (worse than the coarse table): stop and report.

Fallbacks if the headline misses, in this order, each a separate logged run:
(a) 16M games and a final learning rate of 3e-5; (b) `--avg-opp 0.5`: in each game one
seat plays Q as above and each other seat plays PI with this probability; only Q seats
produce records (fictitious self-play; built only if needed); (c) the regret-based
design of section 10, as new work needing its own go-ahead.

Stage 1a: one run, `palace nn-train --rules house --players 2 --hours 4`, in the
background. Then `nn-eval` with 40,000 games. Success for this stage: greedy Q or PI
wins more than 50% against the table with the whole 95% interval above 50%. Also
reported against the design note's targets (above 60% against the table, above 70%
against the casual heuristic), as met or not. Two candidates are compared, which is
mild selection; both rows are printed. If neither beats the table, the result is "keep
the table" and the learning curve is published as it is.

## 7. Commands (`src/main.rs`)

| Command | Purpose |
| --- | --- |
| `palace nn-feat [--games 4000000] [--threads 4]` | Mini-game reference numbers from committed code: CFR+ and its argmax-purified strategy; feature floor (`ObsAbs` through the existing `train` and `train_q`); tabular stand-in of this method on `ObsAbs` keys (greedy Q and averaged policy). Also runs the exhaustive information-set check. |
| `palace nn-bench [--rules house\|tiny] [--players N] [--trunk 256,256] [--head 128] [--threads 6] [--secs 20]` | Decisions/s, training samples/s (Q and PI), end-to-end games/s including learning, cost of thread start-up per step, peak memory; for 1 and T threads. Run before any long job. |
| `palace nn-train --rules house\|tiny [--players N] [--games G] [--hours H] [--threads 6] [--out runs/NAME] [--resume runs/NAME] [--seed 1] [--trunk ..] [--head ..] [--batch ..] [--round-games ..] [--ring ..] [--reuse ..] [--lr ..] [--lr-end ..] [--eps ..] [--eps-end ..] [--eps-setup ..] [--eps-setup-end ..] [--prior heuristic\|none] [--warm-games ..] [--vs-heuristic SHARE] [--vs-table SHARE] [--pi-cap ..] [--pi-ratio ..] [--pi-recency ..] [--final-pi-steps ..] [--eval-every G] [--ckpt-secs 600]` | The loop of section 5. Stops at `--games` or `--hours`, whichever comes first. `--vs-heuristic` and `--vs-table` (added for section 14, default 0) hand one seat to a fixed player in that share of the games. |
| `palace nn-exact --pi FILE [--q FILE]` | Exact mini-game exploitability: PI purify 0.1 (headline), PI raw, greedy Q; same line format as `palace exact`. |
| `palace nn-eval --players N --q FILE [--pi FILE] [--games 40000] [--threads 6] [--search S]` | Win rates with Wilson intervals against random, lowest-card, casual heuristic and the table (read only). With `--search S`: look-ahead on the network against look-ahead on the table. |
| `palace nn-export --in runs/NAME-q.pnn --out strategy/FILE.pnn [--dtype f16]` | Checkpoint to shipped file; prints size and, on 2,000 positions, the largest output difference and best-move agreement against f32. |

Existing commands keep their behaviour. The look-ahead match is optional in stage 1a:
at an estimated 0.2-0.5 s per move a 1,500-game match takes 1-4 hours on 6 threads.

## 8. Tests (`tests/nn.rs` and unit tests; whole suite under about a minute in release)

1. **No leak, PLAY.** Random games with 2, 3 and 4 players and the mini-game; at every
   decision `Obs::from_state(s, me) == Obs::from_state(&s.determinize(ru, me, rng), me)`
   for 8 resamples.
2. **No leak, SETUP.** For each seat in SETUP: re-deal every other seat from the cards
   `me` has not seen and let earlier seats choose different face-up cards (as
   `search.rs` does); `Obs` must not change.
3. **Information-set check, whole mini-game.** Walk the tree with `exact::deals` and
   `exact::outcomes`; all states sharing `obs[turn]` must give identical `Obs`. Also
   count (without asserting) how many distinct observation histories share one `Obs`.
4. **Card count.** In PLAY `unseen[r] == pool[r] + sum over opponents of (hand - known)`;
   in SETUP `unseen == deck - own hand`. The true state is read by the test only.
5. **Legal moves.** `Obs::legal` equals `State::legal` in content and order over random
   games (all player counts, mini-game); move encodings are pairwise distinct.
6. **Encoder shape.** `state_dim` is 478 / 600 / 722 and `ACT_DIM` is 106; indices in
   range and strictly increasing; values in [0, 1]; at most 256 non-zeros.
7. **Sensitivity and symmetry.** Hand-built positions (as in `tests/engine.rs`):
   changing own hand, an opponent's face-up card, a pick-up, or `eff` under a 3 changes
   the expected inputs; a 2-player position with the seats swapped encodes identically
   for the mover.
8. **Forward pass.** A hand-computed tiny network; sparse path equals a naive dense
   path within 1e-5; softmax over legal moves sums to 1.
9. **Gradient check.** Small net (trunk 8, 8; head 6): backprop against central finite
   differences for the Q loss and the PI loss.
10. **Adam and fitting.** One step on a known quadratic matches the hand value; the net
    fits 64 fixed random samples to squared error below 1e-3.
11. **Threads.** Batch gradient with 1 and with 6 threads agrees to 1e-5 relative.
12. **Weight file.** f32 round trip is bit-exact; f16 export agrees on the best move on
    at least 99% of 1,000 positions; wrong magic, version, player count, rules hash,
    truncation and bad checksum each return `Err`; one stored golden output for a
    fixed-seed network on a fixed position (guards layout drift).
13. **Reservoir.** Uniform retention for `recency = 1` over a long stream; later items
    favoured for `recency = 2`; capacity respected.
14. **Policy legality.** `NnPolicy` (Q and PI) with random weights: 1,000 games each for
    2, 3, 4 players and the mini-game; every move is legal, `State::check` passes, no
    network call on a forced move.
15. **Determinism.** Mini-game training, 1 thread, 20,000 games, same seed twice:
    identical weight files. (Not promised with more threads: gradient sums reorder.)
16. **`ObsAbs`.** The candidate list is a function of the key over 10,000 mini-game states.
17. **Learning smoke test.** Mini-game, fixed seed, about 150,000 games: PI
    exploitability below 0.25 (uniform random is 0.54). Loose on purpose; the real
    figure comes from `nn-exact`.

`cargo test --release` must pass before each commit; existing tests are untouched.

Build order, one commit each: (1) `obs.rs`, tests 1-7 and 16, `nn-feat`; (2) `nn.rs`,
tests 8, 12, 14; (3) `nntrain.rs`, tests 9-11, 13, 15, 17, `nn-bench`; (4) mini-game
run and `logs/nn-exact.txt`; (5) stage 1a run, `nn-eval`, logs and a short write-up.

## 9. Evidence behind the choices

Measured on 2026-12-23 on the target machine with a throwaway harness that linked this
crate from outside the repository. The harness is not committed, so treat these as the
judge's working numbers until `palace nn-feat` and `palace nn-bench` reproduce them
(gate 2). "Tabular" means a hash table keyed by the fields of `Obs` in place of a
network, so the numbers show what the method does without approximation error.

Mini-game, exact exploitability in game points:

| What | Result |
| --- | --- |
| CFR+ 200 iterations, average strategy | 0.0005 |
| The same strategy with every information set reduced to its single most likely move | 0.0000 |
| Feature floor: existing probe trainer on `Obs` keys, 1M / 4M games | 0.0005 / 0.0001 |
| Existing value-table trainer (regret matching) on `Obs` keys, 1M / 4M / 16M games | 0.0133 / 0.0049 / 0.0026 |
| Tabular Deep Monte Carlo, greedy policy: 6 settings x 5 checkpoints from 250k to 8M games | 0.0057 to 0.0414, not monotone; 21 of 30 below 0.02 |
| The same Q tables played with a softmax (temperature 0.02 to 0.1) | 0.007 to 0.087, usually worse than greedy |
| Average of the greedy choices in that self-play, linear weighting, 3 seeds, at 1M / 4M / 16M games | 0.013-0.022 / 0.008-0.010 / 0.007-0.008 |
| Same, uniform weighting | 0.016-0.029 / 0.010-0.013 / 0.008 |
| Same, when the opponent plays the average policy 50% to 100% of the time (24 runs), at 4M / 16M games | 0.004-0.020 / 0.001-0.010 |

What this says:

- A deterministic policy can pass the check; the mini-game does not need mixing.
- The inputs of section 3 are enough for the mini-game; no move history is needed there.
  Dropping burned cards, plies left or `known` from the key made no measurable
  difference either, so the mini-game cannot tell us which inputs matter in the full game.
- Greedy Deep Monte Carlo alone hovers around the target and does not settle. The
  average of its choices falls steadily and is under the target by 4M games in all six
  plain self-play runs. Hence the PI network, and hence PI as the headline.
- Letting the opponent play the average policy (fictitious self-play) was not
  consistently better, so the default keeps plain self-play and PI stays a by-product.

Other measurements:

| What | Result |
| --- | --- |
| Random self-play, 2 players, 20,000 games | 368 actions per game, 68.7% drawn at the 400-action cap |
| Casual heuristic self-play, 2 players | 73 actions, 62 real decisions per game, 4.8 legal moves per decision |
| Table self-play, 2 players | 120 actions, 109 real decisions per game, 5.9 legal moves (maximum seen 40) |
| Set-up choices per seat, 2 players | 15.3 on average |
| Mini-game, casual heuristic self-play | 7.8 actions, 5.4 real decisions per game |
| Kernel benchmark, 256, 256; 128 network, 1 / 6 threads | 75,000 / 353,000 decisions/s (5 moves each); 39,000 / 167,000 training samples/s |
| Kernel benchmark, 128, 128; 64 network, 6 threads | 817,000 decisions/s; 437,000 training samples/s |
| Kernel benchmark, four 512-wide trunk layers, 6 threads | 29,000 decisions/s; 6,300 training samples/s |

The kernel benchmark uses random weights and synthetic inputs and has no Adam step,
encoding or game engine in it. End-to-end games/s has not been measured.

## 10. Why this approach, and what was rejected

Three proposals were compared against the code and the measurements above.

**Chosen base: the factored Q network with a Rust learner in one process.** It is the
only proposal with a measured speed, the measurement was reproduced, and it keeps the
crate free of dependencies. Scoring a move costs one small head instead of a full
network pass, which is what makes a laptop run of several million games possible.

**Grafted in:**

- The average-policy output, promoted from "fallback" to a standard part, as a separate
  network trained from a reservoir. In the tabular test it is the difference between
  hovering around the target and passing it. As a separate network it cannot disturb Q.
- The heuristic warm start for the full game, because random play does not finish games.
- The feature-floor check (`ObsAbs`), the exhaustive information-set test and the
  sensitivity and seat-symmetry tests.
- The observation that the exact check is only valid if the encoder cannot leak, so the
  leak tests are part of the gate, not optional.
- A single pre-declared headline number instead of the best of a sweep.

**Rejected:**

- *Plain Deep Monte Carlo with one concatenated 3x256 network.* About five times the
  work per decision (every move pays for the whole network), and on its own the greedy
  policy did not settle below the target in the tabular test. Its softmax and
  checkpoint-averaging mitigations: softmax was worse than greedy in the test, and
  averaging checkpoints cannot be shipped as one small file.
- *All-binary inputs stored as bit sets.* Not needed once buffers store `Obs`; a few
  scaled counts are kept.
- *Static per-thread work split for bit-identical multi-thread runs.* Two of the six
  threads land on efficiency cores, and a static split waits for the slowest. Exact
  repeatability is kept for 1 thread only.
- *8-bit weights.* f16 is 0.47 MB for two players, inside the 1 MB budget, and needs no
  accuracy study. 8-bit stays reserved in the format.
- *The regret-based design (three networks: critic, average regret, average policy).*
  Its tabular counterpart is the best learner here (0.0049 at 4M games against about
  0.009 for the averaged greedy policy), and it is the only one aimed at an equilibrium
  by construction. It was not chosen because it is roughly three times the code and
  moving parts (three networks, two reservoirs, per-iteration critic refits, regrets
  taken as differences of critic outputs), it gets through fewer games in the same
  hours (its own estimate was 150-300 games/s), and the simpler method already passes
  the tabular version of the check with a wide margin. It stays the documented next
  step if PI misses the mini-game target for reasons that point at the method.
- *Sample reuse of 2 in the full game, a 2M-sample ring.* Reduced to one use and 1M: the
  learner, not the actors, is the bottleneck, and fresh noisy samples are worth more
  than repeated ones. This is a judgement, not a measurement.
- *A PyTorch learner.* No torch on the machine, a network install would be needed, and
  at this network size it buys nothing.

## 11. Risks and open points

- **The network may not reproduce the tabular result.** Section 9 shows the method
  passing with exact tables. A network adds approximation error and noise from
  win/loss targets; the mini-game check is where that is found out.
- **It may not beat the table.** 4-9 million games is small for this kind of training,
  and about 235,000 weights may be too few. The stop rule is "keep the table".
- **Speed is unmeasured end to end.** If `nn-bench` shows a third of the planning
  figure, a 4-hour run is about 1.5-3 million games.
- **PI in the full game averages over the whole run**, early weak play included
  (linearly down-weighted). It may be clearly weaker than greedy Q head to head; that
  is why both are evaluated.
- **Greedy Q has no equilibrium guarantee** and may be exploitable in ways a match
  against the table does not show. The average of self-play policies is not fictitious
  play either; the evidence for it is the mini-game result, not a theorem.
- **The warm start biases early training towards the casual heuristic's habits** (for
  example never picking up by choice). Epsilon exploration is what has to undo that.
- **No move history in the inputs.** Free in the mini-game; unknown in the full game.
- **Set-up is one noisy decision per game with about 15 options**, and it is the biggest
  single decision in the game. It may be learned slowly; compare the network's face-up
  choices with the table of `FINDINGS.md` after the run.
- **Hand-written backprop** is the likeliest place for a silent bug; tests 9-11 and the
  mini-game check are the safeguards.
- **Epsilon-greedy targets are values under a noisy policy**, which can flip close
  decisions. Deviating once per game (as `train_q` can) would give cleaner targets at
  the cost of data; not built.
- **Three and four players** get encoder and legality tests only. No equilibrium notion
  applies and no strength evidence for them comes from this work.
- **Resume loses the buffers**, so a resumed run is not identical to an uninterrupted one.

## 12. As built (2026-12-25)

Build steps 1 to 3 of section 8 are done except for the command listed under "not
built". Step 4, the mini-game gate run, is in section 13. The stage 1a run (step 5) is
in section 14.

Order of the gates as it happened: the mini-game run (gate 4) was made before `palace
nn-feat` (gate 2) existed, against the order of section 6. `nn-feat` was built
afterwards and its gate is met (`logs/nn-feat.txt`, summary at the end of section 13).

Where the code differs from the text above:

| Spec | As built | Why |
| --- | --- | --- |
| Checkpoints in `runs/`, finished networks `strategy/nn-tiny-q.pnn` etc. | Everything under `strategy/nn/`: `NAME.opt` (the checkpoint), `NAME.q.ckpt`, `NAME.pi.ckpt` (f32 copies of the two networks for `eval --net`) and the finished `NAME-q.pnn`, `NAME-pi.pnn` (f16). `.gitignore` keeps all but `*.pnn` out of git. Default `NAME` is `tiny` or `2p` / `3p` / `4p`. | One place for network files |
| A checkpoint is the two f32 network files plus the side file `NAME.opt` | `NAME.opt` (format `PALOPT2`) is the whole checkpoint: settings, counters, Adam state and both networks at full precision, with a checksum, written to a temporary file and renamed. `--resume` reads only this file. The first build wrote three files one after another and resumed from whatever it found, so a run killed between the writes carried on with newer weights and older optimiser state and game count without a word. Old `PALOPT1` state files still resume, but only if the game counts stored in the three files agree. | A checkpoint must be all old or all new |
| `palace nn-eval` | `palace eval --net FILE`: the network (Q or PI, told from the file) against random, lowest-card, the casual heuristic and the table. `--search S` makes the hero the rollout search with the network as base policy (against the heuristic, the bare network and the table). `--opp-search S` plays one match against the rollout search on the table. `--rules tiny` plays the mini-game. | Asked for as part of the existing command |
| `.opt` holds the RNG state | No RNG state is stored: the random numbers of round r come from (seed, r), and of game g in it from (seed, r, g) | Nothing to save, and `engine::Rng` stays untouched |
| `--hours` only | also `--secs`; time used before a `--resume` counts towards the limit | Short test runs |
| Strength reading every `--eval-every` games | also a plain progress line every `--log-secs` | Long gaps between readings |
| Persistent worker pool "if `nn-bench` shows the need" | Threads are started per step. Measured cost 0.05 to 0.10 ms against about 2 ms (mini-game) and about 11 ms (full game) per step | About 5% in the mini-game, 1% in the full game |
| Q loss | `(out - result)^2`, gradient `2 (out - result)` | The spec did not fix the factor |

Additions: `--clip`, `--quiet`; unknown options and unparsable values are errors, not
silent defaults; `nn-bench` takes the `nn-train` options plus `--bench-secs`.

`palace nn-feat [--games 4000000] [--seeds 3] [--threads 3] [--eps 0.05] [--step 0.01]`
(gate 2) is `src/nnfeat.rs`: the feature floor through the existing
`train` and `train_q` on `ObsAbs` keys, and a tabular stand-in of this method (value
table moved towards game results, average of the best-scoring moves with linear and
with uniform weighting, three seeds). It does not repeat the CFR+ lines of `palace
exact` or the information-set walk, which `nn-exact` and the tests do. It is a new
measurement, not the uncommitted harness of section 9; `logs/nn-feat.txt` sets the two
side by side.

Not built: `palace nn-export` (`nn-train` already writes the f16 files; the agreement
statistics against f32 are not printed anywhere). The fallback `--avg-opp` is not built
either.

Tests added in `tests/nntrain.rs` (spec numbers 9, 10, 11, 13, 15, 17): backprop
against central finite differences of an independent double-precision implementation of
the loss, for every weight, both losses, 2 to 4 players and one to three trunk layers;
Adam by hand; fitting 64 fixed samples; 1 against 6 threads; the reservoir; self-play
records; settings; repeatability on one thread; a short run with resume; a short
full-game run with the warm start.

Test 17 as specified (150,000 mini-game games, then the exact check) is
`self_play_learns_the_mini_game` and runs in the default suite: PI with purify 0.1 and
greedy Q must both be below 0.25 (five seeds measured 0.049 to 0.104 and 0.007 to
0.043). The first build had only a 60-second form of it marked `#[ignore]`, so nothing
that `cargo test` ran could fail when learning was wrong. With the result credited to
the wrong seat the test now fails at 0.97. The 60-second form is still there:
`cargo test --release --test nntrain -- --ignored --nocapture smoke_60s`.

Further tests added after review: every stored result belongs to the seat that made
the move (each game is played a second time by the test, which keeps its own note of
the seats); a resume starts from the one checkpoint file as a whole, also when newer
network files lie beside it; an old-format checkpoint is refused when its three files
disagree; the exact check gives NaN, and the information-set walk says "not valid", for
a policy whose answers are not probability distributions (see section 13); the random
networks of the information-set test give different answers at different information
sets, so their "0 mismatches" is not the pass of a constant policy; the tabular learner
of `nn-feat` is repeatable and learns. The tests of the whole suite take 46 seconds
on this machine when it is otherwise idle (62 seconds in a run made while it was busy).

Measured speed and memory: `logs/nn-bench.txt` and `logs/nn-smoke.txt`. The learner is
slower than the kernel estimate of section 5.3 (see the log for the figures), so the
games-per-hour planning figure should be taken from the log, not from that section.
For memory read the "peak memory footprint" line of `/usr/bin/time -l`, not "maximum
resident set size": on this machine, which is short of memory and compresses or swaps
idle pages, the resident figure reads low and does not repeat (93, 161 and 169 MB in
three runs of the mini-game benchmark, against a footprint of 168, 163 and 171 MB).
Largest footprint measured so far: 287 MB (the two-player benchmark), far below the
3 GB limit.

## 13. Mini-game gate result (2026-12-25)

Gate 4 of section 6, with the settings of section 5.1 unchanged. The command as run:
`palace nn-train --rules tiny --games 8000000 --secs 1800 --threads 6 --seed 1
--eval-every 500000 --log-secs 60`. `--eval-every` and `--log-secs` only change what is
printed; `--secs 1800` was a safety cap that no run came near (419 to 580 s), so the
learning-rate schedule followed the game count as it does without the cap. Full output:
`logs/nn-mini.txt` (the spec named `logs/nn-exact.txt`; the file is called
`nn-mini.txt`). The two finished networks of that run are committed as
`strategy/nn/tiny-pi.pnn` and `strategy/nn/tiny-q.pnn` (186 KB each), so
`palace nn-exact` reproduces the figures in about a second.

**Headline (pre-declared: PI, purify 0.1, half-precision file, seed 1): 0.0006 game
points. Target below 0.02: met.** For scale: exact CFR+ 0.0005, the value-table trainer
with lossless information sets 0.0013, the coarse table 0.083, the casual heuristic
0.107, uniform random 0.540.

The same command was then repeated with seeds 2 and 3 (and `--secs 900`, again not
reached) to see the spread. Nothing was tuned and no other run was made for these
figures. The networks of the two repeats are committed too
(`strategy/nn/tiny-seed2-*.pnn`, `tiny-seed3-*.pnn`), so every row of the table can be
checked from a clone: `palace nn-exact --pi strategy/nn/tiny-seed2-pi.pnn --q
strategy/nn/tiny-seed2-q.pnn`. Six-thread training is not repeatable bit for bit, so
running the training again gives other last digits (one repeat of the seed 1 command
after the review fixes is in the log).

| Final networks (half-precision files) | PI purify 0.1 | PI raw | greedy Q | Time |
| --- | --- | --- | --- | --- |
| seed 1 (headline) | 0.0006 | 0.0041 | 0.0071 | 419 s |
| seed 2 | 0.0006 | 0.0031 | 0.0214 | 477 s |
| seed 3 | 0.0032 | 0.0050 | 0.0000 | 580 s |

Total training time 24.6 minutes; 13,800 to 19,100 games/s end to end (about 93% of the
time in the learner). Memory: the three runs recorded only the "maximum resident set
size" of `/usr/bin/time -l` (244, 245 and 271 MB), which reads low on this machine and
is a lower bound, not the peak. A repeat of the seed 1 command made after the review
recorded both lines: 244 MB resident, 276 MB peak memory footprint. That repeat (same
command, code as fixed, written to `target/`) ended at 0.0019 / 0.0032 / 0.0000 in 508 s,
with PI purify 0.1 below 0.02 at all 16 checkpoints; it is in the log as a check, not as
a new headline.

The curve, over the 48 checkpoints of the three runs (16 each, 500,000 games apart):

- **PI, purify 0.1:** below the target at every checkpoint, the first included (0.0081,
  0.0060 and 0.0156 at 500,000 games); below 0.01 at 46 of 48; from 2,000,000 games on
  never above 0.0062. It is not monotone: seed 2 rises from 0.0023 at 2M games to 0.0062
  at 4M before falling again, seed 3 from 0.0003 at 5M to 0.0047 at 7.5M. So a
  single figure is good to about +/- 0.003, and "0.0006" should be read as "well under
  0.01", not as a tie with CFR+.
- **PI raw** (no purify): 0.003 to 0.005 at the end, 47 of 48 checkpoints below 0.02.
  The small probabilities the network leaves on bad moves cost 0.002 to 0.004; purify
  removes them.
- **Greedy Q** does not settle, as section 9 predicted from the tabular stand-in:
  between 0.0000 and 0.0464 with no trend, 11 of 48 checkpoints at or above 0.02. Every
  value is a multiple of about 0.0036, as expected of a deterministic policy that
  changes a few single decisions between checkpoints. It reads 0.0000 at 20 of 48
  checkpoints and is often clearly exploitable at the next one. That is consistent with
  plain Monte Carlo self-play chasing a best response to itself; the cause was not
  investigated further because the averaged policy network does not show it. PI stays
  the object to ship wherever exploitability matters. None of the fallbacks of section 6
  was needed and none was built.

**What makes the number exact.** `exact::exploitability` calls the policy on full game
states, so a policy that read hidden cards would get a flattering, wrong figure. Two
things rule that out. The policy under test is `NnPolicy::strategy`, the function the
network plays with; apart from listing the legal moves it reads the state only through
`Obs::from_state` (tests 1-3).
And `exact::infoset_check`, added for this gate, walks the whole game tree (259,657
decision nodes, 234,010 information sets, every line of play and not only the policy's
own) and counts the nodes where the policy answers differently from another node with
the same observation history for the player to move. The count is 0 for all three
policies of all three runs; `nn-exact` and the end of every mini-game `nn-train` run
print it. A test feeds the check a policy that looks at the opponent's hand and requires
it to be caught (5,435 mismatching nodes).

A third condition was found in review and closed afterwards: the best response is only
a true one if every answer of the policy is a probability distribution. A NaN, or
probabilities summing to less than 1, drop lines of play from the responder's value and
make the policy look harder to exploit (uniform play with a NaN at 40,327 of the
259,657 nodes read 0.298 where uniform play is 0.540). The walk used to record the
largest sum error in a way that discarded NaN, and nothing read it. Now
`exact::exploitability` returns NaN for such a policy, the walk counts the bad answers,
and the printed line calls the figures exact only if both counts are zero. The committed
figures were not affected: for all six networks the count is 0 and the largest distance
of a sum from 1 is 2.4e-7, and a network cannot produce such an answer in any case,
because `nn::softmax` and the best-move search turn scores that are not finite into one
certain move (tested with a NaN in the output bias).

**What this does and does not show.** It shows that the encoder, the network, the
hand-written learner and the averaging produce a near-equilibrium policy in a game
small enough to check exactly, from random initial weights, with no hand-made play and
no search. It says nothing about the 52-card game: the mini-game has 234,010
information sets and the network has 92,929 weights and sees every one of them many
times, which will not be true of the full game. Goal 2 (beating the table) was untested at this point; section 14 has it.

**Gate 2, made up afterwards (`logs/nn-feat.txt`).** The gates of section 6 were not
taken in order: the run above was made while `palace nn-feat` did not exist, so at that
point the evidence of section 9 for choosing PI as the headline rested on a harness
that was never committed. `nn-feat` now measures the same things from committed code,
with a learner written anew (first settings tried, no tuning):

| What | Section 9 | `nn-feat` |
| --- | --- | --- |
| Feature floor, probe trainer on `Obs` keys, 1M / 4M games | 0.0005 / 0.0001 | 0.0012 / 0.0002 |
| Value-table trainer on `Obs` keys, 1M / 4M / 16M games | 0.0133 / 0.0049 / 0.0026 | 0.0084 / 0.0052 / 0.0043 |
| Average of the best moves, linear weighting, 3 seeds, 1M / 4M games | 0.013-0.022 / 0.008-0.010 | 0.009-0.012 / 0.008-0.010 |
| Same, uniform weighting | 0.016-0.029 / 0.010-0.013 | 0.010-0.012 / 0.009-0.011 |
| Greedy value table | 0.0057 to 0.0414, not monotone | 0.0071 to 0.0357, not monotone |

Both conditions of the gate are met (feature floor below 0.005; tabular average policy
below 0.02 at 4M games, worst of three seeds 0.0098), and the reading of section 9
holds: the greedy table does not settle, the average of its best moves does. So gates
1 to 4 of stage 0 are now all met, with 2 and 4 in the wrong order. Not reproduced by
`nn-feat`: the rows of section 9 on softmax play, on an opponent playing the average
policy, on the CFR+ strategy cut down to its most likely move, and on dropping fields
from the key. Those remain the unverified working numbers of the harness.

## 14. Stage 1a result: the two-player run (2026-12-25)

Goal 2 is **not met**: the network does not beat the table. By the rule of section 6
the result is "keep the table", and the learning curve is published as it is
(`logs/nn-2p-train.txt`; matches in `logs/nn-2p-eval.txt`; write-up in the section
"Neural network (experimental)" of `FINDINGS.md`).

Training time was capped at 150 minutes in total for this stage (not the "few hours"
of the goal, and not `--hours 4`); 139.7 minutes were used, 110.8 of them by the run
that was kept.

**What was run, in order.**

1. *The settings of section 5.1 unchanged* (planned for 142 minutes). After the warm
   start greedy Q scored 38% and then 27% against the casual heuristic; in self-play it
   fell further, to 18.0% against the casual heuristic and 13.7% against the table at
   700,000 games, with games lengthening (158 actions, 8.6% drawn). Stopped by hand
   after 18 minutes. Its checkpoint at 430,000 games picked the pile up in 32% of the
   decisions where a card could be played (table: 10.6%). The risk "self-play of this
   kind can stall" of the design note happened in its plainest form: two copies of a
   network that hoards do not punish each other.
2. *Pilot A, warm start only, 150 s.* Trained only on casual-heuristic games with 25%
   random moves, the best-scoring move should at least beat that heuristic. It scored
   43.6% after 168,000 games. So the fault is already in step one: ranking moves that
   differ by a few points of win chance from win/loss targets needs more samples than
   this, and the warm start of section 5 does not hand self-play a competent player.
3. *Pilot C, learning rate 2e-4 constant, plain self-play, 360 s.* Greedy Q held 41 to
   46% against the casual heuristic over its first 63,000 self-play games instead of
   falling, but games lengthened again (216 actions, 17.8% drawn).
4. *The run that was kept, 6,600 s:*
   `palace nn-train --rules house --players 2 --secs 6600 --threads 6 --seed 1
   --warm-games 100000 --vs-heuristic 0.5 --lr 2e-4 --lr-end 2e-5 --eval-every 100000
   --log-secs 300`. 3,103,744 games, 467 games/s (80% of the time in the learner), peak
   memory footprint 401 MB.

**Departures from this spec in the run that was kept.** They are the reason the result
is labelled experimental.

| Section 5 | As run | Why |
| --- | --- | --- |
| Plain self-play after the warm start | `--vs-heuristic 0.5` (new): in half of the games one seat, chosen at random, is played by the casual heuristic without exploration; only the network's own decisions are recorded. Default 0, and refused for the mini-game, so sections 6 and 13 are untouched. `--vs-table` exists as well and was not used: the table was never a training opponent. | An opponent that goes out punishes hoarding. Not plain self-play, and the casual heuristic is no longer an unseen opponent in the matches |
| Learning rate 1e-3 falling to 1e-4 | 2e-4 falling to 2e-5 | Pilot C against run 1 |
| Warm start 200,000 games | 100,000 | As in the pilots; in run 1 greedy Q was worse after 200,000 warm-up games than after 100,000 |
| Curve: greedy Q only | Greedy Q and PI purify 0.1 at every reading | Both are candidates |

These settings were chosen by hand after one failed run and two pilots of a few
minutes, each seen once, on one seed. That is selection on thin evidence; none of the
three changes was tested on its own over a full-length run.

**Result** (half-precision files `strategy/nn/2p-q.pnn`, `2p-pi.pnn`; 40,000 games per
match, seeds 11 to 14, which training does not use):

| | vs random | vs lowest-card | vs casual heuristic | vs table |
| --- | --- | --- | --- | --- |
| greedy Q | 98.1% (98.0-98.2) | 76.6% (76.2-77.1) | 55.0% (54.5-55.5) | 43.6% (43.1-44.1) |
| PI, purify 0.1 | 96.0% (95.8-96.2) | 75.5% (75.1-76.0) | 55.0% (54.5-55.5) | 42.7% (42.3-43.2) |
| table (for comparison) | 99.6% | 82.9% | 63.9% | 50% |

- Stage 1a success (a network above 50% against the table, whole interval above 50%):
  **not met**, by 6 to 7 points.
- Design note targets (above 60% against the table, above 70% against the casual
  heuristic): **not met**.
- Look-ahead on greedy Q against look-ahead on the table (80 play-outs): 20.3%
  (16.2-25.2) over 300 games, 23.3% of them unfinished at the action limit; target above
  55%: **not met**. Only 300 of the 1,500 games asked for were played, because one game
  took 22 s on 6 threads (the network is called at every play-out step), which makes
  1,500 games about 9 hours.
- Greedy Q alone against look-ahead on the table: 46.9% (44.4-49.5), 1,500 games; PI
  48.1% (45.5-50.6). The table alone scores 25.9% in that match. See `FINDINGS.md` for
  why this is a statement about the look-ahead player and not about the network.

**The curve.** Averages of five readings (20,000 games) for greedy Q: 44.1% / 32.0%
(casual / table) over 200,000 to 600,000 games, 50.6% / 37.6% over 1.2M to 1.6M, 55.1%
/ 44.3% over 2.7M to 3.1M. A straight line through the last 16 readings rises by 4.4
(standard error 0.6) points per million games against the table for greedy Q and 2.2
(0.5) for PI. So it was still improving against the table when the budget ended. The
learning rate and exploration fall on a schedule that ends with the run, so part of the
late rise may be the schedule; a longer run is a new experiment, not an extrapolation.

**What section 11 got right and wrong.** "It may not beat the table": yes. "PI may be
clearly weaker than greedy Q head to head": no, the two are within a point of each
other against the casual heuristic and the table (and two points against random). "The warm start biases early training towards the casual heuristic's
habits (for example never picking up by choice)": the opposite happened, greedy play on
the warm-start values picks up far too often. "Speed is unmeasured end to end": 467
games/s, inside the 300 to 600 planning figure.

**Not done.** No repeat seed. No ablation of the three changes. No run of plain
self-play at the lower learning rate beyond 6 minutes, so it is not known whether the
guest opponent was needed at all. No 3- or 4-player network. No AWS run (stage 1b), and
none should be planned from this result without a method change: the open problem is
sample efficiency (pilot A), which more machines address only by brute force.
