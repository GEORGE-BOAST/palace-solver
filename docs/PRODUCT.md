# Product principles

What this project is for, and the principles that decide a trade-off. Everything here
is taken from the repository; what the repository does not say is in the last section.

## What it is

Two things built on one engine:

1. **A solver** for Palace under one set of house rules ([README.md](../README.md),
   "The rules it plays"), and a written account of what it found
   ([FINDINGS.md](../FINDINGS.md)): nine rules of thumb a person can follow, each
   with what it is worth in points of win chance.
2. **A trainer**: play against the solver and have every decision graded. It exists in
   the terminal (`palace play`) and as a web app with four pages, Play, Watch, Study
   and How it works ([web/README.md](../web/README.md)). The site describes itself as
   "Free and open source" (`web/index.html`); the licence is MIT.

## Who uses it

- Someone who plays Palace and wants to play it better: the trainer and the short
  version of the findings.
- Someone who wants to know how the answer was reached: the How page, the README's
  "How it works", the logs, and the code.

## Principles

1. **Every number is measured, and the measurement is kept.** Raw output for every
   figure in the findings is in `logs/`. Win rates come with the number of games and a
   confidence interval; the web app shows the margin on every estimate
   (`web/src/components/Grade.tsx`).
2. **Say what is proven and what is not.** The equilibrium is proven for the 8-card
   mini-game only; everything about the 52-card game is measured
   ([FINDINGS.md](../FINDINGS.md), last section). The site says "Measured, not
   proven." and an e2e test checks that it does (`web/e2e/site.spec.ts`).
3. **Report what did not work.** The neural network missed both targets and "the table
   stays the solver" (README). Blocking, and four endgame rules, were tested and
   reported as failures. A negative result is a result; do not leave it out or soften
   it.
4. **Do not claim more precision than there is.** A move that cannot be told apart
   from the top move is shown as "Too close to call" and costs nothing, not "Best"
   (`web/src/lib/play.ts`). With three or four players the app says its look-ahead is
   a rougher guide.
5. **Advice has to be something a person can follow.** The rule player
   (`src/rules_player.rs`) exists to measure rules of thumb in plain words, one at a
   time. A rule that needs a computer at the table is not advice.
6. **The trainer plays fair.** The seat you play never receives hidden cards: the
   worker returns only that seat's view, and grading samples the hidden cards
   ([web/README.md](../web/README.md), end; tested in `wasm/src/api.rs`).
7. **No server, nothing to pay for.** The site is plain static files that work from
   any host and any sub-path; everything runs in the page
   ([web/README.md](../web/README.md), "Hosting"). The summary of a session is "Kept
   on this device".
8. **Small and self-contained.** The solver and the wasm bindings have no
   dependencies (`Cargo.toml`, `wasm/Cargo.toml`: no wasm-bindgen, no wasm-pack). The
   design budget for a network in the browser is 1 MB and 1 ms a move
   ([neural-solver-design.md](neural-solver-design.md), "Risks").
9. **One implementation of the game.** The browser runs the same Rust engine and
   solver as the terminal, compiled to WebAssembly. The rules are not written a second
   time in TypeScript.
10. **Spend little, and know the most a run can cost before it starts.** See
    [SECURITY.md](SECURITY.md) and
    [infra/train/README.md](../infra/train/README.md).

## What it is not

- Not a solver for every variant. It plays the house rules in the README; other
  tables change the switches in `Rules` (`src/engine.rs`) and retrain.
- Not a proof of optimal play for the real game, and it does not present itself as
  one.
- Not a multiplayer or online game. There are no accounts, no server and no play
  against other people.
- Not, at present, a neural-network solver: that work is experimental and the table
  is what the trainer uses.

## Open questions for the owner

- Is there a next goal for the neural-network solver, or is it parked now that the
  table has stayed the solver?
- Should the web trainer ever use a network, or the look-ahead on a network, if one
  beats the table?
- Are other rule sets (a different house's rules) wanted in the web app, or only in
  the code?
- Is the terminal trainer still a product in its own right, or kept mainly as the
  reference for the web one?
- Who is the site for first: people learning the game, or people who already play
  and want to improve? The wording of the Play page would differ.
