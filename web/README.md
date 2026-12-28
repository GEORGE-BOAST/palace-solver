# Palace trainer (web)

A browser version of the practice trainer. Everything runs in the page: the Rust engine
and solver are compiled to WebAssembly (`../wasm`) and run in a Web Worker, and the trained
strategy tables (`../strategy/blueprint-Np.bin`) are fetched as static files. There is no
server; `dist/` is a plain static site.

- **Play**: you play one seat against solver opponents (2 to 4 players). After each move
  you see the win chance of every option, what your choice cost, and a grade
  (Best / Good / Inaccuracy / Mistake / Blunder), with a running session summary. _Hint_
  shows the numbers before you choose (that move is then not counted); _Count_ shows the
  cards you have not seen yet.
- **Watch**: simulated games between any mix of players (solver table, solver with search,
  casual heuristic, lowest card, random) with all hands visible, play/pause, step and speed.

- **Study**: charts in the style of poker strategy grids. Every number comes from
  simulated games: the page opens with results simulated in advance (see below) and can
  add more in the browser.
  - _Face-up choice_: enter any six cards to see every split ranked; all 455 possible
    face-up sets ranked by win chance, as a list with a filter and as a 13 x 13 grid with
    one card fixed. The grid can also show how often each set is dealt and how often the
    solver picks it.
  - _In-play spots_: columns are what the pile demands, rows are the move, cells are how
    often the solver makes that move when it is legal, with or without cards left in the deck.
- **How it works**: the three ideas behind the solver in plain words, and a live game seen
  through its eyes: the few facts its strategy table looks at, how often the table plays
  each move, and the win chance its look-ahead finds for each move.

The Study page opens with results saved in `public/study/` (made by `pnpm study:bake`,
which plays the simulations with Node). Each file is tied to the exact strategy table it
came from by the hash in its name, so after the solver's tables change the old results
are ignored, the page simulates live again, and `pnpm study:bake` makes fresh ones.

## Requirements

- Node 20+ and [pnpm](https://pnpm.io)
- Rust with the wasm target: `rustup target add wasm32-unknown-unknown`
  (no wasm-bindgen or wasm-pack; the bindings are a plain C ABI with no dependencies)

## Commands

Run these in `web/`:

```bash
pnpm install
pnpm dev          # dev server at http://localhost:5173
pnpm test         # unit tests (vitest): engine wrapper, worker protocol, grading, face-up ranking
pnpm test:e2e     # Playwright: a full played game and a full watched game, desktop + phone
pnpm build        # type-check and build the static site into dist/
pnpm preview      # serve dist/ locally
pnpm lint         # oxlint
pnpm format       # prettier
```

The first `pnpm test:e2e` needs a browser: `pnpm exec playwright install chromium`.
The wasm crate has its own tests: `cd ../wasm && cargo test --release`.

`dev`, `build`, `test` and `test:e2e` first run `scripts/prepare-assets.mjs`, which

1. builds `../wasm` for `wasm32-unknown-unknown` and copies it to `src/engine/generated/palace.wasm`,
2. copies the three strategy tables to `public/strategy/blueprint-Np.<content-hash>.bin`,
3. writes `src/engine/generated/manifest.json` so the app knows the file names.

These generated files are not committed. Retrained tables are picked up by the next build;
nothing else needs to change as long as the file format stays the same. Set
`SKIP_WASM_BUILD=1` to reuse an existing `palace.wasm` on a machine without Rust.

## Hosting

`pnpm build` writes `dist/` (about 8 MB, almost all of it the three strategy tables; only
the table for the chosen number of players is downloaded). All asset paths are relative
and routing uses the URL hash (`#/watch`), so the folder works from any static host and
any sub-path with no rewrite rules. Every file except `index.html` and `favicon.svg` has a
content hash in its name and can be cached forever; serve `index.html` with a short cache
time. `.wasm` does not need a special MIME type.

## Layout

| Path                                               | What                                                                                        |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `../wasm/src/api.rs`                               | game sessions, seat-filtered views, built-in players, grading (plain Rust, tested natively) |
| `../wasm/src/lib.rs`                               | the exported functions (numbers in, JSON text out)                                          |
| `src/engine/engine.ts`                             | typed wrapper around the wasm module                                                        |
| `src/engine/protocol.ts`, `worker.ts`, `client.ts` | worker requests and the promise-based client                                                |
| `src/lib/play.ts`, `watch.ts`                      | the two game controllers (state outside React)                                              |
| `src/routes/`, `src/components/`                   | pages and UI (React, Tailwind, Radix UI, TanStack Router/Query)                             |
| `e2e/`                                             | Playwright tests, run against the production build served from a sub-folder                 |

Hidden cards never reach the page for the seat you play: the worker only returns the view
for your seat (your hand, face-up cards, counts, and cards you watched an opponent pick
up), and grading samples the hidden cards the same way the terminal trainer does.
