---
name: verify
description: Prove that a change works for real before saying it does. Use after any change to src/, tests/, wasm/, web/, strategy/ or infra/, and before reporting that something works, is fixed or is ready.
---

# Verify a change

The static checks are listed in [CLAUDE.md](../../../CLAUDE.md) ("Checks"). Run those
first. This skill is the part on top: run the thing the change touches and look at what
it does. Say which steps you ran and which you did not; never report a step as passed
that you did not run.

Times are from a 4-core Linux container. Every command marked "ran" was run there on
2026-12-30 and passed.

## What to run for which change

| Change in | Run |
| --- | --- |
| `src/`, `tests/`, `examples/` | "Solver" below, then "Web app" (the browser runs the same Rust code) |
| `wasm/` | "Wasm bindings", then "Web app" |
| `web/` | "Web app" |
| `strategy/blueprint-Np.bin` | "Strategy tables", then "Web app" |
| `strategy/nn/*.pnn`, `src/nn*.rs`, `src/obs.rs` | "Solver", then "Networks" |
| `infra/` | "Infrastructure": nothing can be proven locally |

## Solver

```bash
cargo build --release
cargo test --release
```

Passed means every `test result:` line says `ok` and `0 failed` (60 tests pass and 3
are ignored). The whole suite takes about 10 minutes, almost all of it
`tests/nntrain.rs` (about 8.5 minutes; its tests take one lock and run one at a time).
While working on something else, run one file, for example
`cargo test --release --test engine` (under a second) or `--test nn` (20 seconds), and
run the whole suite once before saying the change works.

Then run the command the change affects and read its output:

```bash
# win rates against the baselines: under a second at 2,000 games
./target/release/palace eval --players 2 --games 2000

# the practice trainer: prints a deal and its numbered moves, then quits
printf 'q\n' | ./target/release/palace play --players 2 --samples 50

# the exact mini-game: about 3 minutes
./target/release/palace exact
```

- `eval`: with the committed two-player table, 2,000 games gave 99.8% against random,
  82.8% against lowest-card and 62.7% against the casual heuristic. The 40,000-game
  figures are in `logs/eval-2p.txt`; a change that is not meant to alter play should
  stay inside the printed confidence intervals of those.
- `play`: for a change to the trainer itself, play some moves instead of quitting
  (type a move number, `h` for a hint, `c` for the card count) and check the grades.
- `exact`: compare with `logs/exact.txt`. Run it after any change to `src/engine.rs`,
  `src/exact.rs` or `src/train.rs`, because it is the only exact check there is.

A change to the rules of the game (`src/engine.rs`) also changes what the committed
tables and networks were trained for. Say so; do not report it as verified by the
tests alone.

## Networks

```bash
./target/release/palace nn-exact --pi strategy/nn/tiny-pi.pnn --q strategy/nn/tiny-q.pnn
```

Ran: 3 seconds. Passed means the headline line reads `exploitability 0.0006`, and the
information-set check reports 0 nodes where a policy's answer differed and says "The
policies use no hidden information".

Not run here: `palace nn-train`, `nn-bench`, `nn-feat`, `nn-study` and the long `eval
--net` matches in [README.md](../../../README.md). They take minutes to hours. If a
change needs one, run it, or say plainly that training was not re-run.

## Wasm bindings

```bash
cd wasm && cargo test --release
```

Ran: 30 seconds with the build, 10 tests. These run natively and include the checks
that a seat's view hides the other players' cards (`view_hides_hidden_cards`,
`setup_view_hides_other_face_up_choices` in `wasm/src/api.rs`).

The build for the browser needs the wasm target once per machine:

```bash
rustup target add wasm32-unknown-unknown
```

`web/scripts/prepare-assets.mjs` then builds it as part of every `pnpm` command below.

## Web app

Run these in `web/`:

```bash
pnpm install --frozen-lockfile
pnpm test
pnpm test:e2e
```

- `pnpm test` (ran: 15 seconds, 17 tests) builds the wasm engine and runs the unit
  tests against it.
- `pnpm test:e2e` (ran: 45 seconds, 20 tests) builds the production site, serves
  `dist/` as plain static files from a sub-folder on port 4183, and drives it in
  Chromium at desktop and phone size: a full played game with grading, a full watched
  game, the Study grids, the How page, the footer and the unknown-address page.
  Passed means `20 passed`. Playwright starts and stops the server itself.

The tests need the Chromium revision that the pinned `@playwright/test` expects. In a
container where browsers are preinstalled under `/opt/pw-browsers` and downloads are
off, the revision may differ and every test fails with "Executable doesn't exist at
.../chromium_headless_shell-NNNN/...". Do not run `playwright install` there. Point
Playwright at a folder that maps the expected name to the installed browser (replace
`NNNN` with the number in the error and `1243` with the installed revision):

```bash
B=$(mktemp -d)
ln -s /opt/pw-browsers/chromium_headless_shell-1243 "$B/chromium_headless_shell-NNNN"
PLAYWRIGHT_BROWSERS_PATH="$B" pnpm test:e2e
```

Ran with `NNNN` = 1260: 20 passed. On a machine with network access the web README's
`pnpm exec playwright install chromium` is the normal way (not run here).

A change to the interface that the tests do not cover has to be looked at. Build and
serve the site, take a screenshot at phone width, and read it:

```bash
pnpm build
node scripts/serve-static.mjs dist 4183 / &
SERVER=$!
CHROMIUM=/opt/pw-browsers/chromium node -e "
import('@playwright/test').then(async ({ chromium }) => {
  const b = await chromium.launch({ executablePath: process.env.CHROMIUM || undefined });
  const p = await b.newPage({ viewport: { width: 390, height: 844 } });
  await p.goto(process.argv[1]);
  await p.getByTestId('table-status').waitFor();
  await p.screenshot({ path: process.argv[2], fullPage: true });
  await b.close();
});" http://127.0.0.1:4183/ /tmp/play.png
kill $SERVER
```

Ran as written. Leave `CHROMIUM` unset where Playwright's own browser is installed.
Change the address to `http://127.0.0.1:4183/#/watch`, `#/study` or `#/how` for the
other pages (wait for something that page shows instead of `table-status`), and add
clicks before the screenshot to reach the state the change is about. Check the result
against [docs/DESIGN.md](../../../docs/DESIGN.md). Add an e2e test for behaviour that
should stay.

`pnpm dev` (a dev server on port 5173) was not run here; the tests and the hosted site
both use the production build, so verify against that.

## Strategy tables

A retrained `strategy/blueprint-Np.bin` changes the hash in the file name the site
loads, so the saved Study results in `web/public/study/` no longer match and the Study
page falls back to simulating live. [web/README.md](../../../web/README.md) explains
this; `pnpm study:bake` makes fresh ones (not run here). After a new table, run
`palace eval` for that player count, then "Web app".

## Infrastructure

Nothing under `infra/` can be proven from a session, and a session must not try: see
[docs/SECURITY.md](../../../docs/SECURITY.md). `terraform` is not installed in the
container this was written in, so not even `terraform validate` was run. Not verified
locally, and to be stated as such:

- `infra/deploy.sh` and the live site.
- `terraform plan` or `apply` for `infra/` and `infra/train/`.
- `infra/train/train.sh.tftpl`, which only ever runs on the training machine.

For a change there, check by reading that the cost limits in
[infra/train/README.md](../../../infra/train/README.md) ("Cost control") still hold,
and leave the plan and the apply to the owner.
