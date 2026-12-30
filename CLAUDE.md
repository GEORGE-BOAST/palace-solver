# Palace solver and trainer

A strategy solver for the card game Palace (Shithead), 2 to 4 players, with a practice
trainer that grades every move: in the terminal and as a static web app. The results
are in [FINDINGS.md](FINDINGS.md); [README.md](README.md) has the house rules, every
command and how the solver works.

## Layout

| Path | What |
| --- | --- |
| `src/`, `tests/`, `examples/` | the solver: one Rust crate, `palace`, with no dependencies |
| `wasm/` | WebAssembly bindings: a separate crate with a plain C ABI |
| `web/` | the browser trainer (React, Vite, pnpm); see [web/README.md](web/README.md) |
| `strategy/` | trained tables (`blueprint-Np.bin`) and networks (`nn/*.pnn`) |
| `logs/` | raw output of every experiment quoted in the findings; a record, do not edit |
| `infra/` | Terraform for the static site; `infra/train/` for one training machine on AWS |
| `docs/` | the guides below, and the design and spec of the neural-network solver |

## Guides

| File | Read it when |
| --- | --- |
| [docs/PRODUCT.md](docs/PRODUCT.md) | deciding what to build or how to word a result |
| [docs/DESIGN.md](docs/DESIGN.md) | changing anything a person sees in `web/` |
| [docs/SECURITY.md](docs/SECURITY.md) | touching `infra/`, dependencies, or anything that could cost money |
| [.claude/skills/verify/SKILL.md](.claude/skills/verify/SKILL.md) | after any change, before saying it works |

## Checks

There is no CI; these are run by hand. All of them passed on 2026-12-30 except where
noted.

```bash
# solver, from the repository root (about 10 minutes; tests/nntrain.rs is most of it)
cargo build --release
cargo test --release

# wasm bindings
cd wasm && cargo test --release

# web app, in web/ (needs: rustup target add wasm32-unknown-unknown)
pnpm install --frozen-lockfile
pnpm lint
pnpm typecheck
pnpm test
pnpm test:e2e
pnpm format:check
```

`pnpm format:check` fails on the three committed files in `web/public/study/` and on
nothing else. Do not reformat them as part of other work: they are written by `pnpm
study:bake`.

These show that the code is sound, not that a change does what it should. For that,
use the verify skill.

## Conventions

- British spelling, plain sentences, and the reason next to the rule, as in the
  existing documents.
- A number in the findings or the README comes from a run whose raw output is in
  `logs/`. Do not quote a figure without one.
- Say what is proven and what is only measured. The equilibrium is proven for the
  8-card mini-game only (last section of [FINDINGS.md](FINDINGS.md)).
- The repository is public. Nothing private goes in it.
