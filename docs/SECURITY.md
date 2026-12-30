# Threat model

What needs protecting in this project, what does not, and the controls that exist.
The short version: this is a public repository and a static game site with no server
and no user data, so very little is sensitive. The things that matter are money spent
on AWS, credentials that must never be committed, and what gets published.

## What is not a concern

State these plainly so that work is not held up by caution that has no object.

- **User data.** There are no accounts, no forms, no cookies, no analytics and no
  requests to any third party. The page fetches only its own files: the wasm module
  and a strategy table (`web/src/engine/worker.ts`) and the saved Study results
  (`web/src/lib/snapshot.ts`). Settings and the session summary are kept in the
  browser's `localStorage` (`web/src/lib/settings.ts`, `play.ts`, `faceup.ts`,
  `spots.ts`) and never leave the device.
- **Secrets in the code.** The solver, the tables, the networks, the logs and the
  findings are all meant to be public, under the MIT licence. There is nothing to
  hide in them and nothing to obfuscate.
- **Cheating.** A player who opens the developer tools and reads the worker's memory
  cheats only themselves. The rule that the page never receives hidden cards for the
  seat you play is a product rule about fair grading
  ([PRODUCT.md](PRODUCT.md)), not a security boundary. Keep it; do not harden it.
- **Hostile input to the solver.** The command line and the weight and table files
  are run by the person who owns the machine, on their own files. Readers of
  `strategy/*.bin` and `*.pnn` should fail cleanly on a bad file; they do not need
  defending against an attacker.
- **`web/scripts/serve-static.mjs`.** It is a test server bound to 127.0.0.1. It is
  not what serves the site.
- **Availability.** A static site behind a CDN has no server to overload. There is no
  rate limiting to add.

## What is protected

| Asset | Why it matters |
| --- | --- |
| The AWS bill | The design sets a budget of $20 for training ([neural-solver-design.md](neural-solver-design.md), "Guard rails"). A training machine left running, or a larger one launched by mistake, is the most likely way this project costs real money. |
| AWS credentials and Terraform state | They give control of the account. They exist only on the owner's machine and in the state bucket. |
| What the site serves | Whoever can write to the site bucket, or to the code that is built and deployed, decides what visitors' browsers run. |
| What `main` contains | The training machine clones the public repository and runs it as root (`infra/train/train.sh.tftpl`). The repository is also public, so anything committed is published for good. |
| The integrity of the results | Figures in the findings rest on `logs/`. Editing a log or quoting a number with no run behind it damages the one thing the project claims. |

## Trust boundaries

1. **Visitor's browser and the static files.** Nothing flows back. The only question
   is whether the files are the ones that were built.
2. **The repository and the deployed site.** `infra/deploy.sh` builds `web/` and
   uploads `dist/`. It runs by hand with the owner's credentials. There is no CI and
   no automatic deploy.
3. **The repository and the training machine.** `git_ref` of `repo_url` is cloned,
   built and run on first boot. The machine holds a role for one bucket.
4. **Package registries and the build.** The Rust crates have no dependencies. The
   web app's come from npm, pinned by `web/pnpm-lock.yaml`.

## Controls that exist

- **Site bucket is private.** All public access is blocked and the bucket policy
  allows reads only from this one CloudFront distribution (`infra/main.tf`).
- **HTTPS only**, with HSTS, `X-Content-Type-Options`, `X-Frame-Options: DENY` and a
  referrer policy set at CloudFront; only GET and HEAD are allowed (`infra/main.tf`).
- **Training costs nothing until asked.** `terraform apply` creates only free
  resources; a machine starts only with `-var launch=true`
  (`infra/train/main.tf`).
- **A launch has a stated maximum cost.** Spot only, with `max_spot_price`; the plan
  prints `max_compute_cost_usd` (default $0.10 x 10 hours = $1) before it is
  confirmed ([infra/train/README.md](../infra/train/README.md), "Cost control").
- **The machine stops itself.** `shutdown -h` is scheduled for `max_hours` as the
  first step of the boot script, and again when the script exits for any reason; a
  one-time spot instance terminates when it powers off
  (`infra/train/train.sh.tftpl`, `main.tf`).
- **The machine can do little.** No inbound access (the security group has egress
  only), instance metadata needs a token, and its role can read and write one
  private S3 bucket and use Systems Manager. Files in the bucket are deleted after 30
  days (`infra/train/main.tf`).
- **State and variables stay out of git.** `.gitignore` excludes `backend.hcl`,
  `*.tfvars`, `*.tfstate*` and `.terraform/` for both Terraform folders.
- **Pinned dependencies.** `infra/deploy.sh` installs with `--frozen-lockfile`; both
  Terraform folders commit `.terraform.lock.hcl`.

## Rules for a session

1. **Do not run `terraform apply`, `infra/deploy.sh` or any `aws` command that
   changes something** unless the owner asks for that action in so many words. A
   launch spends money and a deploy changes what the public sees.
2. **Do not weaken a cost limit.** A change that raises `max_spot_price`, `max_hours`
   or the instance size, removes either `shutdown`, or makes `launch` default to
   true, needs the owner's decision and a line saying what the new maximum cost is.
3. **Commit no credentials, state, account numbers or personal details.** The
   repository is public and history is permanent. Bucket names include the account
   number, so do not paste Terraform output into a committed file.
4. **Do not add anything that sends data out of the page**: analytics, fonts or
   scripts from another host, error reporting. Today the site makes no third-party
   requests; changing that is the owner's decision.
5. **A new dependency is a decision, not a convenience.** The Rust side has none on
   purpose. On the web side, add one only with a reason, and commit the lockfile
   change with it.
6. **Do not edit files in `logs/`.** A new run makes a new file.

Everything else, changing the solver, the tests, the interface, the documents, needs
no special care beyond the checks in [CLAUDE.md](../CLAUDE.md).

## Open questions for the owner

- Is the $20 training budget in the design note still the limit, and is the AWS
  budget alert it describes in place? The alert is not in Terraform, so the
  repository cannot show it.
- The design note says the running total of training spend "is tracked in this
  repo". Where? No file holds it today.
