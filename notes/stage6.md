# Stage 6 — publish

Nothing about the tool changed here. The stage makes the repository deployable and
tells the next person — or the next session — what the invariants are.

## What was written

- **`.github/workflows/pages.yml`**, from `../attention`'s, with the base path and the
  publish command changed. `npm ci && npm test && npm run build`, then
  `upload-pages-artifact`. **No Python runs in CI**: the site's numbers are whatever
  `frontend/public/data` holds at that commit, and new numbers reach the site only by
  running `uv run tokens publish` locally and committing the result. The goldens run
  *before* the build, so a snapshot the browser's math disagrees with fails here rather
  than reaching students.
- **`CLAUDE.md`**, following the siblings' shape: what the project is, the commands,
  the two halves of the architecture, and the invariants that are easy to break.
- **PLAN §8's manual QA checklist**, for the user to run. It is written against what
  actually ships, not against the plan — the wording of each item matches the wording
  on screen, so a failed item means the tool is wrong rather than the checklist.

## Corrections the writing turned up

Documenting the tool is a check on it, and three claims did not survive:

- **There is no `train` command.** `PLAN.md` and the first draft of `CLAUDE.md` both
  listed one; `cli.py` has `gate`, `facts`, `publish` and `verify`, and `publish` trains
  before it writes. Fixed in both.
- **`README.md`'s timings were stale.** pytest is 40 s, not 20 — Stage 5 added eight
  tests — and `publish` takes about 90 s, which was not stated at all.
- **The QA checklist quoted a hash that does not exist.** `#act3/image/s4/patches16/t7`
  points at the seventh of four patches: 16×16 patches on a 32×32 field give 2×2. The
  token is silently dropped, so pasting it would have tested the wrong state while
  looking fine.

That last one is now a test (`shell.test.ts`, "round-trips the hashes the QA checklist
quotes"). A checklist that quotes state has the same problem as a view that quotes a
number: it goes stale without saying so. The test fails if a cut is renamed or a stream
shortened out from under it.

## Checks

51 pytest, 93 vitest, typecheck, build and `verify` all pass. The workflow itself is
unrun until the first push.

## Left for the user

The checklist in PLAN §8, and two repository settings that cannot be done from here:
Pages set to "GitHub Actions" as its source, and the first push to `main`.
