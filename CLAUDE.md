# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

An interactive browser explorer of **tokenization and vector embeddings** for UCI's
*Neural Networks and Deep Learning* course (Unit 4), for students with a science
background. It is the prerequisite for `../attention`: it ends where that one begins,
with a sequence of vectors and no token knowing about any other. It therefore depends on
nothing from attention and says nothing about positional encoding, which is taught
separately. It is part of a family of sibling tools in `../` (attention, nnintro,
data-model-loss, infoplane, mutual, cnndemo, ntk, polyfit). Match their conventions
before inventing new ones; the lectures repo is `../../lectures`.

The idea is that **tokenizing and embedding are two separate decisions**, and that
neither is unique. There are three Acts, as tabs:
1. **Cutting the stream:** several valid cuts of the same stream, and what each costs.
2. **Token to vector:** id, one-hot, lookup — and for a continuous stream, measurements
   and a projection instead.
3. **What is learned:** only the table is stored; the groups nobody mentioned come back.

## Status

Stages 0–5 are done; Stage 6 (publish) awaits the manual QA checklist, Stage 7 is
`WALKTHROUGH.md`, and Stage 8 is the changes made after the instructor's review. `PLAN.md` is the design; `notes/stageN.md` record what each stage
measured and where it changed the plan. Where the notes and the plan disagree, the notes
are newer. Read `PLAN.md` before changing scope: its boundaries are settled decisions,
not defaults.

## Commands

```bash
uv sync                      # Python 3.12 environment from uv.lock
uv run tokens gate           # Stage 0 check of every candidate -> notes/stage0.json (minutes)
uv run tokens facts          # what the streams and cuts are, as numbers
uv run tokens publish        # trains, then writes frontend/public/data (the committed
                             #   snapshot) and frontend/tests/fixtures (~90 s)
uv run tokens verify         # re-check the committed snapshot
uv run pytest                # pipeline tests, ~40 s

cd frontend
npm ci                       # a fresh `npm install` needs --legacy-peer-deps (notes/stage1.md)
npm run dev                  # http://localhost:5173/tokens/
npm test                     # vitest: goldens, BPE, skip-gram, PCA, Act 1/2/3 models
npm run typecheck
npm run build                # -> frontend/dist
```

No linter or formatter, matching the siblings. **No automated browser tests**: check
views by running the dev server and looking, in both themes. Every real bug in Stages
4 and 5 was found that way and not by a test.

Pushing `main` deploys: `.github/workflows/pages.yml` runs `npm ci`, `npm test` and
`npm run build`, and publishes `frontend/dist` to <https://dkirkby.github.io/tokens/>.
**No Python runs in CI.** The site's numbers are whatever `frontend/public/data` holds
at that commit.

## Architecture

There are two halves, joined by the snapshot contract in `README.md` ("Snapshot
schema"). `src/tokens/export.py` and `frontend/src/model/types.ts` mirror it; change all
three together.

**The pipeline** (`src/tokens/`) runs offline in PyTorch:
1. `streams/` holds the seeded generators: text (the corpus from `../attention`), dna
   (synthetic coding sequences), echoes (audio) and astro (image).
2. `tokenizers/` holds the cuts: `cuts.py` (characters, words, bases, codons in three
   frames, k-mers), `bpe.py` (merges inside words only), `windows.py` (audio frames,
   image patches).
3. `features.py` turns a window into the same descriptors `../attention` uses;
   `embed.py` is skip-gram, PPMI+SVD, purity, Procrustes and the 2-D map.
4. `gate.py` runs the Stage 0 check, `train.py` fits the final tables, `export.py`
   writes the snapshot and goldens, and `cli.py` provides the commands. There is no
   separate `train` command: `publish` trains and then writes.

**The browser** (`frontend/src/`):
- `model/` holds all the math and imports nothing from the DOM:
  - `bpe.ts` replays merges; `embed.ts` is lookup, projection, cosine and distance;
  - `skipgram.ts` is the loss, the analytic gradient and one step, checked against
    PyTorch's autograd;
  - `pca.ts` is the 2-D map (Jacobi), mirroring `embed.map2`;
  - `act1.ts` (the cost curve), `act2.ts` (ids, one-hot, equidistance, the lookup) and
    `act3.ts` (working tables, provenance, step, purity, neighbours, the frame proof).
- `state.ts` is the one session state (act, domain, stream, cut, token), kept in step
  with the URL hash (`#act2/text/s1/bpe_half/t3`; the cut is omitted when it is the
  domain's opening one, so text's words cut gives `#act2/text/s1/t3`). Views subscribe
  to the store and never talk to each other. The merge count and d are *not* in the hash: see the invariants.
- `view/`:
  - `shell.ts` (tabs, domain strip, theme), `strip.ts` (the cut switcher) and `acts.ts`
    (each Act's panel frame and its bridge sentence);
  - `act1.ts`, `act2.ts`, `act3.ts`, with `matrix.ts` for heatmaps and bar rows;
  - `tokens/` (sequence, audio, image, names) and `dom.ts`.

## Invariants that are easy to break

- **Every number shown is computed** from the snapshot or by `model/`, never written
  into a view. A sentence that depends on a number computes it and says it. Where an
  example contradicts the general claim — DNA frames 1 and 2 learn nothing; the selected
  text word scores 71% and not 100% — the UI says so rather than hiding it.
- **The snapshot is written only by `uv run tokens publish`.** Never edit
  `frontend/public/data` or the fixtures by hand. After any pipeline change run `train`,
  `publish` and `verify`, and expect a vitest failure if the browser's math drifts.
  `publish` is reproducible: two runs are byte-identical. `train.py` pins
  `torch.set_num_threads(1)` to keep it that way (`notes/stage5.md`) — don't remove it.
- **A domain ships only if it passes the Stage 0 gate** (PLAN §3.4): neighbour purity by
  a known group must beat the random table by 30 points. DNA additionally must pass in
  frame 0 and *fail* in frames 1 and 2, which is the point of the frame card. If a
  change makes a domain fail, stop and report; don't tune until it passes. Record every
  generator change and its reason in the stage notes.
- **Groups are two hues**, not a ramp: blue `--group-a` and orange `--group-b`, defined
  once in `styles.css` and redefined for dark mode. They were validated pairwise in both
  themes (`notes/stage2.md`); four hues failed the normal-vision floor, and 20 amino
  acids were never going to work. Act 3's map therefore asks "which tokens share *this*
  one's group?" by selection. **The selected token is
  magenta** (`--select`) everywhere it appears — stream, pieces, id, one-hot, table row,
  map — and nothing else is; it always has an outline, ring or rule too. (`../attention`
  still uses a neutral glow.) Negative
  numbers are hatched, not a second hue. Q red, K teal and V amber are reserved for
  `../attention` and must not appear here.
- **A tokenization's vocabulary is built over the whole corpus**, never the display
  streams, or ids index the wrong embedding rows (`notes/stage1.md`).
- **The merge count lives in the store, not the hash**, because it is Act 1's
  affordance: Acts 2 and 3 need the vocabulary and table that exist only at the shipped
  stop. **d is Act 3's control**, held per cut in that view; Act 2 fixes d = 8, the
  largest stop every domain has.
- **The label switches show what the generator knows, and never touch the tokens.** The
  sharp sky (`payload.sharp`) is for looking at only; every feature comes from
  `payload.pixels`. Their state lives in `Strip`, not the hash.
- **Act 3's tables are per cut and per session**; Acts 1 and 2 always show what shipped.
  Provenance follows nnintro's wording. `Restore` returns to what was *loaded*, not to
  the pre-trained table.
- **The handoff to `../attention` is measured, not asserted.** The 200 ms frame and 8×8
  patch cuts reproduce its features to one float32 ULP, and skip-gram agrees with its
  PPMI+SVD table by Procrustes. A test holds both; if one breaks, the two tools have
  drifted apart and that is the bug. Where `../attention` is checked out beside this
  repository, a test also compares the copied echo and sky generators with its own.
- **Nothing animates without a click.** Reduced motion turns animation off.
- **View copy is plain DOM, not markdown.** `*emphasis*` reaches the student as
  asterisks unless it goes through `em()` in `view/dom.ts`. `␣` and token text belong in
  `piece-inline`, not in a prose string.
- **`WALKTHROUGH.md` quotes examples, numbers and URLs** from the current snapshot, and
  `frontend/tests/walkthrough.test.ts` holds them: every link must round-trip, every
  figure must match what the model computes, and every control it tells the reader to
  press must be named by its *visible* label. That test is the guide's only guard — the
  prose around the numbers still needs reading after a pipeline or view change.

## Conventions

- Commit only when the user asks. Ask before adding any dependency, naming it and its
  size. Exact pinned versions: typescript 5.9.3, vite 8.3.5, vitest 4.1.12, katex
  0.19.1.
- Torch is pinned to the lectures repo's version, and seeding uses
  `torch.random.fork_rng`.
- `screenshot*.jpeg` are design mockups and are gitignored; don't commit screenshots.
