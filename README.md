# Tokens Explorer

> **This repository has moved and is archived.** The Tokens Explorer now lives in
> [dkirkby/transformer](https://github.com/dkirkby/transformer), and the live page is
> <https://dkirkby.github.io/transformer/tokens/>. What follows is kept as written.

An interactive explorer of **tokenization and vector embeddings** for UCI's *Neural
Networks and Deep Learning* course (Unit 4). It comes before
[`../attention`](../attention) in the course and ends where that tool begins: with a
sequence of tokens, each one a vector. `PLAN.md` is the design; `notes/stageN.md` record
what each stage measured and where it changed the plan.

Four domains, two of each kind. **Text** and **DNA** are discrete: they have a
vocabulary, so a token's vector is a row of a learned table. **Audio** and **image** are
continuous: no two frames of sound and no two patches of sky are the same piece, so
there is no table, and a token's vector is a projection of the measurements it carries.
Both routes end at the same place, an `n × d` array `X`.

Three Acts, as tabs:

- **Act 1, cutting the stream:** characters, BPE or words; bases, codons or overlapping
  k-mers; frame length; patch size. Every cut rebuilds its stream exactly — they are all
  valid — but each gives a different sequence length and vocabulary size.
- **Act 2, token to vector:** an id is a name, not a quantity; one-hot makes every pair
  of tokens equally unlike; a lookup table is that same product, with something learned
  in it.
- **Act 3, what the embedding learns:** tokens that keep the same company end up near
  each other. Edit the table, load a random one, take one gradient step, and watch
  neighbour purity against groups nothing in training was told.

`WALKTHROUGH.md` is the student's guided tour of the three Acts; its links and the
numbers it quotes are tested against the snapshot.

## Commands

```bash
uv sync                      # Python 3.12 environment from uv.lock
uv run tokens gate           # Stage 0 check of every tokenization -> notes/stage0.json (~80 s)
uv run tokens facts          # what the streams and tokenizations are, as numbers
uv run tokens publish        # trains, then writes frontend/public/data (the committed
                             #   snapshot) and frontend/tests/fixtures (~90 s)
uv run tokens verify         # re-check the committed snapshot against itself
uv run pytest                # pipeline tests, ~40 s

cd frontend
npm ci                       # a fresh `npm install` needs --legacy-peer-deps, as in ../attention
npm run dev                  # http://localhost:5173/tokens/
npm test                     # vitest: the browser's arithmetic against the PyTorch goldens
npm run typecheck
npm run build                # -> frontend/dist
```

`publish` is reproducible: running it twice gives byte-identical files, so a diff of
the snapshot shows only what really changed. `train.py` pins a single torch thread to
make that true (`notes/stage5.md`).

No linter or formatter, matching the siblings. **No automated browser tests**: check
views by running the dev server and looking, in both themes.

## Snapshot schema

`frontend/public/data/` is written only by `uv run tokens publish`.
`src/tokens/export.py` and `frontend/src/model/types.ts` mirror this; change all three
together.

### `manifest.json`

| field | meaning |
|---|---|
| `schema` | this schema's version |
| `torch` | the torch version the tables were trained with |
| `d_stops` | the embedding dimensions every table is shipped at: 2, 4, 8, 16 |
| `domains` | `["text", "dna", "audio", "image"]` |
| `seeds` | `train`, `random_table`, `display`, `step`, `dna_transition` |
| `learning_rates` | the three stops the Step button offers |
| `files` | every other file's SHA-256 |

### `<domain>.json`

Common: `id`, `title`, `kind`, `summary`, `streams`, `tokenizations`.

A **stream** has an `id` and a `payload`: the characters for text and DNA, `{wav,
sample_rate, samples, events}` for audio, `{pixels, sharp, objects, seeing}` for image, where
`pixels` are 32×32 and asinh-stretched. `events`, `sharp`, `objects` and `seeing` are what the
generator knows and the tokens do not: each note and echo with its start in samples, the same
field with no noise and almost no blur, the object in each 8×8 cell, and the real blur. DNA
streams also carry `amino_acids`, one per codon, `-1` for the start and stop.

A **tokenization** is one of two kinds.

`kind: "vocab"` (text, DNA) has `vocab`, `vocab_size`, `partition` (false for
overlapping k-mers: lossless, but not a cut), `corpus_tokens` (the mean pieces per
stream over the whole corpus, which is what Act 1's cards and plot show — the six
display streams are only a sample), optional `same_as`, and per stream `ids` and
`starts`. The vocabulary is the **domain's**, built over the whole training corpus,
never the six display streams: a token's id must be the row of the table that was
trained. It may also carry:

- `groups`: per group name, `labels` (one per vocabulary entry, `-1` for no group) and
  `names`. These are the held-out answers — a cue word's category, a codon's amino acid
  — and nothing in training is told them.
- `embedding`: `trained`, `output`, `random` and optionally `ppmi` tables, each keyed by
  dimension; `purity` and `chance` per group; `procrustes` per dimension.
- `step`: the fixed batch one gradient step runs on — `center`, `context`, `negatives`.

`kind: "window"` (audio, image) has `size`, `grid`, `handoff`, `n_tokens`,
`n_features`, `feature_names`, `starts`, per stream `feats`, and `pca` per dimension
(`mean`, `scale`, `components`). `handoff` marks the cut `../attention` attends over:
0.2 s frames and 8×8 patches, which reproduce that tool's `X`.

Text and DNA also ship `alphabet`, `merges` (the learned BPE merge list) and
`bpe_curve`: the vocabulary size and mean sequence length after each merge, measured
over the corpus. Act 1's Merge button walks that curve. DNA ships `genetic_code`. Text ships
`merges_to_words` and `corpus`: how many `sentences` it trained on, one `example` of them,
its `ambiguous` words and its count of `filler` words. Text's six streams are written by
hand (`train.DISPLAY_TEXT`), not drawn from that corpus.

### Golden fixtures

`frontend/tests/fixtures/<domain>.golden.json` holds what the browser must reproduce:
the BPE pieces at several merge counts, nearest neighbours and purity per dimension,
Act 3's 2-D `map` of each table with the share of the variance it keeps, the skip-gram
loss and its gradient from PyTorch's autograd, the table after one step at each learning
rate, and `X` for every window cut. `uv run tokens verify` re-derives all
of it from the snapshot alone, and `npm test` checks the browser against it.

## Deploy

Pushing `main` deploys to <https://dkirkby.github.io/tokens/>. **No Python runs in CI**:
the site's numbers are whatever `frontend/public/data` holds at that commit.
