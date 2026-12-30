# Stage 1 — the pipeline and the snapshot

30 December 2026. `uv run tokens publish` writes `frontend/public/data` (1.2 MB) and
`frontend/tests/fixtures` (820 KB); `uv run tokens verify` re-derives every golden from
the snapshot alone and passes. 39 pytest tests and 18 vitest tests pass; the frontend
typechecks and builds.

## What the snapshot holds

Six display streams per domain, and every tokenization of each.

| domain | tokenizations (tokens per stream) | embedded |
|---|---|---|
| text | chars (43), BPE halfway (13.0 avg), BPE full (7.8), words (7.8) | BPE halfway, words |
| DNA | bases (78), codons frames 0/1/2 (26), 3-mers (76), BPE (≈25) | codons 0, 1, 2 |
| audio | 100 ms (32), 200 ms (16), 400 ms (8) frames | PCA per cut |
| image | 16×16 (4), 8×8 (16), 4×4 (64) patches | PCA per cut |

Every embedded cut ships four tables per dimension (trained, skip-gram's output table,
random at seed 12345, and for text words the PPMI+SVD table), its purity and chance
level per group, and a fixed step batch of 1024 (center, context, 5 negatives).

## The handoff to `../attention` is reproduced, not asserted

At 200 ms frames and 8×8 patches this tool's features are that tool's, to **9.5e-7** —
one float32 ULP. Not bit-identical: `../attention` computes its descriptors from the
float64 frame array, while this tool re-cuts the float32 waveform the snapshot ships.
`test_audio_handoff_reproduces_attentions_features` pins it at 1e-5, and the audio
descriptor code is the same arithmetic parameterised by frame length rather than fixed
at 0.2 s.

## Two things building it caught

**1. A vocabulary must be the domain's, not the display sample's.** The first publish
built each cut's vocabulary from the six display streams, so text BPE-halfway had 57
entries while its trained table had 131 rows, and DNA BPE had 72 against 204. Token ids
would have indexed the wrong rows and every vector on screen would have been wrong.
Fixed by `export.with_domain_vocab`, which re-indexes a display cut onto the vocabulary
the whole corpus produces and appends anything the sample holds that the corpus does
not. `test_token_ids_index_the_embedding_table` holds it, and the README says it.

This is the same rule Stage 0 already applied to codons, where the fix was visible
(3 streams hold only 1 of the 3 stop codons); here it was invisible, which is why the
test exists.

**2. The goldens' merge-count key.** Python wrote `None` as the key for "every merge";
the browser looked for `null`. Now both say `all`.

## Choices made here

- **Display streams are short.** DNA display sequences are 24 sense codons (78 bases)
  against the corpus's 300, so a strip fits a screen. The embedding is trained on the
  corpus, not on what is shown.
- **Both skip-gram tables ship.** A step moves the output table `U` as well as the
  embedding `V`, so a student who steps twice gets what the pipeline would give. The
  views will show only `V`.
- **The step batch is fixed and seeded**, so a step is reproducible and the goldens can
  pin the loss before and after at each of the three rates.
- **`text/bpe` carries `same_as: "words"`** rather than a second copy of the tables: at
  333 merges BPE *is* the word tokenization, and the view should say so instead of
  implying two different embeddings.
- **The image payload ships asinh-stretched pixels**, the form the browser draws and the
  features use, so the view never re-derives the stretch.

## Not done here, by decision

- No view code: Stage 2 is the shell.
- Audio and image have no learned embedding and no gate, as Stage 0 recorded. Their PCA
  is fitted on a 2000-stream training split with `../attention`'s seed.
- The browser's `model/` covers the arithmetic the Acts need — applying merges, lookup
  and one-hot, projection, cosine, neighbours, purity, the skip-gram loss, its analytic
  gradient and one step. State, views and the shell come later.

## Next

Stage 2: the shell. Tabs, the domain strip, shared state and the URL hash, themes, and
the token strip that every Act mounts.
