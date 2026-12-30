# Stage 0 — does a learned embedding recover the structure?

30 December 2026. `uv run tokens gate` writes `notes/stage0.json`; this is the reading
of it. 96 runs (8 tokenizations × 4 dimensions × 3 seeds) in 80 s on 10 workers.
Skip-gram with negative sampling, Adam at lr 0.01, 5 epochs, batch 4096, 5 negatives,
unigram^0.75 negatives — the defaults in `embed.SkipGramConfig`, not tuned per case.

**Verdict: the plan's two discrete domains ship.** DNA codons in frame 0 and text words
both clear the gate by a wide margin, and the reading-frame contrast the plan asked for
came out exactly as designed. No generator was changed to make anything pass; the only
change made during the stage was to BPE, and it was made for a reason that had nothing
to do with the gate (below).

## What the gate measures

Neighbour purity against groups nothing in training is told: a cue word's **category**
(music, sport, nature, money) or its **triple** (the three cues of one word's one
sense), and a codon's **amino acid**. For a token in a group of *g*, the *g−1* nearest
other tokens in the whole vocabulary are counted. Two baselines: a **random table**, and
**chance** = (g−1)/(V−1), which is what one-hot ids score, since one-hot makes every
pair equidistant. A setting passes at **+30 points over the random table**.

## The streams

| | text | DNA |
|---|---|---|
| source | `../attention`'s generator, vendored | new, `streams/dna.py` |
| corpus | 20,000 sentences, 42.8 characters each | 400 sequences, 906 bases each |
| vocabulary | **98 words** (6 ambiguous + 72 cues + 20 filler) | 64 codons (61 sense + 3 stop), 20 amino acids |
| groups | 4 categories of 18 cues; 24 triples of 3 | 20 amino acids, sizes 1–6 |
| context | the sentence (a bag: every pair) | ±2 codons (a bag within the window) |

PLAN.md §2.1 said the text vocabulary was 61 words. It is **98**; the plan is corrected.

## Results

Mean over 3 seeds, in points. "Gain" is over the random table; the gate is +30.

| case | d=2 | d=4 | d=8 | d=16 | chance | verdict |
|---|---|---|---|---|---|---|
| **dna/codons0** (amino) | 47.7 | 96.4 | **100.0** | **100.0** | 4.7 | **passes at every d** |
| dna/codons1 (amino) | 4.6 | 3.6 | 2.4 | 6.5 | 4.4 | fails: at chance |
| dna/codons2 (amino) | 5.9 | 4.4 | 3.7 | 3.1 | 4.5 | fails: at chance |
| dna/kmers (amino) | 7.2 | 4.1 | 10.6 | 14.4 | 4.7 | fails |
| dna/bpe (amino) | 0.0 | 0.0 | 3.1 | 10.4 | 0.7 | fails |
| **text/words** (triple) | 31.9 | 98.4 | **100.0** | **100.0** | 2.1 | passes at every d |
| **text/words** (category) | 30.8 | 37.6 | **72.7** | **82.6** | 17.5 | passes at d ≥ 8 |
| text/bpe = words (category) | 28.3 | 35.5 | 74.3 | 82.1 | 17.5 | passes at d ≥ 8 |
| text/bpe_half (category) | 13.1 | 27.5 | 30.6 | 44.6 | 2.6 | passes only at d = 16 |

Spread over seeds is 0.0 wherever purity is 100, and under 11 points everywhere except
`text/words` category at d=2 (11.0) and `text/bpe` triple at d=2 (20.8): at d=2 the
seed matters, which is itself the dimension lesson.

### 1. The reading frame decides whether there is anything to learn

Frame 0: **100%** at d ≥ 8. Frames 1 and 2: **2.4–6.5%**, against a chance of 4.4%, at
every dimension — not weakly learned, *not learned at all*. The same bases, the same
labels, the same training; only the cut moved by one base. This is the cleanest result
of the stage and it is what Act 1 and Act 3's frame proof will show.

Overlapping 3-mers are the honest middle: 14.4% at d=16, above chance but failing the
gate. One occurrence in three is in frame, so a trace survives and is diluted by the
other two.

BPE over bases never beats chance in any useful sense: its merges know nothing about
the frame, and only **24 of its 204 tokens** are three bases long at all.

### 2. Dimension is a real constraint, not a display choice

20 amino acids in 2 dimensions: 47.7%. In 4: 96.4%. In 8: 100%. Twenty groups cannot be
mutually separated in a plane, and the measurement says so. Text categories behave the
same way, 30.8 → 82.6. Keeping all four d stops (PLAN.md §5.4) is justified: the slider
is a result, not an ornament.

Note the two levels of text structure. Triples (3 cues that co-occur constantly) are
learned at d=4; categories (18 cues, related more loosely) need d=8. The embedding
finds the tight structure first.

### 3. Skip-gram agrees with the co-occurrence SVD, once there is room

Procrustes similarity between the skip-gram table and `../attention`'s PPMI+SVD table on
`text/words`: **0.242 (d=2), 0.485 (d=4), 0.853 (d=8), 0.855 (d=16)**. At d ≥ 8 the two
arrangements are the same up to a rotation, as the theory says. This is the measured
form of the handoff in PLAN.md §3.4: the embedding a student trains here is the one the
attention explorer uses.

The SVD's own purity is not monotonic in d (category: 69.9, 100.0, 81.8, 49.2), so Act 3
should show the Procrustes number and both tables, and not claim the SVD is uniformly
better or worse.

## The one change made during the stage, and why

**BPE now merges inside words, never across them**, as a production tokenizer's
pre-tokenizer makes it. Unconstrained, on a stream where every word carries its leading
space, **1,656 of 2,000 merges spanned a word boundary** and **26 of the 98 words were
never rebuilt** — the merge budget went on joining the end of one word to the start of
the next. The change is not a tuning of the gate: `text/bpe` measures the same thing
either way. It was made so Act 1's Merge button shows what BPE is for.

With chunking, learning stops by itself at **333 merges** (no adjacent pair is left
inside any word), and at 333 merges BPE has rebuilt **every one of the 98 words**:
vocabulary 98, 7.82 tokens per sentence — *exactly* the word tokenization, token for
token. Run to exhaustion, BPE rediscovers the words. That is a result worth showing, and
`test_bpe_run_out_rebuilds_the_words` holds it.

The halfway list (166 merges) is a genuine subword tokenization: 131 tokens, 13.0 per
sentence, 17 whole words. It is kept as the case that shows subwords mid-flight.

## What ships, and what each tokenization is for

- **Embedding (Act 3) ships:** `dna/codons0` and `text/words`, at all four d stops, with
  d=2 shown as the cramped case it measurably is.
- **Cutting (Act 1) ships everything**: characters, BPE at any merge count, words,
  bases, codons in all three frames, overlapping 3-mers. Every one of them rebuilds its
  stream exactly (`round_trip` over every case, in the tests), which is the point of Act
  1 — they are all valid; they differ in cost and in what they leave learnable.
- Overlapping 3-mers are kept and **labelled as not a cut**: every base sits in 3 tokens,
  so the sequence carries the stream three times over. `is_partition` reports this and
  the view will say it.

## Honest caveats

- **100% is synthetic.** Codon purity is exactly 100% because synonymous codons here are
  perfectly interchangeable: the generator draws one uniformly from the amino acid's
  family. Real genomes have codon usage bias (PLAN.md §9 question 2), which would blur
  this. The tool should not imply real DNA is this clean.
- **The amino acid chain is an invention.** A first-order Markov chain with seeded
  Dirichlet rows (α = 0.3, seed 7), not a protein model. It exists so that each amino
  acid has a distinctive neighbourhood; `test_amino_acid_chain_has_structure` checks it
  is not flat, because an i.i.d. chain would leave nothing to learn.
- **text/bpe at full merges is text/words.** Its separate row in the table is a
  consistency check, not independent evidence.
- **Audio and image were not gated.** Their embeddings are a deterministic PCA of frame
  or patch features, with no training and no groups to recover, so there is nothing for
  this gate to decide. Their checks belong in Stage 1, against `../attention`'s X.

## Next

Stage 1: the snapshot. The display streams, every tokenization of each, the random and
trained tables at each d, the PPMI table, the step batch, and golden fixtures for the
browser's `model/` to be checked against.
