# Stage 5 — Act 3: what the embedding learns

What the Act had to show: that only the table is stored, that nothing in training was
told the groups, and that the groups come back anyway. Four panels — the stream, the
table, the map, the neighbours — plus a card per domain that has a second claim to make.

## The one pipeline change: `publish` was not reproducible

Re-running `uv run tokens publish` with no change to any code rewrote almost every
number in the snapshot. The differences were small — the largest was 3.3e-5, on
`text/words` at d = 16 — and every purity figure was identical to the last digit, so
nothing scientific moved. But a republish that rewrites thousands of numbers hides the
real change among the noise, and `verify` cannot then tell drift from arithmetic.

The cause is not seeding. `torch.random.fork_rng` was already giving identical random
draws; torch splits a reduction across threads and sums the partial results in whatever
order they finish, so the same inputs give sums that differ in the last bits. These
tensors are at most 204 × 16 — far too small for eight threads to help — so
`train.py` now pins `torch.set_num_threads(1)`.

Two consecutive publishes are now byte-identical. It is also faster: 88 s against 103 s
wall clock for the whole run, and 7.5 s against 9.4 s for one case. After the change
every purity value was unchanged to the last digit, and Procrustes moved only in the
sixth decimal (0.274232 → 0.274233).

## The map

`embed.map2` and `model/pca.ts` are the same calculation twice: centre, the two leading
eigenvectors of the covariance, project. The browser re-fits on whatever table is
loaded, so the map moves when the student edits a cell or takes a step, which is the
point of the panel; the golden carries the shipped table's `map` so the two
implementations are checked against each other. `pca.ts` uses Jacobi rotations (80
sweeps) rather than importing anything, and both ends use scikit-learn's sign
convention, so the pictures match rather than mirroring.

The variance kept is stated on screen, because it is the honest caveat: text at d = 8
keeps 35.9%, DNA 44.1%, image at d = 8 keeps 66.4%. Tokens that look close on the map
may not be; the neighbours panel beside it uses all d dimensions, and says so. Where
d = 2 the projection is exact and the panel says that instead.

## Two panels, one neighbourhood

The first browser pass caught the map and the neighbours disagreeing: the map named an
intruder while the panel said every neighbour shared the group. They had computed
neighbourhoods at different k. A single `scene()` now computes the table, the groups,
the selection and the neighbourhood once per render and hands it to both.

Fixing that exposed a worse problem. Purity counts a token's nearest *group-size − 1*
neighbours; the list shows at most six. Saying "all 6 share it — a perfect score"
when purity counts 17 was simply wrong. The panel now states both numbers and scores
the full neighbourhood: on `text/words`, ␣soprano gets 71%, not 100%, and the five that
miss are named.

## "Has this table learned anything?" needs measuring, not guessing

The map's closing sentence suggests what to try next, so it has to know what is loaded.
The first test — within a point of chance — failed on text, where a *random* table
scores 18.9% against 17.5% chance by luck alone.

A share of what training reaches fails too, and for a more interesting reason: in DNA
frames 1 and 2 the trained table has learned nothing either (2.8% and 4.0% against
~4.5% chance), which is the whole lesson of the frame card. There the gap is zero or
negative and any share of it is met by noise.

`hasLearned` therefore requires both: more than 5 points over chance, *and* more than a
sixth of whatever distance training managed to cover. A test runs it over every cut, at
every d, on every random table.

The copy has three branches as a result, and the third matters most: on frame 1 the
loaded table *is* the trained one and still has not found the amino acids, so the panel
says that rather than telling the student to load a table they already have.

## `*emphasis*` was reaching the student as asterisks

Nothing here renders markdown, and three sentences written with asterisks — one each in
Acts 1, 2 and 3 — were showing them. `view/dom.ts` gained `em()`, which splits a
sentence on `*…*` into nodes. It is styled as weight, not italics, to match the
siblings.

## Numbers this Act puts on screen

| | |
|---|---|
| text/words purity at d = 8 | 75.7% against 17.5% chance; random 18.9% |
| dna/codons at d = 8 | 100.0% against 4.7% chance; random 2.7% |
| dna frames 1 and 2 at d = 8 | 2.8% and 4.0% — at chance, trained or not |
| Procrustes, skip-gram against PPMI+SVD, text at d = 8 | 0.889 |
| one step at 0.03, dna/codons from random | loss 4.1317 → 4.1268 |

## Deviations from the plan

- **The map colours two groups, not all of them.** PLAN §5.4 wanted every token coloured
  by its group. Stage 2 settled that the palette carries two hues; 20 amino acids would
  need 20. The map therefore answers "which tokens share *this* one's group?" by
  selection: the selected token's group in blue, the nearest group that is not in
  orange, everything else neutral, each named in the legend.
- **`Restore` returns to what was loaded**, not to the pre-trained table — so after
  Load random, Restore gives back the clean random table. This follows `../attention`.
- **One-hot is listed at chance rather than measured.** With every pair equidistant,
  which neighbours come back is decided by how ties break, which would measure the
  vocabulary's id order and not the embedding. The panel says so.

## Checks

`publish` twice → byte-identical. `verify` → snapshot verified. 51 pytest, 92 vitest,
typecheck clean, build clean. Browser pass over all four domains, both themes, every
cut including those with no table, every d stop, and Load pre-trained / Load random /
Step / edit / Restore; no console errors from the page.
