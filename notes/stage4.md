# Stage 4 — Act 2: from a token to a vector

What PLAN §5.3 asked for: ids, one-hot and its equidistance, the lookup, and the
features-to-projection variant for the continuous domains. All four are built, and no
pipeline change was needed — Stage 1 had already shipped the tables, the PCAs and the
features, so this stage is `model/act2.ts`, `view/act2.ts`, and nothing in Python.

The snapshot is byte-identical to Stage 3's; `uv run tokens verify` still passes and the
43 pipeline tests are untouched.

## The one dependency

**katex 0.19.1**, the same exact pin as `../attention`, approved by the user before it
was added and installed from the local npm cache with `--offline --legacy-peer-deps` —
nothing was downloaded. It costs 275 kB of JS and 34 kB of CSS: the build went from
28.07 kB / 7.57 kB to 302.97 kB / 41.48 kB, plus the woff2 faces, which are fetched only
for the faces an equation actually uses. Two equations use it, one per route:
$x = \mathrm{onehot}(i)\,E$ and $x = \frac{f-\mu}{\sigma}W$.

## Two routes, named as such

Act 2's three panels are not the same three for every domain, because the two routes do
not have the same steps. The panel headings are set from the cut's kind:

| | discrete (text, DNA) | continuous (audio, image) |
|---|---|---|
| panel 2 | **Ids** | **Measurements** |
| panel 3 | **One-hot** | **Distances** |
| panel 4 | **The table** | **The projection** |

The pairing is deliberate: panel 3 asks the same question of both routes — *how far
apart are a handful of these tokens?* — and gets opposite answers. That contrast is the
Act, so it is computed in the browser rather than asserted.

## What the browser measures

- **Equidistance.** Four tokens of the current stream, their one-hot rows, the twelve
  ordered distances between them, and the spread of those twelve. It is 0, and every
  distance is √2 = 1.414. The panel prints the spread and calls a non-zero one a bug.
- **The same four, as rows of the trained table.** On text/words, stream 1: closest pair
  0.163, furthest 3.051, spread 2.889 against one-hot's 0.000. *That spread is the whole
  of what the table adds* — and it is a measured number, not a slogan.
- **The lookup both ways.** `onehot(i)·E` as an actual matrix product, against row *i*
  of E. `maxDiff` is exactly 0 — not nearly — for every row of every trained table at
  every d; the test asserts `toBe(0)`, so a drift would fail rather than round away.
- **Window distances.** The same four-token matrix on projected window vectors: audio
  frames at 200 ms span 3.904 to 6.109, image 4×4 patches 0.791 to 4.216. Near means
  something before anything has been learned, which one-hot can never say.

## Two findings worth keeping

**Id order is not arbitrary, and pretending otherwise would have been a lie.** The plan's
line was *nothing about id 17 is bigger than id 4*. True — but these vocabularies were
built in an order, and the order is informative: two text words with neighbouring ids
share a sense category **68%** of the time against **25%** for a random order, and two
codons share an amino acid **44%** against **6%**, because the alphabetical codon order
partly tracks the degenerate third base. So the panel measures it and says both halves:
the order does carry something, *and the network never sees it* — which is exactly what
the one-hot panel then shows. Both discrete domains are pinned by a test that the
measured rate beats chance.

**At d = 8 the audio projection discards nothing, and the copy had to stop claiming it
did.** An audio frame carries eight descriptors, so 8 → 8 is a rotation and rescaling,
not a reduction; the first draft read "a 1× reduction", which is not a thing. The panel
now branches on whether `n_features > d` and says, for audio, that nothing is thrown away
at this d and a smaller d would discard as well as rewrite. Image (64 → 8) takes the
other branch and reports an 8-fold reduction.

## Decisions

- **d is fixed at 8 and named on screen.** The d control is Act 3's (PLAN §5.4) and
  giving Act 2 a second one would make the Acts argue. Eight is the largest stop every
  domain has — audio's windows carry eight measurements, so no 16-dimensional projection
  of them exists — and `pickD` falls back to the largest available stop rather than
  hard-coding it. A test asserts 8 is present for every trained table and every PCA.
- **A cut with no trained table still gets two thirds of the Act.** `text/chars`,
  `dna/bases`, `dna/kmers` and `dna/bpe` have ids and one-hot rows like any other cut;
  only the last step needs something learned. So those panels render normally and the
  table panel names the cuts of that domain that do ship one, with a button for each.
  The alternative — rewriting the student's cut on the way into Act 2 — would have
  undone an Act 1 choice silently.
- **The table is drawn in full, scrolled, with the row ruled.** 98 rows for text, 64 for
  DNA, at 5 px each, with the picked row brought to the middle of the box instantly. The
  picture to land is *the whole table, and your token is one row of it*, which a window
  onto a few rows would not give. Magnitude is X slate opacity and negatives are hatched,
  per PLAN §6 — no second hue, and the caption says which is which.

## What looking at it caught

- The distance tables clipped their last column in a narrow panel. Five tokens do not
  fit; four do, and twelve ordered pairs still make the point. `SAMPLE = 4`.
- `scrollIntoView` did nothing on the first render, because `mountAct2` runs before
  `main.ts` puts the shell in the document. Both scrollers now set `scrollTop` in a
  microtask, and the vocabulary box is positioned so `offsetTop` means what it should.
- The value label under a negative bar sat on the dimension number. The bar plot now has
  a dedicated value row above a dedicated tick row, and labels are clamped to it.
- `fmt(-0.0004)` printed **−0.00**, claiming a sign a rounded zero does not have. Fixed
  in `view/dom.ts`, so Act 1 gets it too.
- "No table was trained for bpe" — `title.toLowerCase()` flattens an acronym. The title
  is now used as it is.
- "share a amino acid"; a computed noun needs a computed article.
- Image patches were being listed as sixteen named "pixel r,c" bars. They *are* the
  pixels, so they are drawn as the patch — with a line saying that darker is a larger
  value, since the sky field draws bright pixels bright and this draws them dark.
- Act 2's bridge into Act 3 said "the table is the only thing here that is learned",
  which is false on audio and image, where nothing is learned at all. `Frame.next` now
  takes a per-domain sentence, and those two domains get their own.

## Checks

`uv run tokens verify` → snapshot verified · `uv run pytest -q` → 43 passed ·
`npx vitest run` → **68 passed** (19 new in `tests/act2.test.ts`) · `npm run typecheck`
clean · `npm run build` clean. Every domain, every cut (16 of them), both themes,
checked in the browser with no console errors.

**Next** — Stage 5: Act 3. The editable table with provenance and Step, the map,
neighbours and purity, the agreement card against the PPMI+SVD table, and the DNA frame
proof. That is where the d control belongs.
