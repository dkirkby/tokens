# Stage 3 — Act 1, cutting the stream

30 December 2026. The cut cards, the Merge button, the trade-off plot and the round-trip
check. 49 vitest tests pass (17 new) and 43 pytest tests (4 new); typecheck and build are
clean, 28 KB of JS. Checked in the browser in both themes across all four domains, no
console errors.

## The pipeline grew a curve

Act 1's Merge button steps the merge list one merge at a time, and the two numbers it
moves — how long the sequence is, how big the vocabulary is — have to be the **corpus's**
numbers, not the six display streams'. They cannot be computed in the browser, which has
no corpus. So `publish` now ships, per discrete domain:

- `bpe_curve`: `{k, vocab, tokens}` for every merge count, 334 points for text and 201
  for DNA. Cheap to compute — over unique chunks with counts, 98 words or 400 sequences,
  not 20000 sentences.
- `corpus_tokens` per cut: the mean pieces per stream over the corpus.

The curve's ends are not new cuts: `bpe_curve[0]` **is** the character cut (27, 42.83)
and `bpe_curve[333]` **is** the word cut (98, 7.82), to the digit. The plot draws the
curve as a line with the fixed cuts as points on it, so what a student sees is that
characters and words are the two ends of one axis rather than two separate ideas.

**The vocabulary rises and then falls.** On text it peaks at 137 after 201 merges and
ends at 98: a piece that always ends up inside a longer one stops occurring at all. That
was not designed, it was measured; the plot says it, and `test_the_text_vocabulary_peaks_and_falls`
holds it. On DNA the curve is monotone, so the sentence is suppressed there — one test
in each language pins which domain may make the claim.

## The cost axis is not the same quantity for every domain

PLAN §5.2 asked for "n against |V|". Continuous domains have no |V|, and the first
version plotted numbers-per-token instead — which for audio is **8 whatever the frame
length is**, so the plot was a flat line carrying no information.

What a window cut costs is what one token has to *cover*: samples of sound, pixels of
sky. With that axis audio spans 800 → 3200 and the plot is a clean inverse line, and the
note says the thing worth saying — every window becomes the same 8 descriptors however
long it is, so a longer one is not free, it throws more away. The card gives both:
"3200 samples each → 8 numbers".

## Decisions

- **The merge count lives in the store, not in Act 1.** Three views read it — the shell's
  summary, the strip, Act 1 — and they have to agree. It stays out of the hash, as
  `../attention` keeps its drag out: it is a thing you do, not a place you are. Switching
  domain resets it, because 166 merges of text is not 166 merges of DNA.
- **It is Act 1's affordance only.** Acts 2 and 3 read a vocabulary and a trained table,
  which exist only at the stop the snapshot ships, so they describe that stop however far
  the counter was wound. The strip takes a cut source per Act, and only Act 1 registers
  one.
- **A cut the snapshot marks `same_as` is not offered as a choice.** Text ships BPE at two
  stops and merged to exhaustion BPE *is* the word cut; two cards showing identical
  numbers would imply two different things. The card for the live cut is titled with the
  count it is actually at ("BPE, after 166 of 333 merges"), and its note is computed, so
  at 0 it says this is exactly the character cut and at 333 that it has become the word
  cut.

## Three bugs the browser caught, which the tests now hold

1. **The image round trip counted sides, not areas**: four 16×16 patches were reported as
   covering 64 pixels. A window's `size` is a side for image and a sample count for
   audio. It now checks the total against the whole stream and says "this is a bug" if it
   ever fails.
2. **DNA's BPE card vanished.** The filter that hides text's duplicate BPE entry was
   written on the name rather than on `same_as`, and DNA's only BPE cut is called `bpe`.
3. **"4 patchs."** Plurals were an appended "s".

A fourth was a bad test of mine, not bad data: it assumed display streams match the
corpus. DNA's are deliberately a tenth as long (Stage 1). The test now asserts what is
true — text's agree closely, DNA's differ by one factor that is the same for every cut of
the domain, which is what would break if a cut measured the wrong streams.

## Next

Stage 4: Act 2. Ids, one-hot and its equidistance, the lookup as a matrix product, and
the features-to-projection variant for the continuous domains. KaTeX, for the equation,
is the first dependency to ask about.
