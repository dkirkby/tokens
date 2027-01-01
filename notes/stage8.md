# Stage 8 — changes after the instructor's review

31 December 2026. The instructor worked through `WALKTHROUGH.md` and wrote notes. The
changes come in four groups. Group 1 is fixes, a selection color, and explanations that
were missing; group 2 is readable sentences. Group 3 is three switches.
Group 4 follows changes made in `../attention`.

# Group 1

No pipeline or snapshot change.

## Fixed

- **The stream was not clickable.** PLAN §5.1 asks for it and a comment in `strip.ts`
  claimed it, but only the row of pieces had handlers. Now the characters, the cut marks,
  the waveform's frames and the image's patches all select. Where 3-mers overlap, a click
  means the one that *starts* there. Focus moves to the piece's button, so the arrow keys
  carry on from the click.
- **The selected patch was nearly invisible in the light theme:** a near-black outline on a
  dark sky. It now has its own white edge.
- **The walkthrough said "Click One-hot" and "Click The table"**, which are panel headings.
  A test now rejects any instruction to click a heading.
- **BPE was never spelled out** on the page. Its card now defines it.

## Selection is magenta

This reverses "selection is a neutral glow, never a hue" (PLAN §6). The selected token has
one color, `--select`, everywhere it appears, and nothing else uses it. `--glow` remains for
keyboard focus and for the selected *cut* on the cost plot, which is not a token.

Checked with the dataviz validator beside the two group hues, `--pairs all`, on both
surfaces in each theme:

| | light `#b81f94` | dark `#d93fb8` |
|---|---|---|
| worst CVD ΔE | 12.8 | 10.7 |
| worst normal-vision ΔE | 26.4 | 22.4 |

Everything passes except the orange's contrast in light mode, already noted in Stage 2.
Lighter dark-mode magentas (`#d946ef`, `#f07ae0`) fail against the blue. `../attention`
still uses the neutral glow.

## Why the d = 2 maps are curves

At the optimum of skip-gram with $k$ negatives, every token $c$ satisfies

$$\sum_o \left(P(o \mid c) + k P_n(o)\right) \sigma(v_c \cdot u_o) = 1,$$

because the output rows $u_o$ lie near a line that misses the origin. That is one condition
per token, so at $d = 2$ it leaves one degree of freedom.

- In the shipped tables the sum is 0.985 ± 0.022 (text) and 1.001 ± 0.009 (DNA).
- From a token's *direction* alone, using the average token's condition, it predicts the
  token's distance from the origin with correlation 0.997 (text) and 0.998 (DNA).
- A parabola explains 91% (words), 97% (BPE, halfway) and 92% (codons) of the spread across
  the map's long axis at $d = 2$. By $d = 4$ it is under 40%; in the random tables under 10%.
- Frame 2 has the curve (97%) and learned no amino acid, so the curve is not meaning.

**Not fully explained:** retraining with a free bias per token, which removes the condition,
mostly removes the curve for DNA (15–49%) but not for text (78–88%). Something else also
bends the text table. The page claims only what the condition accounts for.

The map measures the curve before mentioning it (`curveShare`, floor 0.8), so the note does
not appear for a random table or for frame 1.

## Why audio is described and image is not

Inherited from `../attention`, and now said on the page to be a choice. Measured on fresh
streams:

- Sliding a clip 1 ms takes the raw samples of a sounding frame to cosine −0.42 with
  themselves, and leaves the standardised descriptors at 1.00.
- But the descriptors are not simply better *here*. Every note starts on a frame boundary,
  so raw samples match an echo to its note 98% of the time, against 84% for the descriptors
  (22% chance). The page does not claim otherwise.
- For 8×8 patches, pixels and moments find a patch of the same kind about equally often
  (98% and 99%).

The two claims the page makes in words are held by `tests/test_stage8.py`.

## Procrustes

The card now says what it is and why a rotation is allowed, and shows the agreement without
one: 0.144 at $d = 8$, against 0.889 with. For scale, shuffling the tokens first gives 0.21
even after the best rotation; that number is not on the page yet.

# Group 2

## Sentences a person can read

The streams were drawn from the training corpus, which is bags of words: *rhythm tempo
measure of then near then*. Five of the six had no ambiguous word, although the summary line
promised one. They are now written by hand in `train.DISPLAY_TEXT`, from the same 98 words:

1. the soprano and tenor **record** a vinyl album (music)
2. the boxer saw the referee near the **ring** (sport)
3. the jeweler saw a very old diamond **ring** (money)
4. the tide was near the old sand **bar** (nature)
5. the umpire saw the **pitch** near the mound (sport)
6. the price **range** was very affordable (money)

- `tests/test_stage8.py` holds each to one ambiguous word, cues of one sense, and words in
  the vocabulary.
- *ring* is there twice on purpose. It is one id and one row, and its neighbours mix trees
  and boxing at 0.70 and below, where soprano's nearest is 0.999. The walkthrough ends its
  text step on this, because it is the reason for attention.
- Nothing was retrained: in the snapshot only the text streams, their ids, the summary and
  a new `corpus` block changed. The tables are identical.
- Act 1 now says where the sentences came from, that the 20,000 training sentences are
  different ones, and that order is ignored. It shows one of them, the first of similar
  length with an ambiguous word in it.

## Shading, in words that hold in both themes

"Darker is larger" was wrong in the dark theme, where larger values are lighter. The
heatmaps and the image patch now say that a cell which *stands out more* is larger.

## Tokens that have no score

Every text stream now has an ambiguous word in it, which exposed an old error. The
Neighbours panel scored any token with no group, or alone in its group, as "0% for this
token". Purity leaves such tokens out, so they have no score. That covers the ambiguous and
everyday words, and ATG, the first codon of every DNA stream and the only one for
methionine. The panel now says why each is not scored, and says of an ambiguous word that
its one row serves every sentence.

# Group 3

Three switches, each drawn in place so that it keeps the keyboard focus. None is in the URL.

## Best rotation

The browser finds the rotation itself (`turnOnto` in `model/pca.ts`), from the eigenvectors
the map already needs, and lands on numpy's Procrustes number to five decimals at every $d$.
Both tables are now drawn with their column means out, because that is what is compared, and
the selected token's row is marked in each. After the rotation the same blocks appear in the
same places, which the number alone never showed.

## Notes and echoes

`payload.events` lists what the generator put in each clip. Notes are lettered in the order
they are heard; an echo has its note's letter. They sit in two rows, because a frame can hold
one note and the echo of another (frame 10 of stream 1 does). Echoes that would fall after the
end of the clip are not there, and the page says so.

## Perfect seeing, with labels

- `display_image_sharp` runs the same seed with the noise off and the seeing at 0.5 pixels.
  The generator draws the same random numbers whatever their scale, so the objects are
  identical, which `publish` asserts.
- Half a pixel, not zero: a star sits where four pixels meet, so a perfect image gives each a
  quarter of its light, and a Gaussian of 0.5 does that to within 6%. At 0.3 more than half
  the light falls between the pixel centres the generator samples.
- A name moves to the top of its cell when the light is at the bottom, which in practice means
  cosmic rays. It hid one in stream 2.
- `../attention`'s faint target is labelled as the star or galaxy it is. Nothing is being
  classified here.

Act 3 said a patch "belongs to no category anyone wrote down". The labels make that false. The
real reason there is no purity is that nothing was trained, and it says that now. The
walkthrough uses the labels to show the untrained route working: in stream 2 the star's
nearest patch is the only other star (0.874), then a compact galaxy (0.742), then nothing
above 0.2.

# Group 4: in step with `../attention`

Four changes that follow that tool's own review (its `notes/stage9.md`).

- **One echo delay per clip.** `../attention` changed its generator and this copy had not
  followed: in stream 1 the echoes came 5, 6 and 7 frames after their notes. The copy is now at
  `86d9909`. Stream 1 keeps its onsets, and its five echoes all come 7 frames later. The audio
  projection was refitted and the clips republished; no other domain's data changed. The handoff
  test did not catch the drift, because it compares features of whatever clips the copy makes,
  so a new test compares the generators' code where `../attention` is checked out.
- The 98% and 84% echo-matching figures in Group 1 were measured on the old clips.
- **White is set by the brightest star or galaxy.** A cosmic ray set it in five of the six
  fields. In stream 2 the star in patch 11 now peaks at gray level 220, where it was 97.
  Display only: the features are unchanged.
- **Label notes and echoes** no longer moves when pressed: the two rows of letters keep
  their room when hidden.
- The *ring* step of the walkthrough links to `../attention` with *ring* as the target.

# Left open

- `../attention` marks its selection with the neutral glow, so the two tools differ, and that
  stays. Magenta was tested beside its role colors on 31 December 2026: it passes in light mode
  and fails in dark (ΔE 4.8 from K's teal for a deuteranope, 14.9 from Q's red in normal vision).
- The agreement card said its table "is the embedding" `../attention` uses. It is not: that tool
  fits its own by the same counting, at d = 16, and rescales the columns. Before the rescaling
  the two agree at 0.981 (Procrustes). The card and the walkthrough now say only how it is made.
- Text's d = 2 curve has a cause beyond the one the page gives (Group 1).
