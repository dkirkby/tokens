# Stage 8 — changes after the instructor's review

31 December 2026. The instructor worked through `WALKTHROUGH.md` and wrote notes. This is
the first of three groups of changes: fixes, a selection color, and explanations that were
missing. No pipeline or snapshot change; 108 vitest (6 new) and 54 pytest (3 new) pass.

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

## Still to do

- **Group 2:** readable display sentences from the same 98 words. Five of the six text
  streams contain no ambiguous word, although the summary line promises them.
- **Group 3:** toggles for the best rotation, for note and echo labels, and for the sky with
  perfect seeing. The last makes "a patch belongs to no category anyone wrote down" false.
- **"Darker is larger" is wrong in the dark theme**, where larger values are lighter. It is
  said under every heatmap and under the image patch.
