# Stage 2 — the shell

30 December 2026. Tabs, the domain strip, the shared state and its hash, the two themes,
and the token strip with its four payload views. 32 vitest tests pass (14 new);
typecheck and build are clean; the built page is 17 KB of JS and 6 KB of CSS. Checked in
the browser, both themes, no console errors: text, DNA (codons and overlapping 3-mers),
audio and image; clicking a token and the arrow keys both move the selection and the
hash; a pasted hash opens its state.

No new dependency. The views are plain DOM, SVG and canvas. KaTeX, which Act 2's
equation will want, is still to be asked about.

## Palette validation (PLAN.md §6)

The dataviz validator was run with `--pairs all` — a map of tokens is a scatter, so
every pair is adjacent — on both surfaces in each theme (light `#fafcfe` / `#eff2f6`,
dark `#101419` / `#1a2026`), the same surfaces `../attention` uses.

| role | light | dark |
|---|---|---|
| group A | `#257de0` | `#338ced` |
| group B | `#f47230` | `#e76624` |
| X (inherited) | `#64748b` | `#94a3b8` |
| cut, selection | ink / neutral glow | ink / neutral glow |

- **Groups are two hues, not a ramp. This changes PLAN §6.** The plan asked for a
  categorical ramp for vocabulary groups. It cannot be had: at `--pairs all` the
  reference ramp's own first three slots are its documented cap, and the hues this tool
  may use are fewer still, since Q red, K teal and V amber are reserved for
  `../attention`'s roles. Measured, with the remaining hues:
  - four (blue, orange, magenta, green): CVD ΔE 3.6 and normal-vision ΔE 14.0 — two
    hard fails;
  - three (blue, orange, green): CVD ΔE 3.6, still a fail;
  - **two (blue, orange): CVD ΔE 26.6 light / 27.5 dark, normal-vision 35.2 / 33.3** —
    every check passes in both themes, on both surfaces.

  So a view may put at most two groups in color at once: the group being looked at, and
  the one group it is being compared with. Everything else is X slate. This is not only
  a constraint — DNA has 20 amino acids and no palette could ever have carried them, so
  the question "which codons are the *same* amino acid as this one?" had to be asked by
  selection rather than by hue regardless. Act 3 is designed to that.
- The one light-mode warning is orange at 2.56–2.8:1 on the surface, below 3:1, so the
  **relief rule** applies: every group mark also carries its own label (a word, a codon,
  an amino-acid letter). Colour is never the only signal.
- **A token boundary is an ink rule, not a hue**, and selection is the neutral glow, as
  in `../attention`. Neither needs a validator run; both were checked by eye in the two
  themes.

## What the strip does

One instance, mounted into whichever Act is showing, as `stream.ts` is in
`../attention`. The raw stream on top with the current cut marked on it, the pieces that
cut produces below.

- **Text and DNA** draw the characters and put the cut underneath as spans. Spans are
  packed into as few rows as don't overlap, so a partition needs one row and stride-1
  3-mers need exactly three. *That is the whole argument about overlapping k-mers, made
  by the layout rather than by a sentence* — and a test pins both numbers.
- **Audio** draws the waveform from the WAV that plays, with the frame boundaries over
  it; the clip or just the selected frame can be played. Nothing plays unless clicked.
- **Image** draws the 32×32 field on a canvas with the patch grid over it.
- The caption is computed: it says how many pieces, and whether they lay end to end or
  overlap.

The strip never shows a vector. The arrow under it ("the stream, cut into tokens") is
the question, and Act 2 answers it.

## Decisions

- **Default state is text, stream 1, the word cut** (`#act1/text/s1`). Everyone arrives
  believing they already know what a token of text is; Act 1's job is to unsettle that.
  Audio and image open on the cut `../attention` attends over (200 ms frames, 8×8
  patches), so the handoff is the first thing on screen, and a test holds that.
- **Changing the cut, the stream or the domain clears the selected token.** Token 5 of
  one cut is not token 5 of another; carrying the index across would quietly suggest it
  was. Changing Act keeps it, because the token is what the Acts share.
- **The hash names the cut only when it is not the domain's opening one**
  (`#act1/dna/s2/kmers/t5`, but `#act2/dna/s2/t5`), and a token is read against the cut
  it lands in, whichever order the parts come in — `t30` is a valid character and not a
  valid word.
- **The characters size themselves to the panel, not the window** (`cqw` container
  units). At viewport units a 78-base sequence overlapped itself in a narrow column.

## Next

Stage 3: Act 1. The tokenizer cards, the Merge button stepping the BPE list one merge at
a time, the frame and patch size controls, the trade-off plot of $n$ against $|V|$, and
the round-trip check.
