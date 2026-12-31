# Stage 7 — the walkthrough

`WALKTHROUGH.md`, a guided tour of the three Acts for a student working alone, in the
shape of `../attention/WALKTHROUGH.md`. About forty minutes of reading and clicking.

## The spine

The guide is built around the one structural idea the tool exists to teach, and states
it before Act 1 rather than letting it emerge:

> **Text** and **DNA** are discrete and have a vocabulary, so a token's vector is a row
> of a learned table. **Audio** and **Image** are continuous and cannot have one, so a
> token's vector is a projection of its measurements. Both routes end at the same
> $n \times d$ array — the one the attention explorer calls $X$.

Every Act then has a step on each route, and Act 3 closes by saying what the difference
between them actually is: a vocabulary has to be *told* what its tokens mean;
measurements already carry it.

The guide's own centre of gravity is the reading-frame card. "The tokenization comes
first, and no amount of training repairs a bad one" is the sentence the tool exists for,
and the three Acts are arranged to earn it: Act 1 shows that the three frames are
indistinguishable, Act 3 shows that two of them learn nothing.

## The numbers are tested

New here, and worth keeping in the siblings. `frontend/tests/walkthrough.test.ts` reads
`WALKTHROUGH.md` and checks:

- every `dkirkby.github.io/tokens/#…` link round-trips through `parseHash`/`formatHash`,
  so a renamed cut, a shortened stream or an out-of-range token fails the build;
- the token counts and vocabulary sizes in its tables (15 of them);
- the BPE curve's ends and its peak (137 at 201 merges);
- Act 2's distances — one-hot at $\sqrt{2}$ with spread 0, the table at 0.163–3.051,
  and the lookup difference of exactly 0;
- Act 3's purity and map-variance figures at every $d$ it tabulates, both chance rates,
  and Procrustes 0.889;
- the neighbourhoods it prints verbatim: `CGC`'s five arginine companions in order with
  their similarities, soprano's six, and the five that miss over the 17 purity counts;
- the reading-frame figures, including that frames 1 and 2 stay *below* chance;
- the id-order figures, both halves;
- that every control it tells the reader to press is named by its visible label.

The motivation was Stage 6, where the QA checklist I wrote quoted
`#act3/image/s4/patches16/t7` — the seventh of four patches. An out-of-range token is
dropped in silence, so the link looked fine and pointed somewhere else. A guide that
quotes state has exactly the problem a view that quotes a number has, and the fix is the
same: compute it, or test it.

## What writing it found

- **The undo control has no visible label.** The draft told the reader to press
  **Undo one merge**; that string is only the button's `aria-label`, and what is on
  screen is `‹`. The guide now says `‹`, and the test enforces that every named control
  is one a student can see.
- **Two vacuous checks of my own.** Comparing `.tok` elements across cuts returned two
  empty arrays and compared equal — a passing check of nothing. The real selector is
  `.piece`, and with it the claim holds: at 333 merges BPE's pieces are identical to the
  word cut, at 0 merges identical to the character cut.
- **k-mers had no link.** The most surprising row of the DNA table was the only one the
  reader could not open. It now has one, and the guide says what they will see there:
  76 tokens for 78 bases, and a reassembled line that no longer matches.

## Not fixed, and why

`text/words` ships a second group, `triple` — the six ambiguous words with the cue words
of each sense — which reaches **100% purity at $d \ge 4$** against 2.1% chance, a
cleaner result than the 75.7% the guide quotes for `category`. The UI shows only the
first group, so the guide does not mention it: quoting a number a student cannot see
would break the rule the whole tool is built on. A group selector in Act 3 would surface
it, and that is a change to propose, not to smuggle into a walkthrough.

## Checks

102 vitest (9 new), 51 pytest, typecheck, build and `verify` pass. Every link and every
quoted figure was also checked in the running app, not only in the test.
