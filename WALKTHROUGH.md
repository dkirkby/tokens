# Tokens Explorer: a guided walkthrough

This walkthrough takes you through the [Tokens Explorer](https://dkirkby.github.io/tokens/)
one step at a time. It is written for a student working alone, before the lectures on
attention. Allow about forty minutes.

Everything that follows comes *before* the [Attention Explorer](https://dkirkby.github.io/attention/).
That tool starts with a sequence of vectors and asks how one token should read the
others. This one asks where that sequence of vectors came from in the first place —
and shows that there was never only one answer.

The explorer asks three questions, one per tab:

1. **Cutting the stream.** A stream of text, DNA, sound or pixels is continuous. Where
   do you cut it into pieces, and what does each choice cost?
2. **From token to vector.** A piece is still a piece. How does it become numbers that
   arithmetic can act on?
3. **What is learned.** Only a table of numbers is stored. Why do tokens that mean
   similar things end up near each other in it?

Each section builds on the one before. Every step has a link that opens the explorer in
exactly the state the step describes, so you can jump in anywhere.

> **About the numbers.** The explorer computes every number it shows, live, from the
> published snapshot. This guide quotes some of them so you can check that you are
> looking at the right thing. If a number on your screen differs from the one here,
> trust the screen.

---

## Before you start: the screen and the streams

Open the explorer: <https://dkirkby.github.io/tokens/#act1/text/s1>

The **top bar** has the three Act tabs, a link back to this walkthrough, and a
light/dark theme toggle. Below it, the **domain strip** has:

- the domain buttons (**Text**, **DNA**, **Audio**, **Image**);
- the stream stepper (‹ Stream 1 of 6 ›);
- a one-line summary: what the stream is, and what the current cut makes of it.

The **selected token is magenta** wherever it appears: in the stream, in the row of
pieces below it, in a table, on a map. Nothing else is. Click a piece, or click the
stream itself, to select another.

The domain, the stream, the cut and the selected token stay the same when you switch
tabs. The page address (the part after `#`) records them, so you can bookmark or share
any view. At the bottom of each Act, a sentence leads on to the next.

### Four streams, two routes

This is the one structural idea to carry through all three Acts.

| | **Text** | **DNA** | **Audio** | **Image** |
|---|---|---|---|---|
| The stream | a sentence | a coding sequence | a clip of notes with echoes | a field of sky |
| A token is | a word, a character, a BPE piece | a base, a codon, a k-mer | a frame of sound | a patch of pixels |
| Vocabulary? | **yes** — 98 words | **yes** — 64 codons | **no** | **no** |
| So a vector is | a row of a learned table | a row of a learned table | a projection of measurements | a projection of measurements |

**Text** and **DNA** are *discrete*. The same word, the same codon, comes back again
and again, so you can list every possible token once and learn a vector for each. That
list is the **vocabulary**, and the learned list of vectors is the **table**.

**Audio** and **Image** are *continuous*. No two 200-millisecond frames of sound and no
two patches of sky are ever quite the same piece, so a vocabulary is impossible — there
would be one entry per token and it would never be used twice. Instead each token is
*measured*, and the measurements are projected down.

Both routes end at the same place: an $n \times d$ array, one row of $d$ numbers per
token. That array is exactly what the Attention Explorer calls $X$.

---

## Act 1: cutting the stream

**The question:** every cut below rebuilds its stream exactly. So what makes one
better than another?

### Step 1: the cut you already believe in

<https://dkirkby.github.io/tokens/#act1/text/s1>

Stream 1 is eight words: *the soprano and tenor record a vinyl album*. The **Ways to cut
it** panel offers four cuts of that same stream. **Words** is selected: 8 tokens, from
a vocabulary of 98.

Under the token row, the pieces are laid end to end and compared with the original.
They match exactly. Keep checking that line as you change cuts — it is the claim that
all of these are *valid*, not just different.

Read the note below it too. The six sentences here were written for you to read, but the
20,000 that everything was trained on were not: a program threw them together from the same
98 words, and they look like *enterprise growth scale a by near there*. You expect the order
of words in a sentence to matter. Here it does not. Training sees only which words share a
sentence.

Each sentence has one **ambiguous word**, *record* in this one, with other words around it
that settle its meaning: *vinyl* and *album* make it the musical kind. Those cue words come
in four **sense categories**: music, sport, nature and money. Act 3 uses the categories to
check what was learned.

### Step 2: the same stream, forty-three tokens

<https://dkirkby.github.io/tokens/#act1/text/s1/chars>

Click **Characters**. The same sentence is now 43 tokens from a vocabulary of 27 (26
letters and a space, shown as `␣`). Nothing was lost — the reassembled line still
matches — but the trade has flipped: a tiny vocabulary bought a sequence more than five
times longer, and a word is now spread across many tokens.

Neither cut is wrong. They sit at opposite ends of one axis.

### Step 3: BPE walks between them

<https://dkirkby.github.io/tokens/#act1/text/s1/bpe_half>

**Byte-pair encoding** starts from characters and repeatedly merges the most frequent
adjacent pair. Press **Merge →** a few times and watch the pieces grow; the **‹** beside
it undoes one, and **Characters** and **All merges** jump to the ends.

Two things to notice.

- At **0 merges** the pieces are exactly the character cut. At **333 merges** — the
  last one — they are exactly the word cut. BPE is not a third thing: it is the dial
  between the two you already saw. (Here the merges run out at 333 because the corpus
  is small and every word becomes whole. On real text they are stopped long before
  that, which is why a real tokenizer's pieces look like fragments.)
- The vocabulary does **not** grow steadily. It peaks at **137 entries after 201
  merges**, then falls back to 98. The explorer says so beneath the curve. A merge adds
  a new piece, but it can also *retire* an old one: once `ing` is always swallowed into
  a longer piece, `ing` stops occurring and leaves the vocabulary.

### Step 4: what each cut costs

The third panel plots the trade directly, on logarithmic axes: tokens per stream
against vocabulary size. Characters sit at the top left (many tokens, tiny
vocabulary), words at the bottom right. Every BPE stop lies between them.

There is no best point on that curve. That is the lesson.

### Step 5: DNA, where the cut carries a meaning

<https://dkirkby.github.io/tokens/#act1/dna/s2>

Switch to **DNA**. The stream is a synthetic coding sequence: 78 bases, beginning with
the start codon `ATG` and ending with the stop codon `TGA`.

Work through the cuts:

| Cut | Tokens | Vocabulary | |
|---|---|---|---|
| **Bases** | 78 | 4 | the character cut of DNA |
| **Codons (frame 0)** | 26 | 64 | triples read from base 1 — the reading frame |
| **Codons (frame 1)** | 27 | 68 | the same bases read from base 2 |
| **Codons (frame 2)** | 27 | 67 | read from base 3 |
| **3-mers (overlapping)** | 76 | 64 | **not a cut** |
| **BPE** | 26 | 204 | merges that know nothing about frames |

Two of these deserve a pause.

**The three frames look identical on this screen.** Each cuts the same bases into
almost the same number of pieces, and each rebuilds the stream exactly. Act 1 cannot
tell them apart. Hold on to that — Act 3 settles it.

**3-mers are marked "not a partition."**
Open them: <https://dkirkby.github.io/tokens/#act1/dna/s2/kmers>. Every window of three
bases is a token, so each base appears in three different tokens and the stream is
carried three times over — 76 tokens for 78 bases. The token row shows the overlap, and
the reassembled line no longer matches. It is a useful representation; it is not a cut.

### Step 6: no vocabulary at all

<https://dkirkby.github.io/tokens/#act1/audio/s1>

In **Audio** the cuts are frame lengths: 100 ms (32 tokens), 200 ms (16), 400 ms (8).
Press **▶ Play clip**, then click a frame in the waveform and press **▶ Play selected
frame**.

Now press **Label notes and echoes**. Each letter is one note: filled where it starts, dashed
where its echo lands. Frame 10 holds two things at once, note F and the echo of note B. The
cut does not know that. It puts both in one token. Every echo in this clip comes seven frames
after its note, as if from one distant wall. Note F's would come after the clip ends.

In **Image** they are patch sizes: 4×4 pixels (64 tokens), 8×8 (16), 16×16 (4). Click a
patch in the image to select it. Then go to stream 2:

<https://dkirkby.github.io/tokens/#act1/image/s2/t11>

What is in patch 11? Decide, then press **Perfect seeing, with labels**. The same objects are
drawn with no noise and almost no blur, each with its name. Patch 11 is a star. Its neighbour
patch 10 looks much the same, and is a small galaxy. The air blurs every star in this field to
a width of 1.56 pixels, which is what makes the two hard to tell apart. The two cosmic rays
stay sharp in the real image, because they hit the camera itself. The tokens are always cut
from the real image, not this one.

Notice what the summary line does *not* say: there is no vocabulary size, because
there is no vocabulary. A frame of sound is not an entry in a list; it is a piece of
signal, and the next one is never the same. The cost panel changes with it — for these
domains the axis is what a token *covers*, in samples or pixels, because the number of
measurements per token is fixed no matter how long the token is.

> The 200 ms frame and the 8×8 patch are the cuts the Attention Explorer attends over.
> They are the same arithmetic, down to one float32 rounding step — a test in this
> repository checks it.

### What Act 1 established

- A tokenization is a *choice*, not a property of the data.
- Every partition here rebuilds its stream exactly, so validity does not separate them.
- What separates them is a trade: sequence length against vocabulary size.
- BPE is the dial between characters and words, not a third option.
- A continuous stream has no vocabulary to choose at all.

---

## Act 2: from token to vector

**The question:** a token is a piece of a stream. Arithmetic needs numbers. What is the
smallest honest way to get from one to the other?

The panels differ by route. With a vocabulary they read **Ids → One-hot → The table**;
without one, **Measurements → Distances → The projection**.

### Step 1: an id is a name, not a quantity

<https://dkirkby.github.io/tokens/#act2/text/s1/t2>

Click the second token, `␣soprano`. The Ids panel shows its position in the vocabulary:
**id 18 of 98**.

The temptation is to feed 18 into the arithmetic. Don't: id 18 is not twice id 9, and
id 19 is not "one more soprano." The number names a row; it does not measure anything.

But the panel also makes a point you might not expect. It *measures* how arbitrary the
order is, and the answer is: not very. Of the 71 adjacent id pairs in this vocabulary,
**48 share a sense category — 68%, against 25% by chance**. For DNA codons it is
**25 of 57, 44% against 6%**. The vocabulary was built by listing related words
together, so neighbouring ids often *are* related.

That does not rescue the id. Neighbouring ids being related is an accident of how the
list was written, and nothing downstream can rely on it. But the tool measures it
rather than telling you the order is meaningless, because it isn't.

### Step 2: one-hot, and the price of saying nothing

Look at the **One-hot** panel. The token becomes 98 numbers: a 1 in position 18 and 0 everywhere
else. This is the honest encoding — it asserts *nothing* about the token beyond which
one it is.

The middle panel measures what that costs. Take four tokens of this stream and compute
every distance between them:

**Every pair is exactly $\sqrt{2} = 1.4142$ apart. The spread is 0.**

`␣soprano` is exactly as far from `␣tenor` as it is from `␣the`. One-hot is not
*wrong*; it simply has no way to say that two tokens are alike. And it spends 98
numbers to say it.

### Step 3: the table is the same lookup, with something in it

Look at **The table** panel. The embedding table $E$ is $98 \times 8 = 784$ numbers, one row of
8 per vocabulary entry.

The panel shows the identity that connects the two views:

$$\text{one-hot}(i) \times E = E_i$$

Multiplying a one-hot row by the table adds up every row weighted by zero except one —
so the product *is* row $i$. The panel computes the difference between the matrix
product and the row, and reports it: **exactly 0**. A matrix multiply and a table
lookup are the same operation written two ways. (This matters later: in a real network
the lookup *is* a matrix multiply, so it trains like everything else.)

Now go back to the **One-hot** panel, where a second set of distances sits below the
first. The same four tokens, as rows of the table, are
**0.125 to 3.048 apart — a spread of 2.923**, where one-hot's spread was 0. Now `␣soprano`
is 0.252 from `␣tenor` and 2.898 from `␣the`. The table has room to say that some tokens are alike and others are not.

What it actually says is Act 3.

### Step 4: the other route

<https://dkirkby.github.io/tokens/#act2/image/s1/t6>

Switch to **Image**. There is no id and no one-hot, because there is no vocabulary. The
first panel shows the token's **measurements** — for an 8×8 patch, its 64 pixel values,
drawn as the patch itself.

The third panel projects those 64 numbers down to $d = 8$ with a matrix fitted once
over the corpus. The second panel asks the same question as before — how far apart are
a handful of these tokens? — and gets a *useful* answer immediately, with nothing
learned at all.

Notice that the two continuous streams are not measured in the same way. An image patch
uses its pixels directly. A frame of sound is *described* first, by its pitch, overtones,
loudness and brightness. Raw sound samples are numbers too, but slide the clip by a
thousandth of a second and nearly every one of them changes, while the description hardly
moves. A patch could have been described as well, by its total brightness, centre and
width. Someone chose, and neither choice is the only valid one.

That is the real difference between the routes. A vocabulary has to be **told** what
its tokens mean, by training. Measurements already carry it.

> In Audio at $d = 8$ the projection takes 8 descriptors to 8 numbers: a rotation that
> discards nothing. The panel says so rather than claiming a reduction.

### What Act 2 established

- An id names a row; it is not a quantity.
- One-hot is honest and useless: every pair of tokens is equally unlike, at $\sqrt{2}$.
- A table lookup *is* a one-hot matrix product — the difference is exactly 0.
- The table has the room one-hot lacks; what goes in it is learned.
- Without a vocabulary there is no table: measure, then project.

---

## Act 3: what the embedding learns

**The question:** the table is the only thing stored. Nothing ever told it what a token
means. So why do related tokens end up near each other?

### Step 1: a table you can edit

<https://dkirkby.github.io/tokens/#act3/dna/s2/t6>

DNA, stream 2, token 6: the codon `CGC`. The table is $64 \times 8 = 512$ numbers, and
the padlock line names its **provenance** — right now, *Pre-trained*. Everything below
is computed from the table on screen, so that line is how you know what you are looking
at.

### Step 2: the genetic code, which nobody mentioned

Look at **Neighbours**. The nearest codons to `CGC` by cosine similarity:

| | | |
|---|---|---|
| `AGA` | R | 0.996 |
| `AGG` | R | 0.995 |
| `CGG` | R | 0.994 |
| `CGT` | R | 0.993 |
| `CGA` | R | 0.992 |

Every one is arginine — and those are the five *other* codons that mean arginine. The
purity table reads **100.0%** against **4.7%** chance.

Nothing in training was told the genetic code. The model saw only which codons occur
near which in the corpus. Because synonymous codons are interchangeable in a coding
sequence, they keep the same company — and the table put them in the same place. That
is the whole mechanism, and it is the mechanism behind word embeddings too.

### Step 3: the map, and why it is only a map

The **map** panel places every codon in two dimensions. The magenta ring is `CGC`, blue is
its amino acid, and grey is everything else.

Read the caption: at $d = 8$ the projection keeps **44.1% of the variance**. More than
half of what distinguishes these codons is not on the screen. Tokens that look close on
the map may be far apart; the neighbours panel beside it uses all 8 dimensions, which
is why it can disagree with your eyes. At $d = 2$ the caption changes — there the two
numbers *are* the embedding, and the map is exact.

### Step 4: how much room does it need?

Use the **d** control: 2, 4, 8, 16.

| $d$ | Purity | Map keeps |
|---|---|---|
| 2 | 52.3% | 100% (exact) |
| 4 | 97.2% | 79.3% |
| 8 | 100.0% | 44.1% |
| 16 | 100.0% | 29.5% |

Two dimensions cannot hold 20 amino acids apart; four nearly can; eight is enough.
At $d = 2$ the codons are strung along a curve. That is not a mistake, and it is not the
genetic code either. Training adjusts each row until its scores against all possible
neighbours balance out to a fixed total. That is one condition; on two numbers it leaves a
single freedom, which is a curve. At $d = 4$ there is far more freedom and the curve is
gone. Audio and image have no such condition to meet, because nothing there is trained.

Notice the tension the table makes plain: the $d$ that embeds best is the $d$ you can
see least of.

### Step 5: start from nothing, take one step

Press **Load random (seed 12345)**. The provenance line changes, the map scatters, and
purity drops to **2.7% — below chance**. This is what a table that knows nothing looks
like, and the panel says so rather than dressing it up.

Now press **Step**. One full-batch gradient step on a fixed batch of 1024 (centre,
context) pairs, at the rate you choose. The loss falls — from 4.1317 to 4.1268 at
0.03 — the provenance records *"then 1 gradient step"*, and the map moves a little.

One step at a time, and no loss curve. The point is not to watch it train; it is to see
that the thing being changed is the table itself, and that a step is an *adjustment to
stored numbers*, not a new calculation.

Try the three rates. Press Step repeatedly and watch how far purity gets.

### Step 6: break it on purpose

With the pre-trained table loaded (**Load pre-trained**), find the editable row of
numbers under the heatmap — that is the selected codon's own row. Change one to
something large, say 9.5, and press Tab.

The provenance becomes *"Modified from Pre-trained (1 edit)"*, and the neighbours
change completely: `CGC`'s arginine companions are gone. You moved one token to a
different part of the space, and its company changed with it. **Restore** puts it back.

> **Restore** returns to whatever you last *loaded* — so after Load random, it gives you
> back the clean random table, not the trained one.

### Step 7: the reading frame, settled

Scroll to the card below the panels: **The reading frame**.

Act 1 could not tell the three frames apart. Here they are, with what each one's trained
table achieved at $d = 8$:

| | Purity | Chance |
|---|---|---|
| Codons (frame 0) | **100.0%** | 4.7% |
| Codons (frame 1) | 2.8% | 4.4% |
| Codons (frame 2) | 4.0% | 4.5% |

Frames 1 and 2 learned **nothing** — they sit at chance. Switch to
<https://dkirkby.github.io/tokens/#act3/dna/s1/codons1> and the panels agree: this *is*
the trained table, and the colours are still mixed.

Nothing is wrong with the training. Read out of frame, a triple straddles two codons
and is no longer a unit of meaning, so there is no structure in the stream for the
embedding to find. **The tokenization comes first, and no amount of training repairs a
bad one.** That is the single most important sentence in this tool.

### Step 8: text, where it works less cleanly

<https://dkirkby.github.io/tokens/#act3/text/s1/t2>

Back to `␣soprano`. Its six nearest words are `␣vocal`, `␣tenor`, `␣choir`,
`␣turntable`, `␣album`, `␣melody` — all music, all plausible.

But read the sentence under the list. Purity counts a token's nearest *group-size − 1*
neighbours, and soprano's sense category has 18 members, so the real score is over 17
neighbours, not 6. **71% for this token.** The ones that miss are named: `␣range`,
`␣valley`, `␣glacier`, `␣budget`, `␣peak`.

The headline figure for the whole table is **75.7% against 17.5% chance** — 58 points
above chance, from a model told nothing but which words keep company with which. That
is a real result, and it is not 100%. The tool reports both, because a tool that only
showed you the six good neighbours would be teaching you to trust the wrong thing.

Now try an ambiguous word. *Ring* ends both stream 2, *the boxer saw the referee near the
ring*, and stream 3, *the jeweler saw a very old diamond ring*:

<https://dkirkby.github.io/tokens/#act3/text/s2/t8>

<https://dkirkby.github.io/tokens/#act3/text/s3/t8>

You know at once which ring is which. The table does not: `␣ring` is id 5 in both, so it is
the same row, with the same neighbours, `␣oak`, `␣bark`, `␣pitch`, `␣punch`, `␣referee` and
`␣boxer`. Trees and boxing are mixed, and none is closer than **0.700**, where soprano's
nearest is at 0.999. One row has to serve every sense, so it settles between them. Letting
the rest of the sentence decide is what attention is for, and that is the next tool. Here it
is, reading *ring* in a sentence much like stream 3's:
<https://dkirkby.github.io/attention/#act1/text/e2/target9/attention>. Almost all the weight goes
to *jeweler* and *diamond*, and the sense is money.

### Step 9: two roads to the same place

Still on text, scroll to the card: **Two ways to the same place**.

The Attention Explorer does not use skip-gram. It builds its text vectors by counting
which words co-occur, taking PPMI, and running an SVD — straight linear algebra, no
gradient descent. Skip-gram with negative sampling is known to factorize a shifted
version of that same matrix, so the two should land in the same place *up to a
rotation*.

Why allow a rotation? Because the axes of an embedding mean nothing. Turn a whole table and
every distance and angle between its tokens stays the same, so two tables can hold the same
arrangement and still look nothing alike. **Procrustes similarity** turns one table (or
mirrors it) to match the other as well as it can, and only then compares them: the average
cosine between the two rows of each token.

Try it. The two tables start out looking unrelated, and score **0.144** at $d = 8$. Press
**Best rotation** and the skip-gram table is redrawn to match: the same blocks appear in the
same places, and the score is **0.889**. No token has moved relative to any other. Press
**As trained** to turn it back. They agree, as the theory says they should once there is room to.

The Attention Explorer attends over a table made the second way, by counting, with 16
numbers for each word.

### Step 10: the route with nothing to learn

<https://dkirkby.github.io/tokens/#act3/image/s2/t11>

In Image, Act 3 has almost nothing in it. There is no table to load, edit or step. A
patch has no id and no row of its own: it is projected, the same way every time, by a
matrix fitted before any of these streams existed. Gradient descent never saw this
domain.

There is no purity figure either, and the panel explains why. Purity asks whether training
found groups it was never told about, and here nothing was trained.

But the neighbours are worth reading. This is patch 11 again, the star. Press **Perfect
seeing, with labels** and check who is near it. The nearest is patch 14, at **0.874**, which
is the only other star. Then comes patch 10, at **0.742**, the small galaxy that looked like
one. Nothing else is above 0.2. No one told the projection what a star is. Patches that look
alike have similar pixels, so they get similar vectors.

Which is the difference the two routes really make. A vocabulary has to be *told* what
its tokens mean. Measurements already carry it — and the map beside this panel needs no
learning to be worth looking at.

### What Act 3 established

- Only the table is stored. Everything else is recomputed per input.
- The table learns structure nobody supplied — the genetic code, word senses — from
  co-occurrence alone.
- A bad tokenization cannot be fixed downstream (frames 1 and 2).
- More dimensions means more room, and less of it visible.
- Skip-gram and PPMI+SVD reach the same embedding up to a rotation.

---

## Putting it together

```mermaid
flowchart LR
  S["stream<br/>(text, DNA, sound, pixels)"] --> C{"a cut<br/>(Act 1)"}
  C -->|"discrete"| ID["token → id"]
  C -->|"continuous"| M["token → measurements"]
  ID --> OH["one-hot<br/>(every pair √2 apart)"]
  OH -->|"× E"| X["X: n × d<br/>one row per token"]
  ID -->|"look up row i"| X
  M -->|"× projection"| X
  X --> A["the attention explorer<br/>starts here"]
```

| Concept | Where you saw it |
|---|---|
| A tokenization is a choice, not a property | Act 1, four cuts of one sentence |
| Every cut rebuilds the stream exactly | Act 1, the reassembled line |
| Length against vocabulary size | Act 1, the cost panel |
| BPE is the dial between characters and words | Act 1, the Merge button |
| A vocabulary can shrink as merges grow | Act 1, the peak at 137 |
| Overlapping windows are not a partition | Act 1, DNA 3-mers |
| An id names a row, it does not measure | Act 2, the Ids panel |
| One-hot: honest, and says nothing | Act 2, every distance $\sqrt{2}$ |
| A lookup is a matrix product | Act 2, difference exactly 0 |
| Measurements need no vocabulary | Act 2, the image patch |
| Company kept becomes position held | Act 3, `CGC`'s neighbours |
| A projection hides most of what it shows | Act 3, 44.1% of the variance |
| Only the table is stored | Act 3, provenance and Step |
| The cut comes first | Act 3, the reading-frame card |
| One row serves every sense of a word | Act 3, `ring` in streams 2 and 3 |
| Measurements put like with like, untrained | Act 3, the two stars |
| Two routes, one embedding | Act 3, Procrustes 0.889 |

### Questions to take away

1. BPE's vocabulary peaked at 137 and then *fell* to 98. Explain in one sentence how
   adding a merge can remove an entry from the vocabulary.
2. In Act 2 every one-hot pair was $\sqrt{2}$ apart, whatever the vocabulary. Show why
   that distance does not depend on $|V|$.
3. DNA frame 1 learned nothing, and it was given exactly the same bases as frame 0.
   What *is* different about the stream it sees? Could a larger $d$, or more training,
   fix it?
4. The text embedding scored 75.7%, not 100%. Look at the words that miss — `␣range`,
   `␣peak`, `␣scale`. What do they have in common, and does the corpus contain enough
   information to place them correctly?
5. Audio and image never needed a table. What would go wrong if you tried to build a
   vocabulary of 200 ms frames of sound anyway?

### Not covered here

Every token here is still independent: it has a vector, and it knows nothing about any
other token in the sequence. Giving them context is the Attention Explorer's job, and
it is the next thing in the course.

Also left out: subword tokenizers at realistic scale (byte-level BPE, WordPiece,
SentencePiece), the unknown-token and out-of-vocabulary problem, how embeddings are
trained jointly with a downstream task rather than on their own, and **position** —
nothing in this tool or the next one knows what order its tokens came in until position
encodings are added.
