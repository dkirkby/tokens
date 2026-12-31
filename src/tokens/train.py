"""Stage 1: the tables the snapshot ships (PLAN.md section 3.1).

For every discrete case that Act 3 shows, train skip-gram once per embedding
dimension at the shipped seed, and keep three tables beside it: the **random**
table a student loads to start from, the **PPMI + SVD** table ../attention
builds its text X with, and the **step batch** the browser takes one gradient
step on.

Stage 0 decided which cases are worth showing; this module does not re-judge
them, it only trains what ships.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# One thread, so that `publish` is reproducible.
#
# Seeding alone does not make it so: torch splits a reduction across threads
# and sums the parts in whatever order they finish, so two runs of the same
# seeded training differ in the last digit or two of float32 (measured at
# 3.3e-5, notes/stage5.md). Every purity number came out identical, so nothing
# about the science moved -- but a republish rewrote the whole snapshot, which
# hides a real change among thousands of fake ones. These tensors are at most
# 204 by 16, far too small for threading to pay: one thread is both exactly
# reproducible and, measured, faster.
torch.set_num_threads(1)

from . import corpus as corpus_mod
from .embed import PCA, SkipGramConfig, pairs, ppmi_svd, procrustes_similarity, purity, random_table, train_skipgram
from .streams import astro as astro_mod
from .streams import echoes as echoes_mod
from .tokenizers import windows

D_STOPS = (2, 4, 8, 16)
TRAIN_SEED = 0  # the seed the shipped tables are trained at
RANDOM_SEED = 12345  # the seed behind "Load random", as ../attention names its own
STEP_PAIRS = 1024
STEP_NEGATIVES = 5
STEP_SEED = 77
LEARNING_RATES = (0.01, 0.03, 0.1)

# Which cases get an embedding. Act 3 needs the two that passed Stage 0, the two
# frames that failed (the proof), and one partial-BPE case to show subwords.
EMBEDDED = ("text/words", "text/bpe_half", "dna/codons0", "dna/codons1", "dna/codons2")

# Display streams: fewer and shorter than the training corpus, so a strip fits a screen.
DISPLAY_STREAMS = 6

# The text on screen is written by hand, not drawn from the corpus. The corpus is
# bags of words, so its sentences read as word salad and invite a student to look
# for an order that is not there. These use only its 98 words, and each has one
# ambiguous word beside cues that settle its sense. *ring* appears twice, in two
# senses: one row of the table, whichever sentence it is in.
DISPLAY_TEXT = (
    "the soprano and tenor record a vinyl album",
    "the boxer saw the referee near the ring",
    "the jeweler saw a very old diamond ring",
    "the tide was near the old sand bar",
    "the umpire saw the pitch near the mound",
    "the price range was very affordable",
)
DISPLAY_SEED = 4
DNA_DISPLAY_CODONS = 24


@dataclass
class Tables:
    trained: dict[int, np.ndarray]  # d -> [V, d] the input table
    output: dict[int, np.ndarray]  # d -> [V, d] the output table, needed to take a step
    random: dict[int, np.ndarray]
    ppmi: dict[int, np.ndarray] | None
    procrustes: dict[int, float] | None
    purity: dict[str, dict[int, float]]  # group -> d -> purity of the trained table
    losses: dict[int, list[float]]


def train_case(key: str, d_stops: tuple[int, ...] = D_STOPS) -> Tables:
    case = corpus_mod.case(key)
    V = case.tokenization.vocab_size
    c, o = pairs(case.seqs, case.window)
    trained, output, rand, ppmi, proc, losses = {}, {}, {}, {}, {}, {}
    pur: dict[str, dict[int, float]] = {g: {} for g in case.labels}
    for d in d_stops:
        res = train_skipgram(c, o, V, SkipGramConfig(d=d), seed=TRAIN_SEED)
        trained[d], output[d], losses[d] = res.table, res.output, res.losses
        rand[d] = random_table(V, d, seed=RANDOM_SEED)
        for g, labels in case.labels.items():
            pur[g][d] = 100 * purity(res.table, labels)[0]
        if case.compare_ppmi:
            ppmi[d] = ppmi_svd(case.seqs, V, d)
            proc[d] = procrustes_similarity(res.table, ppmi[d])
    return Tables(
        trained=trained,
        output=output,
        random=rand,
        ppmi=ppmi or None,
        procrustes=proc or None,
        purity=pur,
        losses=losses,
    )


def step_batch(key: str) -> dict[str, np.ndarray]:
    """A fixed batch of (center, context, negatives): what one Step in the browser uses."""
    case = corpus_mod.case(key)
    c, o = pairs(case.seqs, case.window)
    rng = np.random.default_rng(STEP_SEED)
    pick = rng.choice(len(c), min(STEP_PAIRS, len(c)), replace=False)
    counts = np.bincount(o, minlength=case.tokenization.vocab_size).astype(np.float64)
    probs = counts**SkipGramConfig().power
    probs /= probs.sum()
    neg = rng.choice(len(probs), (len(pick), STEP_NEGATIVES), p=probs)
    return {"center": c[pick].astype(np.int64), "context": o[pick].astype(np.int64), "negatives": neg.astype(np.int64)}


# ---- display streams ----------------------------------------------------------


def display_text() -> list[np.ndarray]:
    """The hand-written sentences, as word ids: a word outside the vocabulary raises here."""
    from .streams import text as text_mod

    return [np.array([text_mod.INDEX[w] for w in s.split()]) for s in DISPLAY_TEXT]


def display_dna():
    from .streams import dna as dna_mod

    return dna_mod.generate(DISPLAY_STREAMS, np.random.default_rng(DISPLAY_SEED), n_codons=DNA_DISPLAY_CODONS)


def display_audio():
    return echoes_mod.generate(DISPLAY_STREAMS, np.random.default_rng([1000, DISPLAY_SEED]), payload=True)


def display_image():
    return astro_mod.generate(DISPLAY_STREAMS, np.random.default_rng([1000, DISPLAY_SEED]), payload=True)


# A point of light at the centre of a patch falls where four pixels meet, so a
# perfect image gives each a quarter of it. A Gaussian of half a pixel does that to
# within 6%; any narrower and the generator, which samples it at pixel centres,
# starts to lose the star.
SHARP_SEEING = 0.5


def display_image_sharp():
    """The same objects as `display_image` with no noise and almost no blur.

    The seed is the same and the generator draws the same random numbers whatever
    their scale, so only the blur and the noise differ. Its two constants are set
    from outside because the file is vendored and must stay as ../attention has it.
    """
    keep = astro_mod.SEEING, astro_mod.NOISE
    astro_mod.SEEING, astro_mod.NOISE = (SHARP_SEEING, SHARP_SEEING), 0.0
    try:
        return display_image()
    finally:
        astro_mod.SEEING, astro_mod.NOISE = keep


# ---- the continuous domains ---------------------------------------------------


def fit_window_pcas(cut_name: str, train_feats: np.ndarray, d_stops: tuple[int, ...] = D_STOPS) -> dict[int, PCA]:
    """One whitened PCA per dimension, fitted on the training split's features."""
    return {d: PCA.fit(train_feats, d) for d in d_stops if d <= train_feats.shape[-1]}


def audio_cuts(waves: np.ndarray) -> list[windows.WindowCut]:
    return [windows.frames(waves, n) for n in windows.FRAME_SAMPLES]


def image_cuts(images: np.ndarray) -> list[windows.WindowCut]:
    return [windows.patches(images, s) for s in windows.PATCH_SIZES]


def training_waves(n: int = 2000) -> np.ndarray:
    """The split the audio PCAs are fitted on: ../attention's training seed."""
    return echoes_mod.generate(n, np.random.default_rng([1000, 1]), payload=True).extra["wave"]


def training_images(n: int = 2000) -> np.ndarray:
    b = astro_mod.generate(n, np.random.default_rng([1000, 1]), payload=True)
    return np.stack([astro_mod.image(p) for p in b.extra["pixels"]])
