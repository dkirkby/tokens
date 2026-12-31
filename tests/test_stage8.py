"""Stage 8: the two explanations the page gives in words, held to measurements,
and the hand-written sentences, held to what the page says of them.

Neither explanation can be computed in the browser: one needs the training corpus, the other
the audio descriptors. The views state them without a number for that reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tokens import corpus, embed, features, train
from tokens.streams import echoes, text

DATA = Path(__file__).resolve().parents[1] / "frontend" / "public" / "data"
NEGATIVES = embed.SkipGramConfig().negatives
POWER = embed.SkipGramConfig().power


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _tables(domain: str, cut: str) -> tuple[np.ndarray, np.ndarray]:
    dom = json.loads((DATA / f"{domain}.json").read_text())
    e = next(t for t in dom["tokenizations"] if t["name"] == cut)["embedding"]
    return np.array(e["trained"]["2"]), np.array(e["output"]["2"])


@pytest.mark.parametrize("key,domain,cut", [("text/words", "text", "words"), ("dna/codons0", "dna", "codons")])
def test_at_two_dimensions_one_condition_puts_the_tokens_on_a_curve(key, domain, cut):
    """Act 3: "its scores against all possible neighbours balance out to a fixed total".

    At the optimum sum_o (P(o|c) + k Pn(o)) sigma(v_c . u_o) = 1 for every token c,
    because the output rows lie near a line that misses the origin. Then, from a
    token's *direction* alone, that condition must give its distance from the origin.
    """
    V, U = _tables(domain, cut)
    case = corpus.case(key)
    center, context = embed.pairs(case.seqs, case.window)
    n = len(V)
    counts = np.zeros((n, n))
    np.add.at(counts, (center, context), 1)
    P = counts / counts.sum(1, keepdims=True)
    noise = counts.sum(0) ** POWER
    noise /= noise.sum()

    totals = ((P + NEGATIVES * noise) * _sigmoid(V @ U.T)).sum(1)
    assert abs(totals.mean() - 1) < 0.03
    assert totals.std() < 0.04

    weight = P.mean(0) + NEGATIVES * noise  # the average token's condition: no token's own data
    radius = np.linalg.norm(V, axis=1)
    grid = np.linspace(0.05, 6, 1200)
    predicted = []
    for v, r in zip(V, radius):
        total = (weight * _sigmoid(grid[:, None] * (U @ (v / r)))).sum(1)
        predicted.append(grid[np.abs(total - 1).argmin()])
    assert np.corrcoef(radius, predicted)[0, 1] > 0.98


def test_a_small_slide_scrambles_the_samples_and_not_the_description():
    """Act 2: "slide the clip by a thousandth of a second and nearly every sample changes"."""
    waves = echoes.generate(200, np.random.default_rng(9), payload=True).extra["wave"]
    slide = echoes.SR // 1000
    slid = np.concatenate([waves[:, slide:], np.zeros((len(waves), slide), waves.dtype)], 1)
    a, b = (w.reshape(len(waves), echoes.N_FRAMES, echoes.SLOT) for w in (waves, slid))
    sounding = (a**2).mean(-1) > 1e-3

    def cosine(x: np.ndarray, y: np.ndarray) -> float:
        c = (x * y).sum(-1) / np.linalg.norm(x, axis=-1) / np.linalg.norm(y, axis=-1)
        return float(c[sounding].mean())

    fa, fb = features.frame_features(a), features.frame_features(b)
    mean, spread = fa.reshape(-1, fa.shape[-1]).mean(0), fa.reshape(-1, fa.shape[-1]).std(0)
    assert cosine(a, b) < 0.2
    assert cosine((fa - mean) / spread, (fb - mean) / spread) > 0.98


@pytest.mark.parametrize("sentence", train.DISPLAY_TEXT)
def test_each_sentence_has_one_ambiguous_word_and_cues_that_agree(sentence):
    """The summary line: "one ambiguous word, and the cues that fix its sense"."""
    ws = sentence.split()
    assert set(ws) <= set(text.VOCAB)
    ambiguous = [w for w in ws if w in text.AMBIGUOUS]
    assert len(ambiguous) == 1
    own = {s for s, triple in enumerate(text.CUES[ambiguous[0]]) if set(triple) & set(ws)}
    every = {s for a in text.AMBIGUOUS for s, triple in enumerate(text.CUES[a]) if set(triple) & set(ws)}
    assert len(own) == 1  # a cue of this very word settles it
    assert every == own  # and no other word in the sentence argues for another sense


def test_the_sentences_cover_every_sense_and_repeat_one_word():
    assert len(train.DISPLAY_TEXT) == train.DISPLAY_STREAMS
    senses = {s for t in train.DISPLAY_TEXT for a in text.AMBIGUOUS for s, c in enumerate(text.CUES[a]) if set(c) & set(t.split())}
    assert senses == set(range(text.N_SENSES))
    assert sum("ring" in t.split() for t in train.DISPLAY_TEXT) == 2
