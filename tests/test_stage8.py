"""Stage 8: the two explanations the page gives in words, held to measurements,
and the hand-written sentences and the true contents of the audio and image streams,
held to what the page says of them.

Neither explanation can be computed in the browser: one needs the training corpus, the other
the audio descriptors. The views state them without a number for that reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tokens import corpus, embed, features, train
from tokens.streams import astro, echoes, text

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


def _payloads(domain: str) -> list[dict]:
    return [s["payload"] for s in json.loads((DATA / f"{domain}.json").read_text())["streams"]]


def test_the_sharp_sky_holds_the_same_objects():
    real, sharp = train.display_image(), train.display_image_sharp()
    assert (real.extra["kind"] == sharp.extra["kind"]).all() and (real.label == sharp.label).all()
    assert (astro.SEEING, astro.NOISE) == ((0.6, 2.0), 1.0)  # put back as ../attention has them
    # no noise: an empty patch is exactly empty, and a cosmic ray is one or two pixels
    lit = (sharp.extra["pixels"] > 0).sum(-1)
    assert (lit[real.extra["kind"] == astro.EMPTY] == 0).all()
    assert set(lit[real.extra["kind"] == astro.COSMIC]) <= {1, 2}
    # and the cosmic rays are the same, because nothing blurs them in the real image either
    cosmic = real.extra["kind"] == astro.COSMIC
    residual = real.extra["pixels"][cosmic] - sharp.extra["pixels"][cosmic]
    assert np.abs(residual).max() < 6 * astro.NOISE


def test_a_star_keeps_its_light_at_the_sharp_seeing():
    s2 = np.array([train.SHARP_SEEING**2])
    patch = astro._gaussians(np.array([1.0]), s2, np.zeros(1), s2)[0]
    assert patch[3:5, 3:5].sum() > 0.93  # a quarter to each of the four middle pixels


def test_the_shipped_labels_are_what_the_generator_drew():
    batch = train.display_image()
    for i, p in enumerate(_payloads("image")):
        for name, kind in (("star", astro.STAR), ("galaxy", astro.GALAXY), ("cosmic ray", astro.COSMIC)):
            want = set(np.flatnonzero(batch.extra["kind"][i] == kind))
            if astro.SPEC.classes[batch.label[i]] == name:
                want.add(int(batch.target[i]))
            assert {j for j, o in enumerate(p["objects"]) if o == name} == want


def test_notes_are_lettered_in_the_order_they_are_heard_and_echoes_follow():
    waves = train.display_audio().extra["wave"]
    for wave, p in zip(waves, _payloads("audio")):
        notes = [ev for ev in p["events"] if ev["kind"] == "note"]
        echo = [ev for ev in p["events"] if ev["kind"] == "echo"]
        assert [ev["note"] for ev in notes] == list(range(len(notes)))
        start = {ev["note"]: ev["start"] for ev in notes}
        delays = {(ev["start"] - start[ev["note"]]) // echoes.SLOT for ev in echo}
        assert len(delays) == 1 and min(delays) >= echoes.DELAY[0]  # one distant wall per clip
        # every labelled frame sounds, and every other one is only noise
        loud = (wave.reshape(echoes.N_FRAMES, -1) ** 2).mean(-1) > 4 * echoes.NOISE**2
        assert set(np.flatnonzero(loud)) == {ev["start"] // echoes.SLOT for ev in p["events"]}
