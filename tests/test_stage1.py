"""Stage 1's promises: the continuous cuts, the handoff to ../attention, the snapshot."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from tokens import train as train_mod
from tokens.embed import PCA
from tokens.features import frame_features, patch_features
from tokens.streams import astro, echoes
from tokens.tokenizers import windows

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "frontend" / "public" / "data"

# ../attention computes its features from float64 frames and stores float32; this
# tool re-cuts the float32 waveform the snapshot ships. One float32 ULP apart.
HANDOFF_TOL = 1e-5


@pytest.fixture(scope="module")
def audio_batch():
    return echoes.generate(40, np.random.default_rng([1000, 1]), payload=True)


@pytest.mark.parametrize("name", ["echoes", "astro"])
def test_the_vendored_generators_are_still_attentions(name):
    """The same code but for the header, where the sibling repository is checked out."""
    theirs = ROOT.parent / "attention" / "src" / "attention" / "domains" / f"{name}.py"
    if not theirs.exists():
        pytest.skip("no ../attention here to compare with")
    code = [ast.parse(p.read_text()).body[1:] for p in (theirs, ROOT / "src" / "tokens" / "streams" / f"{name}.py")]
    assert [ast.dump(n) for n in code[0]] == [ast.dump(n) for n in code[1]]


def test_audio_handoff_reproduces_attentions_features(audio_batch):
    """At 0.2 s this tool's frame descriptors are ../attention's."""
    cut = windows.frames(audio_batch.extra["wave"], windows.HANDOFF_FRAME)
    assert cut.handoff and cut.n_tokens == echoes.N_FRAMES
    assert np.abs(cut.feats - audio_batch.feats).max() < HANDOFF_TOL


def test_image_handoff_reproduces_attentions_features():
    b = astro.generate(20, np.random.default_rng([1000, 1]), payload=True)
    images = np.stack([astro.image(p) for p in b.extra["pixels"]])
    cut = windows.patches(images, windows.HANDOFF_PATCH)
    assert cut.handoff and cut.n_tokens == 16
    np.testing.assert_allclose(cut.feats, b.feats, atol=HANDOFF_TOL)


def test_every_frame_length_divides_the_clip(audio_batch):
    wave = audio_batch.extra["wave"]
    for n in windows.FRAME_SAMPLES:
        cut = windows.frames(wave, n)
        assert cut.n_tokens * n == wave.shape[1]  # nothing of the clip is dropped
        assert cut.n_features == 8


def test_patch_cuts_tile_the_image_and_rebuild_it():
    b = astro.generate(4, np.random.default_rng(3), payload=True)
    images = np.stack([astro.image(p) for p in b.extra["pixels"]])
    stretched = np.arcsinh(images / astro.STRETCH)
    for size in windows.PATCH_SIZES:
        cut = windows.patches(images, size)
        rows, cols = cut.grid
        assert rows * cols == cut.n_tokens and cut.n_features == size * size
        np.testing.assert_allclose(windows.rebuild_image(cut, cut.feats[0]), stretched[0], atol=1e-6)


def test_more_tokens_means_fewer_features_each(audio_batch):
    """The trade-off Act 1 plots, on the continuous side."""
    b = astro.generate(4, np.random.default_rng(3), payload=True)
    images = np.stack([astro.image(p) for p in b.extra["pixels"]])
    sizes = [(c.n_tokens, c.n_features) for c in (windows.patches(images, s) for s in windows.PATCH_SIZES)]
    assert [n for n, _ in sizes] == sorted(n for n, _ in sizes)  # PATCH_SIZES runs largest patch first
    for (n1, f1), (n2, f2) in zip(sizes, sizes[1:]):
        assert (n2 > n1) == (f2 < f1)  # one goes up exactly when the other goes down
        assert n1 * f1 == n2 * f2  # and the pixels are all still there


def test_pca_whitens_and_matches_attentions_recipe(audio_batch):
    feats = windows.frames(audio_batch.extra["wave"], 1600).feats
    pca = PCA.fit(feats, 4)
    X = pca(feats.reshape(-1, feats.shape[-1]))
    assert X.shape[1] == 4
    np.testing.assert_allclose(X.std(0), 1.0, rtol=0.05)  # whitened: unit variance per axis
    np.testing.assert_allclose(X.mean(0), 0.0, atol=1e-5)


def test_feature_counts_follow_the_cut():
    assert patch_features(np.zeros((2, 4, 4))).shape == (2, 16)
    assert frame_features(np.zeros((3, 800))).shape == (3, 8)


# ---- the snapshot -------------------------------------------------------------


@pytest.fixture(scope="module")
def snapshot():
    if not (DATA / "manifest.json").exists():
        pytest.skip("no snapshot: run `uv run tokens publish`")
    manifest = json.loads((DATA / "manifest.json").read_text())
    return manifest, {d: json.loads((DATA / f"{d}.json").read_text()) for d in manifest["domains"]}


def test_snapshot_verifies_against_itself(snapshot):
    from tokens.export import verify

    assert verify(DATA, ROOT / "frontend" / "tests" / "fixtures") == []


def test_snapshot_ships_every_domain_and_dimension(snapshot):
    manifest, doms = snapshot
    assert manifest["domains"] == ["text", "dna", "audio", "image"]
    assert manifest["d_stops"] == list(train_mod.D_STOPS)
    for dom in doms.values():
        assert len(dom["streams"]) == train_mod.DISPLAY_STREAMS
        assert dom["tokenizations"]


def test_embedded_cases_carry_their_groups_and_baselines(snapshot):
    _, doms = snapshot
    found = 0
    for dom in doms.values():
        for tok in dom["tokenizations"]:
            if "embedding" not in tok:
                continue
            found += 1
            emb = tok["embedding"]
            assert set(emb["trained"]) == {str(d) for d in train_mod.D_STOPS}
            assert set(emb["random"]) == set(emb["trained"])
            for group in tok["groups"]:
                assert group in emb["purity"] and group in emb["chance"]
            assert len(tok["step"]["center"]) == len(tok["step"]["negatives"])
    assert found == len(train_mod.EMBEDDED)


def test_token_ids_index_the_embedding_table(snapshot):
    """The vocabulary is the domain's, not the display sample's.

    The display streams are six of many; if a cut's vocabulary were built from
    them alone, a token's id would not be the row of the table that was trained
    over the corpus, and every vector shown would be the wrong one.
    """
    _, doms = snapshot
    for dom in doms.values():
        for tok in dom["tokenizations"]:
            if tok["kind"] != "vocab":
                continue
            assert len(tok["vocab"]) == tok["vocab_size"]
            for stream in tok["streams"]:
                assert max(stream["ids"]) < tok["vocab_size"]
            if "embedding" in tok:
                for table in tok["embedding"]["trained"].values():
                    assert len(table) == tok["vocab_size"]
                for group in tok["groups"].values():
                    assert len(group["labels"]) == tok["vocab_size"]


def test_the_frame_proof_is_in_the_snapshot(snapshot):
    """Frame 0 far above chance, frames 1 and 2 at it: Act 3's proof, as shipped."""
    _, doms = snapshot
    by_name = {t["name"]: t for t in doms["dna"]["tokenizations"]}
    chance = by_name["codons"]["embedding"]["chance"]["amino"]
    assert by_name["codons"]["embedding"]["purity"]["amino"]["8"] > chance + 30
    for name in ("codons1", "codons2"):
        assert by_name[name]["embedding"]["purity"]["amino"]["8"] < chance + 10


def test_audio_clips_are_playable_wavs(snapshot):
    import wave

    _, doms = snapshot
    for stream in doms["audio"]["streams"]:
        path = DATA / stream["payload"]["wav"]
        with wave.open(str(path), "rb") as w:
            assert w.getnchannels() == 1 and w.getsampwidth() == 2
            assert w.getframerate() == stream["payload"]["sample_rate"]
            assert w.getnframes() == stream["payload"]["samples"]


def test_window_tokenizations_ship_a_pca_per_dimension(snapshot):
    _, doms = snapshot
    for dom_id in ("audio", "image"):
        for tok in doms[dom_id]["tokenizations"]:
            assert tok["kind"] == "window"
            for d in train_mod.D_STOPS:
                if d <= tok["n_features"]:
                    p = tok["pca"][str(d)]
                    assert len(p["mean"]) == tok["n_features"]
                    assert np.asarray(p["components"]).shape == (tok["n_features"], d)
            assert len(tok["feature_names"]) == tok["n_features"]


# ---- the trade-off curve (Stage 3) -------------------------------------------


def test_bpe_curve_is_the_corpus_cut_at_every_merge_count():
    """Act 1's plot walks this curve, so each point must be the real cut."""
    from tokens import corpus as corpus_mod
    from tokens.tokenizers import cuts as cuts_mod

    curve = corpus_mod.bpe_curve("text")
    streams, _ = corpus_mod.text_corpus()
    merges = corpus_mod.text_merges()
    assert len(curve) == len(merges) + 1
    for k in (0, 1, 50, len(merges) // 2, len(merges)):
        tok = cuts_mod.text_bpe(streams, merges, k)
        assert curve[k]["vocab"] == tok.vocab_size
        assert curve[k]["tokens"] == pytest.approx(np.mean([len(i) for i in tok.ids]), abs=1e-3)


def test_the_curve_ends_where_the_shipped_cuts_are(snapshot):
    _, doms = snapshot
    for dom_id, first, last in (("text", "chars", "bpe"), ("dna", "bases", "bpe")):
        curve = doms[dom_id]["bpe_curve"]
        by = {t["name"]: t for t in doms[dom_id]["tokenizations"]}
        assert (curve[0]["vocab"], curve[0]["tokens"]) == (by[first]["vocab_size"], by[first]["corpus_tokens"])
        assert (curve[-1]["vocab"], curve[-1]["tokens"]) == (by[last]["vocab_size"], by[last]["corpus_tokens"])


def test_the_text_vocabulary_peaks_and_falls(snapshot):
    """A piece that always ends up inside a longer one stops occurring. Act 1
    says so on screen, so it had better be true of the shipped curve."""
    _, doms = snapshot
    vocab = [p["vocab"] for p in doms["text"]["bpe_curve"]]
    peak = max(range(len(vocab)), key=lambda i: vocab[i])
    assert 0 < peak < len(vocab) - 1
    assert vocab[peak] > vocab[-1]
    # DNA's merges never stop growing it, so Act 1 must not make the claim there
    dna_vocab = [p["vocab"] for p in doms["dna"]["bpe_curve"]]
    assert dna_vocab == sorted(dna_vocab)


def test_every_cut_reports_its_corpus_token_count(snapshot):
    """What Act 1's cards show is the corpus's number, not the sample's.

    Text's display sentences are drawn straight from the corpus, so the two
    agree closely. DNA's are deliberately short — 24 sense codons against the
    corpus's 300, so a strip fits a screen — so they differ by one factor,
    which must be the *same* factor for every cut of the domain. A cut that
    measured the wrong streams would break that.
    """
    _, doms = snapshot
    for dom_id in ("text", "dna"):
        ratios = []
        for tok in doms[dom_id]["tokenizations"]:
            assert tok["corpus_tokens"] > 0
            shown = np.mean([len(s["ids"]) for s in tok["streams"]])
            ratios.append(tok["corpus_tokens"] / shown)
        if dom_id == "text":
            assert max(ratios) < 1.2 and min(ratios) > 0.8
        else:
            assert max(ratios) / min(ratios) < 1.1
