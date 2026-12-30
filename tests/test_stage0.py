"""Stage 0's promises: the genetic code, the cuts, and how embeddings are judged."""

from __future__ import annotations

import numpy as np
import pytest

from tokens import corpus
from tokens.embed import chance_purity, cosine, pairs, procrustes_similarity, purity, random_table
from tokens.streams import dna, text
from tokens.tokenizers import bpe, cuts
from tokens.tokenizers.base import round_trip


# ---- the genetic code, as held-out ground truth -------------------------------


def test_genetic_code_is_the_standard_one():
    assert len(dna.CODONS) == 64
    assert len(dna.SENSE_IDS) == 61
    assert len(dna.STOP_IDS) == 3
    assert len(dna.AMINO_ACIDS) == 20
    known = {"ATG": "M", "TGG": "W", "TAA": "*", "TAG": "*", "TGA": "*", "TTT": "F", "GGC": "G", "ATA": "I", "AAA": "K"}
    for codon, aa in known.items():
        assert dna.CODON_AA[dna.CODON_ID[codon]] == aa
    # the three six-fold families and the two single-codon amino acids
    sizes = sorted(len(v) for v in dna.SYNONYMS.values())
    assert sizes.count(6) == 3 and sizes.count(1) == 2
    assert sum(sizes) == 61


def test_synonymous_codons_are_interchangeable():
    """A codon is drawn from its amino acid alone, so context cannot tell two apart."""
    b = dna.generate(200, np.random.default_rng(0), n_codons=120)
    body_aa, body_codon = b.aa_ids[:, 1:-1].ravel(), b.codon_ids[:, 1:-1].ravel()
    for a, acid in enumerate(dna.AMINO_ACIDS):
        picked = body_codon[body_aa == a]
        assert set(picked.tolist()) <= set(dna.SYNONYMS[acid])  # only this acid's codons
        if len(dna.SYNONYMS[acid]) > 1 and len(picked) > 300:
            share = np.array([(picked == c).mean() for c in dna.SYNONYMS[acid]])
            assert share.min() > 0.5 / len(dna.SYNONYMS[acid])  # each synonym really is used


def test_sequences_start_and_stop_in_frame():
    b = dna.generate(20, np.random.default_rng(1), n_codons=50)
    assert (b.codon_ids[:, 0] == dna.CODON_ID["ATG"]).all()
    assert all(int(c) in dna.STOP_IDS for c in b.codon_ids[:, -1])
    assert b.bases.shape[1] == 3 * b.codon_ids.shape[1]
    assert not any(int(c) in dna.STOP_IDS for c in b.codon_ids[:, 1:-1].ravel())  # no stop inside


def test_amino_acid_chain_has_structure():
    """An i.i.d. chain would leave every codon the same context and nothing to learn."""
    T = dna.transition_matrix()
    assert T.shape == (20, 20)
    np.testing.assert_allclose(T.sum(1), 1.0, atol=1e-12)
    assert T.max(1).mean() > 2.0 / 20  # rows are peaky, and so differ from each other


# ---- the cuts -----------------------------------------------------------------


@pytest.mark.parametrize("key", corpus.CASES)
def test_every_tokenization_rebuilds_its_streams(key):
    case = corpus.case(key)
    streams = corpus.text_corpus()[0] if key.startswith("text/") else corpus.dna_corpus()[0]
    assert all(round_trip(case.tokenization, streams[:50]))


def test_overlapping_kmers_are_not_a_partition():
    streams, _ = corpus.dna_corpus()
    km = cuts.dna_kmers(streams[:5])
    assert not km.is_partition(0)
    assert all(round_trip(km, streams[:5]))  # lossless all the same
    assert cuts.dna_codons(streams[:5], frame=0).is_partition(0)


def test_frames_cut_the_same_bases_differently():
    streams, _ = corpus.dna_corpus()
    f0, f1 = cuts.dna_codons(streams[:3], 0), cuts.dna_codons(streams[:3], 1)
    assert f0.vocab_size == 64  # the vocabulary is the 64 codons, sample or no sample
    assert all(p in dna.CODON_ID for p in f0.vocab)
    assert f1.vocab_size > 64  # plus the fragments the shift leaves at the ends
    assert not np.array_equal(f0.ids[0][:50], f1.ids[0][:50])
    # the same bases, cut one base over
    assert "".join(f0.vocab[i] for i in f0.ids[0]) == "".join(f1.vocab[i] for i in f1.ids[0])


def test_bpe_run_out_rebuilds_the_words():
    """Merged to exhaustion inside words, BPE *is* the word tokenization."""
    streams, _ = corpus.text_corpus()
    merges = corpus.text_merges()
    full = cuts.text_bpe(streams[:200], merges)
    words = cuts.text_words(streams[:200])
    assert corpus.merges_to_words() == len(merges)
    for s in range(200):
        assert [full.vocab[i] for i in full.ids[s]] == [words.vocab[i] for i in words.ids[s]]


def test_each_merge_shortens_the_sequence_and_grows_the_vocabulary():
    streams, _ = corpus.text_corpus()
    merges = corpus.text_merges()
    lengths, vocabs = [], []
    for k in (0, 1, 2, 20, 100):
        tok = cuts.text_bpe(streams[:200], merges, k)
        lengths.append(tok.lengths().sum())
        vocabs.append(tok.vocab_size)
    assert lengths == sorted(lengths, reverse=True)
    assert vocabs[0] < vocabs[-1]


def test_bpe_merges_stay_inside_words():
    for a, b in corpus.text_merges():
        assert " " not in (a + b)[1:]  # only a leading space, never one joined across words


# ---- judging ------------------------------------------------------------------


def test_purity_is_chance_for_a_table_with_no_information():
    labels = corpus.case("dna/codons0").labels["amino"]
    scores = [purity(random_table(64, 8, seed=s), labels)[0] for s in range(12)]
    assert abs(float(np.mean(scores)) - chance_purity(labels)) < 0.03


def test_purity_is_one_when_groups_are_their_own_neighbourhoods():
    labels = np.array([0, 0, 0, 1, 1, 1, -1])
    table = np.array([[1.0, 0.0], [0.99, 0.01], [0.98, 0.02], [0.0, 1.0], [0.01, 0.99], [0.02, 0.98], [-1.0, -1.0]])
    assert purity(table, labels)[0] == pytest.approx(1.0)


def test_purity_ignores_tokens_with_no_group():
    labels = np.array([0, 0, -1, -1])
    table = np.array([[1.0, 0.0], [1.0, 0.01], [0.0, 1.0], [0.0, 1.0]])
    overall, by_group = purity(table, labels)
    assert overall == pytest.approx(1.0) and set(by_group) == {0}


def test_procrustes_sees_through_rotation_and_scale():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((30, 4))
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    assert procrustes_similarity(A, A) == pytest.approx(1.0, abs=1e-6)
    assert procrustes_similarity(A, 3.5 * A @ q) == pytest.approx(1.0, abs=1e-6)
    assert procrustes_similarity(A, rng.standard_normal((30, 4))) < 0.5


def test_cosine_is_a_similarity():
    t = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    c = cosine(t)
    assert c[0, 1] == pytest.approx(1.0) and c[0, 2] == pytest.approx(0.0)


# ---- pairs --------------------------------------------------------------------


def test_window_pairs_reach_only_that_far():
    c, o = pairs([np.arange(6)], window=2)
    both = {(int(a), int(b)) for a, b in zip(c, o)}
    assert all(0 < abs(a - b) <= 2 for a, b in both)
    assert (0, 2) in both and (0, 3) not in both


def test_bag_pairs_join_everything_in_a_sequence():
    c, o = pairs([np.array([3, 1, 4])], window=None)
    assert sorted((int(a), int(b)) for a, b in zip(c, o)) == [(1, 3), (1, 4), (3, 1), (3, 4), (4, 1), (4, 3)]


def test_text_cases_carry_the_groups_nothing_was_told():
    case = corpus.case("text/words")
    cat = case.labels["category"]
    assert (cat >= 0).sum() == 72  # the cue words, and only those
    assert cat[text.INDEX["choir"]] == text.CATEGORIES.index("music")
    assert cat[text.INDEX["pitch"]] == -1  # the ambiguous word belongs to every category
    assert cat[text.INDEX["the"]] == -1
