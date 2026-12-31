"""The corpora, tokenizations and group labels every stage works from.

One place builds each case so the gate, the final training and the export all
see exactly the same streams: the seeds are constants here. A *case* is one
domain cut one way, with the groups the embedding will be judged against
(PLAN.md section 3.3) -- groups that nothing in training is ever told.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .streams import dna as dna_mod
from .streams import text as text_mod
from .tokenizers import bpe, cuts
from .tokenizers.base import Tokenization, round_trip

# Corpus sizes and seeds: constants, so every stage sees the same streams.
TEXT_SENTENCES = 20000
TEXT_SEED = [1000, 9]  # the seed ../attention fits its word vectors with
TEXT_BPE_FIT = 2000  # sentences the merge list is learned from
TEXT_MERGES = 600
DNA_SEQUENCES = 400
DNA_SEED = 4242
DNA_BPE_FIT = 40
DNA_MERGES = 200
DNA_WINDOW = 2  # a codon's context: the codons within two places, in either direction

CASES = (
    "text/words",
    "text/bpe",
    "text/bpe_half",
    "dna/codons0",
    "dna/codons1",
    "dna/codons2",
    "dna/kmers",
    "dna/bpe",
)

CACHE = Path(__file__).resolve().parents[2] / "data" / "cache"


@dataclass
class Case:
    key: str
    tokenization: Tokenization
    seqs: list[np.ndarray]  # token ids per stream, what skip-gram trains on
    labels: dict[str, np.ndarray]  # group name -> [vocab] int, -1 where there is no group
    group_names: dict[str, tuple[str, ...]]
    window: int | None
    compare_ppmi: bool = False


# ---- text --------------------------------------------------------------------


@lru_cache(maxsize=1)
def text_corpus() -> tuple[list[str], list[np.ndarray]]:
    rng = np.random.default_rng(TEXT_SEED)
    sentences = text_mod.background_corpus(TEXT_SENTENCES, rng)
    return [cuts.text_stream(s) for s in sentences], sentences


def text_example() -> str:
    """One training sentence to show beside the hand-written ones: the first of a
    similar length that has an ambiguous word in it."""
    ambiguous = {text_mod.INDEX[w] for w in text_mod.AMBIGUOUS}
    streams, ids = text_corpus()
    return next(s for s, i in zip(streams, ids) if 6 <= len(i) <= 9 and ambiguous & set(i.tolist()))


def _cue_groups() -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Per word id: its category, and its (word, sense) triple; -1 for the rest."""
    category = np.full(len(text_mod.VOCAB), -1, dtype=np.int64)
    triple = np.full(len(text_mod.VOCAB), -1, dtype=np.int64)
    names = []
    for w, word in enumerate(text_mod.AMBIGUOUS):
        for s in range(text_mod.N_SENSES):
            names.append(f"{word}/{text_mod.CATEGORIES[s]}")
            for cue in text_mod.CUES[word][s]:
                category[text_mod.INDEX[cue]] = s
                triple[text_mod.INDEX[cue]] = len(names) - 1
    return category, triple, tuple(names)


def _text_labels(tok: Tokenization) -> dict[str, np.ndarray]:
    """Map the word-level groups onto whatever this tokenization's tokens are.

    A token counts only when it is exactly one whole word, so BPE is judged on
    the words it has managed to rebuild and on nothing else.
    """
    category, triple, _ = _cue_groups()
    word_of = {" " + w: i for i, w in enumerate(text_mod.VOCAB)}
    cat = np.full(tok.vocab_size, -1, dtype=np.int64)
    tri = np.full(tok.vocab_size, -1, dtype=np.int64)
    for t, piece in enumerate(tok.vocab):
        i = word_of.get(piece)
        if i is not None:
            cat[t], tri[t] = category[i], triple[i]
    return {"category": cat, "triple": tri}


@lru_cache(maxsize=1)
def text_merges() -> list[bpe.Merge]:
    """Merges learned inside words, as a production tokenizer's pre-tokenizer makes them."""
    streams, _ = text_corpus()
    chunks = [w for s in streams[:TEXT_BPE_FIT] for w in cuts.text_words_of(s)]
    return _cached("text_merges", lambda: bpe.learn(chunks, TEXT_MERGES, cuts.TEXT_ALPHABET))


# ---- DNA ---------------------------------------------------------------------


@lru_cache(maxsize=1)
def dna_corpus() -> tuple[list[str], dna_mod.DnaBatch]:
    batch = dna_mod.generate(DNA_SEQUENCES, np.random.default_rng(DNA_SEED))
    return [cuts.dna_stream(b) for b in batch.bases], batch


def _dna_labels(tok: Tokenization) -> dict[str, np.ndarray]:
    """A token counts when it is a triple the genetic code names an amino acid for."""
    amino = np.full(tok.vocab_size, -1, dtype=np.int64)
    for t, piece in enumerate(tok.vocab):
        i = dna_mod.CODON_ID.get(piece)
        if i is not None and dna_mod.CODON_AA[i] != dna_mod.STOP:
            amino[t] = dna_mod.AMINO_ACIDS.index(dna_mod.CODON_AA[i])
    return {"amino": amino}


@lru_cache(maxsize=1)
def dna_merges() -> list[bpe.Merge]:
    streams, _ = dna_corpus()
    return _cached("dna_merges", lambda: bpe.learn(streams[:DNA_BPE_FIT], DNA_MERGES, tuple(dna_mod.BASES)))  # one chunk per sequence: no frame to respect


# ---- cases -------------------------------------------------------------------


# Every cut the snapshot ships, gated or not. A vocabulary is the *domain's*,
# built over the whole corpus: the display streams are a sample, and a token's id
# must not depend on which streams happen to be shown.
ALL_CUTS = CASES + ("text/chars", "text/bpe_full", "dna/bases")


@lru_cache(maxsize=None)
def case(key: str) -> Case:
    if key.startswith("text/"):
        streams, _ = text_corpus()
        if key == "text/words":
            tok = cuts.text_words(streams)
        elif key == "text/chars":
            tok = cuts.text_chars(streams)
        elif key == "text/bpe_full":
            tok = cuts.text_bpe(streams, text_merges(), None)
        else:
            merges = text_merges()
            k = None if key == "text/bpe" else max(1, (merges_to_words() or TEXT_MERGES) // 2)
            tok = cuts.text_bpe(streams, merges, k)
        _, _, names = _cue_groups()
        return Case(
            key=key,
            tokenization=tok,
            seqs=tok.ids,
            labels=_text_labels(tok),
            group_names={"category": text_mod.CATEGORIES, "triple": names},
            window=None,  # the sentences are bags of words: every pair in a sentence
            compare_ppmi=(key == "text/words"),
        )

    streams, _ = dna_corpus()
    if key == "dna/bases":
        tok = cuts.dna_bases(streams)
    elif key.startswith("dna/codons"):
        tok = cuts.dna_codons(streams, frame=int(key[-1]))
    elif key == "dna/kmers":
        tok = cuts.dna_kmers(streams)
    elif key == "dna/bpe":
        tok = cuts.dna_bpe(streams, dna_merges())
    else:
        raise KeyError(key)
    return Case(
        key=key,
        tokenization=tok,
        seqs=tok.ids,
        labels=_dna_labels(tok),
        group_names={"amino": dna_mod.AMINO_ACIDS},
        window=DNA_WINDOW,
    )


@lru_cache(maxsize=1)
def merges_to_words() -> int | None:
    """How many text merges before every word is a single token."""
    return bpe.merges_to_cover(text_merges(), list(cuts.TEXT_WORD_TOKENS))


def facts() -> dict:
    """What the streams and tokenizations are, as numbers: the gate records these."""
    text_streams, _ = text_corpus()
    dna_streams, _ = dna_corpus()
    out: dict = {
        "text": {
            "sentences": len(text_streams),
            "vocab_words": len(text_mod.VOCAB),
            "cue_words": sum(1 for v in _cue_groups()[0] if v >= 0),
            "merges_learned": len(text_merges()),
            "merges_to_words": merges_to_words(),
            "mean_chars": float(np.mean([len(s) for s in text_streams])),
        },
        "dna": {
            "sequences": len(dna_streams),
            "bases_per_sequence": len(dna_streams[0]),
            "codons": len(dna_mod.CODONS),
            "sense_codons": len(dna_mod.SENSE_IDS),
            "amino_acids": len(dna_mod.AMINO_ACIDS),
            "merges_learned": len(dna_merges()),
            "window": DNA_WINDOW,
        },
        "cases": {},
    }
    for key in CASES:
        c = case(key)
        streams = text_streams if key.startswith("text/") else dna_streams
        out["cases"][key] = {
            "vocab": c.tokenization.vocab_size,
            "mean_tokens": float(c.tokenization.lengths().mean()),
            "round_trip": bool(all(round_trip(c.tokenization, streams))),
            "partition": bool(c.tokenization.is_partition(0)),
            "labelled": {g: int((lab >= 0).sum()) for g, lab in c.labels.items()},
        }
    return out


def _cached(name: str, build):
    """Compute once, keep it in data/cache: the gate's workers all want the same merges."""
    path = CACHE / f"{name}.json"
    if path.exists():
        return [tuple(m) for m in json.loads(path.read_text())]
    value = build()
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)
    return value


# ---- what each merge count costs ---------------------------------------------


def bpe_curve(domain: str) -> list[dict]:
    """Vocabulary size and sequence length after each merge, over the corpus.

    Act 1's Merge button walks this curve, so the two numbers it shows have to
    be the domain's, not the six display streams'. Computed over unique chunks
    with counts — 98 words for text, 400 sequences for DNA — so every merge
    count is cheap even though the corpus is not.

    `tokens` is the mean pieces per stream; `vocab` counts the pieces that
    actually occur, which is why it falls again once a piece is always merged
    into something longer.
    """
    if domain == "text":
        streams, _ = text_corpus()
        chunks = [w for s in streams for w in cuts.text_words_of(s)]
        per_stream = len(chunks) / len(streams)
        merges = text_merges()
    else:
        streams, _ = dna_corpus()
        chunks = list(streams)
        per_stream = 1.0
        merges = dna_merges()

    counts = Counter(chunks)
    pieces = {c: tuple(c) for c in counts}
    out: list[dict] = []

    def point(k: int) -> dict:
        vocab = {p for piece in pieces.values() for p in piece}
        total = sum(counts[c] * len(p) for c, p in pieces.items())
        return {"k": k, "vocab": len(vocab), "tokens": round(total / len(chunks) * per_stream, 4)}

    out.append(point(0))
    for k, merge in enumerate(merges, start=1):
        pieces = {c: bpe._apply_one(p, merge) for c, p in pieces.items()}
        out.append(point(k))
    return out
