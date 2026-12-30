"""The tokenizations of each discrete domain (PLAN.md sections 2.1, 2.2).

Text streams are written with a space before every word, including the first
(" ring bark jeweler"), as production tokenizers do: a word's token then
carries its space, every occurrence of a word is the same token, and the
pieces still lay back down into the stream exactly.
"""

from __future__ import annotations

import re

import numpy as np

from ..streams import dna as dna_mod
from ..streams import text as text_mod
from . import bpe
from .base import Tokenization, from_pieces

# ---- text -------------------------------------------------------------------

TEXT_ALPHABET = tuple(sorted({c for w in text_mod.VOCAB for c in w} | {" "}))
TEXT_WORD_TOKENS = tuple(" " + w for w in text_mod.VOCAB)


def text_stream(ids: np.ndarray) -> str:
    """One sentence of word ids as a stream of characters."""
    return "".join(" " + text_mod.VOCAB[i] for i in ids)


def text_words(streams: list[str]) -> Tokenization:
    pieces = [[" " + w for w in s.split(" ") if w] for s in streams]
    return from_pieces(
        "words",
        "Words",
        pieces,
        vocab=TEXT_WORD_TOKENS,
        note="One token per word, its space included. The shortest sequences and the largest vocabulary.",
    )


def text_chars(streams: list[str]) -> Tokenization:
    return from_pieces(
        "chars",
        "Characters",
        [list(s) for s in streams],
        vocab=TEXT_ALPHABET,
        note="One token per character. The smallest vocabulary and the longest sequences; a word is spread over many tokens.",
    )


def text_words_of(stream: str) -> list[str]:
    """The stream split into its words, each with its leading space: BPE's chunks."""
    return re.findall(r" [^ ]*", stream)


def text_bpe(streams: list[str], merges: list[bpe.Merge], k: int | None = None) -> Tokenization:
    return bpe.tokenize(
        streams,
        merges,
        k,
        "bpe",
        "BPE",
        note="Characters, then the learned merges. Each merge joins the most frequent adjacent pair, inside a word.",
        split=text_words_of,
    )


# ---- DNA --------------------------------------------------------------------

DNA_CODON_TOKENS = tuple(dna_mod.CODONS)


def dna_stream(bases: np.ndarray) -> str:
    return dna_mod.text(bases)


def dna_bases(streams: list[str]) -> Tokenization:
    return from_pieces(
        "bases",
        "Bases",
        [list(s) for s in streams],
        vocab=tuple(dna_mod.BASES),
        note="One token per base: a vocabulary of 4 and the longest sequences.",
    )


def dna_codons(streams: list[str], frame: int) -> Tokenization:
    """Non-overlapping triples read from `frame`.

    A frame other than 0 leaves a fragment of 1 or 2 bases at each end. They are
    tokens too, so the stream still comes back whole; the view says so.
    """
    pieces = []
    for s in streams:
        head = [s[:frame]] if frame else []
        body = [s[i : i + 3] for i in range(frame, len(s) - 2, 3)]
        done = frame + 3 * len(body)
        tail = [s[done:]] if done < len(s) else []
        pieces.append(head + body + tail)
    note = (
        "Non-overlapping triples in the reading frame: every token is a codon."
        if frame == 0
        else f"The same bases read from base {frame + 1}. Each triple straddles two codons, and a fragment is left at each end."
    )
    # The vocabulary is all 64 codons, whether or not a given stream holds every one,
    # then whatever end fragments the shift leaves: it is the domain's, not this sample's.
    fragments = sorted({p for piece in pieces for p in piece if p not in dna_mod.CODON_ID})
    vocab = DNA_CODON_TOKENS + tuple(fragments)
    return from_pieces("codons" if frame == 0 else f"codons{frame}", f"Codons (frame {frame})", pieces, note=note, vocab=vocab)


def dna_kmers(streams: list[str], k: int = 3) -> Tokenization:
    """Overlapping k-mers: not a cut, since every base lands in k tokens."""
    pieces = [[s[i : i + k] for i in range(len(s) - k + 1)] for s in streams]
    vocab = DNA_CODON_TOKENS if k == 3 else None
    return from_pieces(
        "kmers",
        f"{k}-mers (overlapping)",
        pieces,
        stride=1,
        vocab=vocab,
        note=f"Every window of {k} bases, one per position. Not a cut: each base sits in {k} tokens, so the stream is carried {k} times over.",
    )


def dna_bpe(streams: list[str], merges: list[bpe.Merge], k: int | None = None) -> Tokenization:
    return bpe.tokenize(
        streams,
        merges,
        k,
        "bpe",
        "BPE",
        note="Bases, then the learned merges. The merges know nothing about the reading frame.",
    )
