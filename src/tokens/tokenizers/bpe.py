"""Byte-pair encoding: merges learned offline, applied a prefix at a time.

The merge list is computed once by the pipeline on a training corpus. The
browser only *applies* it, and Act 1's Merge button applies one more merge:
the most frequent adjacent pair joins, the vocabulary grows by one, and the
sequence shrinks (PLAN.md section 5.2). There is no training in the browser.

**Merges happen inside chunks, never across them.** For text a chunk is one
word with its leading space, which is what a production tokenizer's
pre-tokenizer does; without it the merges are spent joining the end of one
word to the start of the next (`notes/stage0.md` has the measurement), and
common words are never rebuilt. DNA has no such boundary to respect, so a
sequence is one chunk -- which is exactly why its merges ignore the reading
frame.

The implementation is the plain algorithm over unique chunks with counts: the
vocabularies here are tiny (27 characters for text, 4 bases for DNA).
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable

from .base import Tokenization, from_pieces

Merge = tuple[str, str]
Split = Callable[[str], list[str]]


def whole(stream: str) -> list[str]:
    """One chunk: merges may join anything to anything."""
    return [stream]


def learn(chunks: Iterable[str], n_merges: int, alphabet: tuple[str, ...]) -> list[Merge]:
    """The merge list: at each step the most frequent adjacent pair within a chunk."""
    counts = Counter(chunks)
    words = {c: tuple(c) for c in counts}
    merges: list[Merge] = []
    for _ in range(n_merges):
        pairs: Counter[Merge] = Counter()
        for c, piece in words.items():
            n = counts[c]
            for a, b in zip(piece, piece[1:]):
                pairs[(a, b)] += n
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: kv[1])[0]
        merges.append(best)
        words = {c: _apply_one(p, best) for c, p in words.items()}
    return merges


def _apply_one(piece: tuple[str, ...], merge: Merge) -> tuple[str, ...]:
    a, b = merge
    out: list[str] = []
    i = 0
    while i < len(piece):
        if i + 1 < len(piece) and piece[i] == a and piece[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(piece[i])
            i += 1
    return tuple(out)


def apply(stream: str, merges: list[Merge], k: int | None = None, split: Split = whole) -> list[str]:
    """`stream` cut by the first k merges (all of them when k is None)."""
    out: list[str] = []
    for chunk in split(stream):
        piece = tuple(chunk)
        for merge in merges[: len(merges) if k is None else k]:
            piece = _apply_one(piece, merge)
        out.extend(piece)
    return out


def tokenize(streams: list[str], merges: list[Merge], k: int | None, name: str, title: str, note: str = "", split: Split = whole) -> Tokenization:
    pieces = [apply(s, merges, k, split) for s in streams]
    return from_pieces(name, title, pieces, note=note)


def merges_to_cover(merges: list[Merge], targets: list[str]) -> int | None:
    """How many merges before every target string is one token; None if never."""
    built: set[str] = set()
    for i, (a, b) in enumerate(merges, start=1):
        built.add(a + b)
        if all(t in built or len(t) == 1 for t in targets):
            return i
    return None
