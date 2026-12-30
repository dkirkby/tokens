"""What every tokenizer returns, and the invariant they all satisfy.

A tokenization cuts one stream into a sequence of pieces, each piece placed at
a known offset. Different tokenizations give different sequence lengths and
different vocabularies, but **none of them loses anything**: laying the pieces
back down at their offsets gives the stream they came from. That round trip is
checked here and shown in Act 1, because it is what makes every choice valid
(PLAN.md section 5.2).

Most tokenizations are a **partition**: the pieces are laid end to end, each
base or letter in exactly one token. Overlapping k-mers are not, and the
difference is worth saying out loud: there every base sits in k tokens, so the
sequence carries each base k times. Both are lossless; only one is a cut.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tokenization:
    name: str  # id, e.g. "codons"
    title: str  # display name, e.g. "Codons (frame 0)"
    vocab: tuple[str, ...]  # the pieces, by id
    ids: list[np.ndarray]  # per stream: [n] int64 token ids
    starts: list[np.ndarray]  # per stream: [n] offsets into the stream
    note: str = ""  # what the view should say about this cut

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def lengths(self) -> np.ndarray:
        return np.array([len(i) for i in self.ids])

    def is_partition(self, s: int) -> bool:
        """Do stream s's tokens tile it end to end, each character in exactly one?"""
        ends = self.starts[s] + np.array([len(self.vocab[i]) for i in self.ids[s]])
        return bool(self.starts[s][0] == 0 and np.array_equal(self.starts[s][1:], ends[:-1]))

    def rebuild(self, s: int, length: int) -> str | None:
        """Stream s laid back down from its tokens, or None if the pieces disagree."""
        out: list[str | None] = [None] * length
        for t, start in zip(self.ids[s], self.starts[s]):
            for k, ch in enumerate(self.vocab[t]):
                if start + k >= length:
                    return None
                if out[start + k] is not None and out[start + k] != ch:
                    return None  # two tokens claim the same place and disagree
                out[start + k] = ch
        return None if any(c is None for c in out) else "".join(out)  # type: ignore[arg-type]


def round_trip(tok: Tokenization, streams: list[str]) -> list[bool]:
    """Does each stream come back exactly? Act 1 shows this per stream."""
    return [tok.rebuild(s, len(streams[s])) == streams[s] for s in range(len(streams))]


def from_pieces(
    name: str,
    title: str,
    pieces: list[list[str]],
    note: str = "",
    vocab: tuple[str, ...] | None = None,
    stride: int | None = None,
) -> Tokenization:
    """Build a Tokenization from each stream's pieces, in order.

    `stride` None lays the pieces end to end (a partition); an integer advances
    the offset by that much per piece, which is how overlapping k-mers are built.
    """
    if vocab is None:
        seen: dict[str, None] = {}
        for p in pieces:
            for w in p:
                seen.setdefault(w, None)
        vocab = tuple(seen)
    index = {w: i for i, w in enumerate(vocab)}
    ids = [np.array([index[w] for w in p], dtype=np.int64) for p in pieces]
    if stride is None:
        starts = [np.concatenate([[0], np.cumsum([len(w) for w in p])[:-1]]).astype(np.int64) if p else np.zeros(0, np.int64) for p in pieces]
    else:
        starts = [(np.arange(len(p)) * stride).astype(np.int64) for p in pieces]
    return Tokenization(name=name, title=title, vocab=vocab, ids=ids, starts=starts, note=note)
