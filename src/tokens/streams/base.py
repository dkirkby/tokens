"""What the vendored ../attention generators return.

Vendored from ../attention/src/attention/domains/base.py at commit 12811e0,
unchanged. This tool re-cuts the raw stream at other frame and patch sizes
(features.py, tokenizers/windows.py); at 0.2 s frames and 8x8 patches it must
reproduce that tool's X exactly, which tests/test_stage1.py checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Spec:
    """The fixed description of a candidate domain."""

    name: str  # candidate id, e.g. "astro"
    domain: str  # "audio" | "image" | "text"
    classes: tuple[str, ...]
    layout: str  # "seq" | "grid"
    shape: tuple[int, ...]  # (n,) for seq, (rows, cols) for grid

    @property
    def n_tokens(self) -> int:
        return int(np.prod(self.shape))


@dataclass
class Batch:
    feats: np.ndarray  # [N, n, f] float32, or [N, n] int64 word ids
    target: np.ndarray  # [N] int64, index of the target token
    label: np.ndarray  # [N] int64
    extra: dict = field(default_factory=dict)  # per-candidate payloads, unused by training
