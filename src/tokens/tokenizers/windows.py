"""Cutting a continuous stream: frames of sound, patches of sky.

There is no vocabulary here, so a cut produces **features per token**, not
token ids (PLAN.md section 2.3, 2.4). The choice is only where to cut, and it
trades the same way the discrete choices do: shorter frames and smaller
patches give more tokens, each carrying less.

The cut sizes are fixed stops. 0.2 s frames and 8x8 patches are the ones
../attention attends over, and they are marked so the view can say which one
hands over to that tool.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..features import frame_features, patch_features
from ..streams import astro as astro_mod
from ..streams import echoes as echoes_mod

# Frame lengths in samples, at ../attention's 8 kHz: 0.1, 0.2 and 0.4 s.
FRAME_SAMPLES = (800, 1600, 3200)
HANDOFF_FRAME = echoes_mod.SLOT  # 1600: the cut ../attention uses
PATCH_SIZES = (16, 8, 4)
HANDOFF_PATCH = astro_mod.PATCH  # 8
IMAGE_SIZE = astro_mod.PATCH * astro_mod.SPEC.shape[0]  # 32


@dataclass(frozen=True)
class WindowCut:
    name: str
    title: str
    starts: np.ndarray  # [n] offset of each token into the stream (samples, or patch index)
    feats: np.ndarray  # [streams, n, f] the measurements each token carries
    size: int  # samples per frame, or pixels on a side
    note: str = ""
    grid: tuple[int, int] | None = None  # for an image: how the tokens are laid out
    handoff: bool = False  # the cut ../attention attends over

    @property
    def n_tokens(self) -> int:
        return len(self.starts)

    @property
    def n_features(self) -> int:
        return int(self.feats.shape[-1])


def frames(waves: np.ndarray, samples: int, sample_rate: int = echoes_mod.SR) -> WindowCut:
    """[streams, L] waveform cut into frames of `samples`, with their descriptors."""
    n = waves.shape[-1] // samples
    cut = waves[..., : n * samples].reshape(*waves.shape[:-1], n, samples)
    seconds = samples / sample_rate
    note = f"{n} frames of {seconds * 1000:.0f} ms. " + (
        "The cut ../attention attends over." if samples == HANDOFF_FRAME else
        "Shorter frames: more tokens, and less of the sound in each." if samples < HANDOFF_FRAME else
        "Longer frames: fewer tokens, and more than one note can land in the same one."
    )
    return WindowCut(
        name=f"frames{samples}",
        title=f"{seconds * 1000:.0f} ms frames",
        starts=(np.arange(n) * samples).astype(np.int64),
        feats=frame_features(cut, sample_rate),
        size=samples,
        note=note,
        handoff=samples == HANDOFF_FRAME,
    )


def patches(images: np.ndarray, size: int) -> WindowCut:
    """[streams, H, W] image cut into size x size patches, row by row."""
    s, h, w = images.shape
    rows, cols = h // size, w // size
    grid = images[:, : rows * size, : cols * size].reshape(s, rows, size, cols, size)
    tiles = grid.transpose(0, 1, 3, 2, 4).reshape(s, rows * cols, size, size)
    note = f"{rows}x{cols} patches of {size}x{size} pixels. " + (
        "The cut ../attention attends over." if size == HANDOFF_PATCH else
        "Bigger patches: fewer tokens, each holding more of the field." if size > HANDOFF_PATCH else
        "Smaller patches: more tokens, and one source can be split across several."
    )
    return WindowCut(
        name=f"patches{size}",
        title=f"{size}x{size} patches",
        starts=np.arange(rows * cols, dtype=np.int64),
        feats=patch_features(tiles),
        size=size,
        note=note,
        grid=(rows, cols),
        handoff=size == HANDOFF_PATCH,
    )


def rebuild_image(cut: WindowCut, feats_row: np.ndarray) -> np.ndarray:
    """One stream's patch features laid back out as the image, for the round-trip check."""
    rows, cols = cut.grid  # type: ignore[misc]
    p = feats_row.reshape(rows, cols, cut.size, cut.size)
    return p.transpose(0, 2, 1, 3).reshape(rows * cut.size, cols * cut.size)
