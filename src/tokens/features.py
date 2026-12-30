"""Per-token features for the continuous streams, at any frame or patch size.

A continuous stream has no vocabulary: no two frames of sound and no two
patches of sky are ever the same piece, so there is no table to look a token
up in. What a token carries is a handful of **measurements**, and the
embedding is a projection of those (PLAN.md section 5.3). That is the contrast
Act 2 is built on; the destination, an n x d array X, is the same either way.

The audio descriptors are ../attention's, parameterised by frame length rather
than fixed at its 0.2 s: the window, the FFT bins and the fundamental band all
follow the frame. At 0.2 s this reproduces that tool's features exactly, which
tests/test_stage1.py checks against the vendored original.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .streams import astro as astro_mod
from .streams import echoes as echoes_mod

F0_BAND = (240.0, 520.0)  # where the notes' fundamentals lie (C4-B4)
USE_BAND = (100.0, 3000.0)  # the band the spectral centroid is taken over
N_HARMONICS = 4  # harmonics 2..5


@lru_cache(maxsize=None)
def _frame_setup(samples: int, sample_rate: int):
    win = np.hanning(samples)
    freqs = np.fft.rfftfreq(samples, 1 / sample_rate)
    f0_band = (freqs >= F0_BAND[0]) & (freqs <= F0_BAND[1])
    use = (freqs >= USE_BAND[0]) & (freqs <= USE_BAND[1])
    return win, freqs, f0_band, use


def frame_features(frames: np.ndarray, sample_rate: int = echoes_mod.SR) -> np.ndarray:
    """[..., samples] -> [..., 8]: pitch on the circle, harmonics 2-5, energy, centroid.

    Generic frame descriptors that keep pitch and timbre apart, whatever the
    frame length: the strongest peak in the fundamental band as a point on the
    pitch circle scaled by how much of the band's power it holds (so silence
    sits near the centre), the levels of harmonics 2-5 relative to that peak,
    log energy and log spectral centroid.
    """
    samples = frames.shape[-1]
    win, freqs, f0_band, use = _frame_setup(samples, sample_rate)
    power = np.abs(np.fft.rfft(frames * win, axis=-1)) ** 2
    band = np.where(f0_band, power, 0.0)
    k0 = band.argmax(-1)
    p0 = np.take_along_axis(power, k0[..., None], -1)[..., 0]
    f0 = freqs[k0]
    voicing = p0 / (band.sum(-1) + 1e-12)
    angle = 2 * np.pi * (12 * np.log2(np.maximum(f0, 1e-9) / 440.0)) / 12
    pitch = voicing[..., None] * np.stack([np.cos(angle), np.sin(angle)], -1)
    harm = []
    for h in range(2, 2 + N_HARMONICS):
        kh = np.clip(np.round(h * k0).astype(np.int64), 2, power.shape[-1] - 3)
        w = np.stack([np.take_along_axis(power, (kh + o)[..., None], -1)[..., 0] for o in (-2, -1, 0, 1, 2)], -1)
        harm.append(0.5 * np.log10(1e-4 + w.max(-1) / (p0 + 1e-12)))
    energy = np.log(1e-6 + (frames**2).mean(-1))
    sp = power[..., use]
    centroid = np.log2((sp * freqs[use]).sum(-1) / (sp.sum(-1) + 1e-12) + 1.0)
    return np.concatenate([pitch, np.stack(harm, -1), energy[..., None], centroid[..., None]], -1).astype(np.float32)


def patch_features(patches: np.ndarray) -> np.ndarray:
    """[..., size, size] -> [..., size*size]: asinh(pixels / 10), the stretch astronomers display with."""
    flat = patches.reshape(*patches.shape[:-2], -1)
    return np.arcsinh(flat / astro_mod.STRETCH).astype(np.float32)


def feature_names(kind: str, size: int) -> tuple[str, ...]:
    """What each feature of a token is, for the view that lists them."""
    if kind == "audio":
        return ("pitch cos", "pitch sin", "harmonic 2", "harmonic 3", "harmonic 4", "harmonic 5", "log energy", "log centroid")
    return tuple(f"pixel {r + 1},{c + 1}" for r in range(size) for c in range(size))
