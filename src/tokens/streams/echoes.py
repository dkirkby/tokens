"""Audio stream: the echo clips from ../attention (PLAN.md section 2.3).

Vendored from ../attention/src/attention/domains/echoes.py at commit 12811e0,
unchanged. This tool re-cuts the raw stream at other frame and patch sizes
(features.py, tokenizers/windows.py); at 0.2 s frames and 8x8 patches it must
reproduce that tool's X exactly, which tests/test_stage1.py checks.
"""

from __future__ import annotations

import numpy as np

from .base import Batch, Spec

SPEC = Spec(name="echoes", domain="audio", classes=("flute", "clarinet", "organ", "brass"), layout="seq", shape=(16,))

SR = 8000
SLOT = 1600  # 0.2 s per frame
N_FRAMES = SPEC.shape[0]
N_SOURCES = (4, 6)
DELAY = (3, 10)  # frames from a note to its echo
AMP = (0.5, 0.8)
ECHO_GAIN = (0.25, 0.4)
NOISE = 0.01
# Overtone amplitudes for harmonics 1-5, one recipe per class in SPEC.classes order.
TIMBRES = (
    np.array([1.0, 0.05, 0.03, 0.0, 0.0]),  # flute: almost a pure tone
    np.array([1.0, 0.0, 0.7, 0.0, 0.5]),  # clarinet: odd overtones
    np.array([1.0, 0.8, 0.0, 0.6, 0.0]),  # organ: octave overtones
    np.array([1.0, 0.8, 0.7, 0.6, 0.5]),  # brass: all of them
)

_t = np.arange(SLOT) / SR
_env = np.minimum(_t / 0.01, 1.0) * np.exp(-_t / 0.06)  # one envelope for every sound: timbre is overtones only
_win = np.hanning(SLOT)
_freqs = np.fft.rfftfreq(SLOT, 1 / SR)
_f0_band = (_freqs >= 240) & (_freqs <= 520)  # where the notes' fundamentals lie (C4-B4)
_use = (_freqs >= 100) & (_freqs <= 3000)
MIN_GAP = 2  # semitones between any two notes' pitch classes in a clip


def sound(midi: float, amp: float, harmonics: np.ndarray) -> np.ndarray:
    f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0)
    h = np.arange(1, harmonics.size + 1)
    return amp * _env * (harmonics[:, None] * np.sin(2 * np.pi * f0 * h[:, None] * _t)).sum(0)


def features(frames: np.ndarray) -> np.ndarray:
    """[..., 16, SLOT] -> [..., 16, 8]: pitch, harmonic profile, energy, centroid.

    Generic frame descriptors, the same for any sound, that keep pitch and
    timbre apart:
    - pitch: the strongest peak in the fundamental band as a point on the pitch
      circle (cos, sin of its pitch class), scaled by how much of the band's
      power it holds, so silence sits near the centre;
    - harmonic profile: the level of harmonics 2-5 relative to that peak (log);
    - log energy and log spectral centroid.
    Chroma alone (the first version) mixed them: odd overtones spread a note's
    chroma onto other pitch classes, so a pure echo matched pure notes best.
    """
    power = np.abs(np.fft.rfft(frames * _win, axis=-1)) ** 2
    band = np.where(_f0_band, power, 0.0)
    k0 = band.argmax(-1)
    p0 = np.take_along_axis(power, k0[..., None], -1)[..., 0]
    f0 = _freqs[k0]
    voicing = p0 / (band.sum(-1) + 1e-12)
    angle = 2 * np.pi * (12 * np.log2(f0 / 440.0)) / 12
    pitch = voicing[..., None] * np.stack([np.cos(angle), np.sin(angle)], -1)
    harm = []
    for h in range(2, 6):
        kh = np.clip(np.round(h * k0).astype(np.int64), 2, power.shape[-1] - 3)
        win = np.stack([np.take_along_axis(power, (kh + o)[..., None], -1)[..., 0] for o in (-2, -1, 0, 1, 2)], -1)
        harm.append(0.5 * np.log10(1e-4 + win.max(-1) / (p0 + 1e-12)))
    energy = np.log(1e-6 + (frames**2).mean(-1))
    sp = power[..., _use]
    centroid = np.log2((sp * _freqs[_use]).sum(-1) / (sp.sum(-1) + 1e-12) + 1.0)
    return np.concatenate([pitch, np.stack(harm, -1), energy[..., None], centroid[..., None]], -1).astype(np.float32)


def _spaced_pitches(k: int, rng: np.random.Generator) -> np.ndarray:
    """k distinct pitch classes, any two at least MIN_GAP semitones apart on the circle."""
    while True:
        pcs = rng.choice(12, k, replace=False)
        d = np.abs(pcs[:, None] - pcs[None, :])
        d = np.minimum(d, 12 - d) + 12 * np.eye(k, dtype=np.int64)
        if d.min() >= MIN_GAP:
            return pcs


def generate(n: int, rng: np.random.Generator, payload: bool = False) -> Batch:
    frames = rng.normal(0.0, NOISE, (n, N_FRAMES, SLOT))
    label = rng.integers(0, len(TIMBRES), n)
    target = np.zeros(n, dtype=np.int64)
    source = np.zeros(n, dtype=np.int64)
    onset_of = np.full((n, N_FRAMES), -1, dtype=np.int64)  # which note starts in each frame (-1: none)
    echo_of = np.full((n, N_FRAMES), -1, dtype=np.int64)  # which note's echo lands in each frame
    pitch = np.zeros((n, N_SOURCES[1]), dtype=np.int64)
    timbre = np.zeros((n, N_SOURCES[1]), dtype=np.int64)
    for i in range(n):
        k = rng.integers(N_SOURCES[0], N_SOURCES[1] + 1)
        pcs = _spaced_pitches(k, rng)  # distinct pitches, so a pitch names one note
        tim = rng.integers(0, len(TIMBRES), k)
        tim[0] = label[i]  # note 0 makes the target's echo
        d0 = rng.integers(DELAY[0], DELAY[1] + 1)
        s0 = rng.integers(0, N_FRAMES - d0)
        t0 = s0 + d0
        onsets = [s0]
        free = [f for f in range(N_FRAMES) if f not in (s0, t0)]
        onsets += list(rng.choice(free, k - 1, replace=False))
        echoes = [t0]
        for j in range(1, k):
            ok = [d for d in range(DELAY[0], DELAY[1] + 1) if onsets[j] + d != t0]
            echoes.append(onsets[j] + int(rng.choice(ok)))  # may fall past the end of the clip
        for j in range(k):
            midi = 60 + pcs[j]
            amp = rng.uniform(*AMP)
            frames[i, onsets[j]] += sound(midi, amp, TIMBRES[tim[j]])
            onset_of[i, onsets[j]] = j
            if echoes[j] < N_FRAMES:
                frames[i, echoes[j]] += sound(midi, amp * rng.uniform(*ECHO_GAIN), np.array([1.0]))
                echo_of[i, echoes[j]] = j
        target[i], source[i] = t0, s0
        pitch[i, :k], timbre[i, :k] = pcs, tim
    extra = {"source": source, "onset_of": onset_of, "echo_of": echo_of, "pitch": pitch, "timbre": timbre}
    if payload:
        extra["wave"] = frames.reshape(n, -1).astype(np.float32)
    return Batch(feats=features(frames), target=target, label=label, extra=extra)


def evidence(b: Batch) -> np.ndarray:
    """[n, tokens] mask of the tokens that decide the label: the note that made the target's echo."""
    mask = np.zeros(b.feats.shape[:2], dtype=bool)
    mask[np.arange(len(mask)), b.extra["source"]] = True
    return mask
