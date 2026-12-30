"""Image stream: the sky field from ../attention (PLAN.md section 2.4).

Vendored from ../attention/src/attention/domains/astro.py at commit 12811e0,
unchanged. This tool re-cuts the raw stream at other frame and patch sizes
(features.py, tokenizers/windows.py); at 0.2 s frames and 8x8 patches it must
reproduce that tool's X exactly, which tests/test_stage1.py checks.
"""

from __future__ import annotations

import numpy as np

from .base import Batch, Spec

SPEC = Spec(name="astro", domain="image", classes=("star", "galaxy"), layout="grid", shape=(4, 4))

PATCH = 8
SEEING = (0.6, 2.0)  # PSF sigma, pixels
NOISE = 1.0  # per-pixel sky noise sigma
STAR_FLUX = (300.0, 600.0)
GAL_FLUX = (100.0, 800.0)
GAL_SIGMA = (2.0, 3.5)  # intrinsic major-axis sigma of the bright galaxies
GAL_AXIS_RATIO = (0.4, 1.0)
TARGET_FLUX = (150.0, 250.0)
TARGET_GAL_SIGMA = (0.6, 1.2)  # intrinsic sigma of a target galaxy (round)
COSMIC_PEAK = (100.0, 800.0)  # brightest pixel of a cosmic-ray hit
N_COSMIC = (0, 4)
STRETCH = 10.0  # features are asinh(pixels / STRETCH), as astronomers display images; None for raw pixels

EMPTY, STAR, GALAXY, TARGET, COSMIC = 0, 1, 2, 3, 4

_c = np.arange(PATCH) - (PATCH - 1) / 2
_DX, _DY = np.meshgrid(_c, _c, indexing="xy")  # [8, 8]


def _gaussians(flux, cxx, cxy, cyy):
    """Render N Gaussians with covariances [[cxx, cxy], [cxy, cyy]] -> [N, 8, 8]."""
    det = cxx * cyy - cxy**2
    ixx, ixy, iyy = cyy / det, -cxy / det, cxx / det
    q = (ixx[:, None, None] * _DX**2 + 2 * ixy[:, None, None] * _DX * _DY + iyy[:, None, None] * _DY**2)
    return flux[:, None, None] / (2 * np.pi * np.sqrt(det))[:, None, None] * np.exp(-0.5 * q)


def generate(n: int, rng: np.random.Generator, payload: bool = False) -> Batch:
    """payload: keep the raw pixels (always kept here; they are small)."""
    rows, cols = SPEC.shape
    ntok = rows * cols
    seeing = rng.uniform(*SEEING, n)
    s2 = seeing**2

    # Slot contents: one target, 1-2 bright stars, 2-10 galaxies, 0-4 cosmic rays, the rest empty.
    kind = np.zeros((n, ntok), dtype=np.int64)
    target = rng.integers(0, ntok, n)
    n_star = rng.integers(1, 3, n)
    n_gal = rng.integers(2, 11, n)
    n_cr = rng.integers(N_COSMIC[0], N_COSMIC[1] + 1, n)
    for i in range(n):
        others = np.delete(np.arange(ntok), target[i])
        rng.shuffle(others)
        kind[i, others[: n_star[i]]] = STAR
        a, b = n_star[i], n_star[i] + n_gal[i]
        kind[i, others[a:b]] = GALAXY
        kind[i, others[b : b + n_cr[i]]] = COSMIC
        kind[i, target[i]] = TARGET
    label = rng.integers(0, 2, n)  # 0 star, 1 galaxy

    patches = rng.normal(0.0, NOISE, (n, ntok, PATCH, PATCH))
    for slot in range(ntok):
        k = kind[:, slot]
        flux = np.zeros(n)
        cxx = s2.copy()
        cyy = s2.copy()
        cxy = np.zeros(n)

        star = k == STAR
        flux[star] = rng.uniform(*STAR_FLUX, star.sum())

        gal = k == GALAXY
        m = gal.sum()
        sig = rng.uniform(*GAL_SIGMA, m)
        ratio = rng.uniform(*GAL_AXIS_RATIO, m)
        theta = rng.uniform(0, np.pi, m)
        a2, b2 = sig**2, (ratio * sig) ** 2
        c, s = np.cos(theta), np.sin(theta)
        flux[gal] = rng.uniform(*GAL_FLUX, m)
        cxx[gal] += a2 * c**2 + b2 * s**2
        cyy[gal] += a2 * s**2 + b2 * c**2
        cxy[gal] += (a2 - b2) * c * s

        tgt = k == TARGET
        flux[tgt] = rng.uniform(*TARGET_FLUX, tgt.sum())
        is_gal = tgt & (label == 1)
        extra = rng.uniform(*TARGET_GAL_SIGMA, is_gal.sum()) ** 2
        cxx[is_gal] += extra
        cyy[is_gal] += extra

        on = (k != EMPTY) & (k != COSMIC)
        patches[on, slot] += _gaussians(flux[on], cxx[on], cxy[on], cyy[on])

        # A cosmic ray: one bright pixel anywhere in the patch, half the time a
        # two-pixel streak. Not convolved with the PSF.
        cr = np.flatnonzero(k == COSMIC)
        y0, x0 = rng.integers(0, PATCH, (2, cr.size))
        peak = rng.uniform(*COSMIC_PEAK, cr.size)
        patches[cr, slot, y0, x0] += peak
        streak = rng.random(cr.size) < 0.5
        horizontal = rng.random(cr.size) < 0.5
        dy, dx = (~horizontal).astype(int), horizontal.astype(int)
        y1, x1 = np.clip(y0 + dy, 0, PATCH - 1), np.clip(x0 + dx, 0, PATCH - 1)
        patches[cr[streak], slot, y1[streak], x1[streak]] += peak[streak] * rng.uniform(0.3, 1.0, streak.sum())

    pixels = patches.reshape(n, ntok, PATCH * PATCH).astype(np.float32)
    feats = pixels if STRETCH is None else np.arcsinh(pixels / STRETCH).astype(np.float32)
    return Batch(feats=feats, target=target, label=label, extra={"kind": kind, "seeing": seeing, "pixels": pixels})


def image(feats_row: np.ndarray) -> np.ndarray:
    """Reassemble one example's [16, 64] patch features into its 32x32 image."""
    rows, cols = SPEC.shape
    p = feats_row.reshape(rows, cols, PATCH, PATCH)
    return p.transpose(0, 2, 1, 3).reshape(rows * PATCH, cols * PATCH)


def evidence(b: Batch) -> np.ndarray:
    """[n, tokens] mask of the tokens that decide the label: the reference stars."""
    return b.extra["kind"] == STAR
