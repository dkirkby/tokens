"""Stage 5: the map's projection, which Act 3 re-fits in the browser.

The browser cannot use a projection shipped in the snapshot, because the table
on screen may be random, edited or stepped. So both sides compute it, and these
tests pin the Python one: the goldens then pin the browser against it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tokens.embed import map2

DATA = Path(__file__).resolve().parents[1] / "frontend" / "public" / "data"


def test_at_two_dimensions_nothing_is_projected_away():
    rows = np.array([[1.0, 2.0], [3.0, -1.0], [-2.0, 0.5]])
    xy, kept = map2(rows)
    assert kept == 1.0
    # the coordinates are the embedding's own, centred
    assert np.allclose(xy, rows - rows.mean(0))


def test_the_projection_keeps_the_biggest_directions():
    rng = np.random.default_rng(0)
    # a cloud that is wide in two directions and thin in the rest
    base = rng.standard_normal((200, 2)) * np.array([5.0, 3.0])
    rows = np.concatenate([base, rng.standard_normal((200, 3)) * 0.01], axis=1)
    xy, kept = map2(rows)
    assert xy.shape == (200, 2)
    assert kept > 0.99


def test_the_points_are_centred():
    rng = np.random.default_rng(1)
    xy, _ = map2(rng.standard_normal((50, 7)) + 10.0)
    assert np.allclose(xy.mean(0), 0.0, atol=1e-9)


def test_the_kept_share_is_a_share():
    rng = np.random.default_rng(2)
    for d in (3, 5, 9, 16):
        _, kept = map2(rng.standard_normal((80, d)))
        assert 0.0 < kept <= 1.0


def test_the_kept_share_falls_as_dimensions_are_added():
    rng = np.random.default_rng(3)
    rows = rng.standard_normal((300, 16))
    shares = [map2(rows[:, :d])[1] for d in (3, 6, 12, 16)]
    assert shares == sorted(shares, reverse=True)


def test_the_sign_is_pinned_so_two_runs_agree():
    """An eigenvector is defined up to its sign; the browser must get ours."""
    rng = np.random.default_rng(4)
    rows = rng.standard_normal((60, 6))
    a, _ = map2(rows)
    b, _ = map2(rows.copy())
    assert np.array_equal(a, b)
    # and the convention is the one scikit-learn uses, checked on the components
    centered = rows - rows.mean(0)
    evals, evecs = np.linalg.eigh(np.cov(centered, rowvar=False))
    order = np.argsort(evals)[::-1][:2]
    for j, col in enumerate(order):
        v = evecs[:, col]
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        assert np.allclose(centered @ v, a[:, j])


@pytest.mark.parametrize("domain,cut", [("text", "words"), ("dna", "codons")])
def test_a_shipped_table_projects_to_a_spread_out_map(domain, cut):
    """A degenerate projection would make Act 3's map one blob."""
    dom = json.loads((DATA / f"{domain}.json").read_text())
    tok = next(t for t in dom["tokenizations"] if t["name"] == cut)
    for d_s, table in tok["embedding"]["trained"].items():
        xy, kept = map2(np.asarray(table))
        assert xy.shape == (tok["vocab_size"], 2)
        # both axes carry real spread, and the map is not a line
        sx, sy = xy.std(0)
        assert sx > 0 and sy > 0
        assert sy / sx > 0.05, f"{domain}/{cut} d={d_s} is nearly one-dimensional"
        assert 0.0 < kept <= 1.0
