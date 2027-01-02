"""D450: the 5-mm comb on a black grid settled on four squares: 0.80 of the scale, a rate of 98 shown as 78."""
from __future__ import annotations

import numpy as np
import pytest

from ecgscan.geometry import grid as G


def _paper(ppm=11.0, minor=150, major=60, mm=(260, 180)):
    img = np.full((int(mm[1] * ppm), int(mm[0] * ppm), 3), 248, np.uint8)
    for axis, n in ((1, mm[0]), (0, mm[1])):
        for k in range(n):
            a = int(round(k * ppm))
            line = (slice(None), slice(a, a + 2)) if axis else (slice(a, a + 2), slice(None))
            img[line] = np.minimum(img[line], major if k % 5 == 0 else minor)
    return img


@pytest.mark.parametrize("minor", [150, 230])
def test_four_squares_taken_for_five_are_known(minor):
    img = _paper(minor=minor)
    assert G._four_for_five(img, "gray", 0.8 * 11, 0.8 * 11)
    assert not G._four_for_five(img, "gray", 11.0, 11.0)


def test_both_axes_must_say_so():
    img = _paper()
    assert not G._four_for_five(img, "gray", 0.8 * 11, 11.0) and not G._four_for_five(img, "gray", 11.0, 0.8 * 11)


@pytest.mark.parametrize(("factor", "taken"), [(1.0, True), (0.8, False)])
def test_such_a_scale_is_not_taken(monkeypatch, factor, taken):
    monkeypatch.setattr(G, "_square", lambda *a, **k: (11.0 * factor, 11.0 * factor, 1.2, "gray"))
    got = G.estimate_major_grid(_paper())
    assert (got is not None) is taken
    if taken:
        assert got.px_per_mm == pytest.approx(11.0)
