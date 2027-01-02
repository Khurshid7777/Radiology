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


@pytest.mark.parametrize(("share", "said"), [(0.14, False), (0.196, True)])
@pytest.mark.parametrize("name", ["gray", "chroma"])
def test_the_limit_and_the_channel(monkeypatch, name, share, said):
    """0.196 is the smaller share of the sheet shown as 78 for 98; the channel is the one the scale was read in."""
    asked = []
    real = G._coarse_channels

    def channels(img):
        return {k: np.full_like(v, 1.0 if k == name else 2.0) for k, v in real(img).items()}
    monkeypatch.setattr(G, "_coarse_channels", channels)
    monkeypatch.setattr(G, "_spectrum", lambda ch, axis: asked.append(float(ch.flat[0])) or np.ones(50))
    monkeypatch.setattr(G, "comb_scores", lambda *a, **k: np.array([2.0, 2.0 * share]))
    assert G._four_for_five(_paper(mm=(60, 40)), name, 11.0, 11.0) is said and set(asked) == {1.0}


@pytest.mark.parametrize(("channel", "wrong", "kept"), [("gray", True, False), ("chroma", True, False), ("gray", False, True), ("gray:5mm", True, True)])
def test_the_usual_comb_is_asked_too(monkeypatch, channel, wrong, kept):
    monkeypatch.setattr(G, "_four_for_five", lambda *a: wrong)
    est = G.GridEstimate(8.8, 8.8, 5.0, 5.0, channel, 0.6)
    got = G.without_four_for_five(_paper(mm=(60, 40)), est)
    assert (got is est) is kept and (kept or (got.px_per_mm is None and got.confidence == 0.0))
    none = G.GridEstimate(None, None, 0.0, 0.0, "gray", 0.0)
    assert G.without_four_for_five(_paper(mm=(60, 40)), none) is none


def test_the_scanner_does_not_take_such_a_scale(monkeypatch):
    """Whatever finds the scale of a clean page at 0.80, the page is not read by it."""
    import ecgscan.pipeline as P

    monkeypatch.setattr(P, "estimate_grid", lambda img, **k: G.GridEstimate(8.8, 8.8, 5.0, 5.0, "gray", 0.9))
    cv2 = pytest.importorskip("cv2")
    r = P.scan(cv2.imencode(".png", _paper())[1].tobytes())
    assert r.status == "rejected" and not (r.calibration and r.calibration.px_per_mm_x and abs(r.calibration.px_per_mm_x - 8.8) < 0.5)
