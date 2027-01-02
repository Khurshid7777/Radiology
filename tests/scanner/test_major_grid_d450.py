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
    assert G._four_for_five(img, 0.8 * 11, 0.8 * 11)
    assert not G._four_for_five(img, 11.0, 11.0)


def test_both_axes_must_say_so():
    img = _paper()
    assert not G._four_for_five(img, 0.8 * 11, 11.0) and not G._four_for_five(img, 11.0, 0.8 * 11)


@pytest.mark.parametrize(("factor", "taken"), [(1.0, True), (0.8, False)])
def test_such_a_scale_is_not_taken(monkeypatch, factor, taken):
    monkeypatch.setattr(G, "_square", lambda *a, **k: (11.0 * factor, 11.0 * factor, 1.2, "gray"))
    got = G.estimate_major_grid(_paper())
    assert (got is not None) is taken
    if taken:
        assert got.px_per_mm == pytest.approx(11.0)


@pytest.mark.parametrize(("shares", "said"), [((0.75, 0.75), True), ((0.06, 0.06), False), ((0.9, 0.06), False), ((0.06, 0.9), False), ((-1.0, 0.9), False)])
def test_the_limit_and_the_channel(monkeypatch, shares, said):
    """0.75 is the least share of a wrong scale, 0.06 the greatest of a right one; grey alone is asked."""
    asked, left = [], list(shares)
    real = G._coarse_channels
    monkeypatch.setattr(G, "_coarse_channels", lambda img: {k: np.full_like(v, 1.0 if k == "gray" else 2.0) for k, v in real(img).items()})
    monkeypatch.setattr(G, "_spectrum", lambda ch, axis: asked.append(float(ch.flat[0])) or np.ones(50))
    monkeypatch.setattr(G, "comb_scores", lambda *a, **k: np.array([2.0, 2.0 * left.pop(0)]))
    assert G._four_for_five(_paper(mm=(60, 40)), 11.0, 11.0) is said and set(asked) == {1.0}


@pytest.mark.parametrize("channel", ["gray", "chroma"])
@pytest.mark.parametrize("wrong", [True, False])
def test_the_usual_comb_is_asked_too(monkeypatch, channel, wrong):
    monkeypatch.setattr(G, "_four_for_five", lambda *a: wrong)
    est = G.GridEstimate(8.8, 8.8, 5.0, 5.0, channel, 0.6)
    got = G.without_four_for_five(_paper(mm=(60, 40)), est)
    assert (got is est) is not wrong and (not wrong or (got.px_per_mm is None and got.confidence == 0.0))
    none = G.GridEstimate(None, None, 0.0, 0.0, "gray", 0.0)
    assert G.without_four_for_five(_paper(mm=(60, 40)), none) is none


@pytest.mark.parametrize(("x", "y", "confidence"), [(8.8, 8.8, 0.9), (8.8, 8.7, 0.31)])
@pytest.mark.parametrize("wrong", [True, False])
def test_the_scanner_does_not_take_such_a_scale(monkeypatch, x, y, confidence, wrong):
    """The page is straightened by no such scale, confident or just over the floor; the
    same scale that is right still is: without the call in ``pipeline.py``, or with it after the scale is taken, this fails."""
    import cv2

    import ecgscan.pipeline as P

    used, searched = [], []

    def rectify(img, *, raw_grid, **k):
        used.append(raw_grid.px_per_mm)
        raise ValueError("far enough")
    monkeypatch.setattr(P, "estimate_grid", lambda img, **k: G.GridEstimate(x, y, 5.0, 5.0, "gray", confidence))
    monkeypatch.setattr(P, "estimate_grid_tiled", lambda img, **k: None)
    monkeypatch.setattr(P, "estimate_major_grid", lambda img, **k: searched.append(1))
    monkeypatch.setattr(G, "_four_for_five", lambda *a: wrong)
    monkeypatch.setattr(P, "rectify", rectify)
    r = P.scan(cv2.imencode(".png", _paper())[1].tobytes())
    assert r.status == "rejected" and bool(used) is not wrong
    assert bool(searched) is wrong, "the 5-mm lines are searched after a refusal, and only then"
    assert all(u == pytest.approx(8.8, abs=0.1) for u in used)


@pytest.mark.parametrize("better", [0, 1])
def test_the_image_the_scale_was_read_from_is_asked(monkeypatch, better):
    """A dark page is flattened first; the better of the two reads is kept, and that image is the one to ask."""
    import cv2

    import ecgscan.pipeline as P

    dark = (_paper().astype(np.float32) * 0.35).astype(np.uint8)
    seen, asked = [], []

    def estimate(img, **k):
        seen.append(img)
        return G.GridEstimate(8.8, 8.8, 5.0, 5.0, "gray", 0.7 if len(seen) - 1 == better else 0.5)      # 0: the flattened page, 1: the photo itself
    monkeypatch.setattr(P, "estimate_grid", estimate)
    monkeypatch.setattr(P, "without_four_for_five", lambda img, est: asked.append(img) or G.GridEstimate(None, None, 0.0, 0.0, "gray", 0.0))
    monkeypatch.setattr(P, "estimate_grid_tiled", lambda img, **k: None)
    monkeypatch.setattr(P, "estimate_major_grid", lambda img, **k: None)
    P.scan(cv2.imencode(".png", dark)[1].tobytes())
    assert len(seen) >= 2 and seen[0] is not seen[1], "the page was not flattened: the case is not tested"
    assert asked[0] is seen[better]
