"""D452: a grid right along x and wrong along y passed at exactly the floor of confidence: a rate of 96 shown as 68."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

import ecgscan.pipeline as P
from ecgscan.geometry import grid as G


@pytest.mark.parametrize(("x", "y", "kept"), [(10.0, 10.0, True), (10.0, 9.35, True), (10.0, 8.6, True), (10.0, 8.4, False),
                                              (8.4, 10.0, False), (9.22, 5.59, False), (10.0, 35.3, False)])
def test_axes_that_differ_are_no_scale(x, y, kept):
    est = G.GridEstimate(x, y, 5.0, 5.0, "chroma", 0.3)
    got = G.on_square_paper(est)
    assert (got is est) is kept
    assert kept or (got.px_per_mm is None and got.confidence == 0.0)


@pytest.mark.parametrize("est", [G.GridEstimate(None, None, 0.0, 0.0, "gray", 0.0), G.GridEstimate(9.0, None, 1.0, 0.0, "gray", 0.0)])
def test_no_scale_stays_as_it_was(est):
    assert G.on_square_paper(est) is est


@pytest.mark.parametrize(("y", "taken"), [(9.9, True), (5.59, False), (35.3, False)])
def test_the_scanner_does_not_read_by_it(monkeypatch, y, taken):
    """Full confidence times 0.3 is the floor itself, which passes: the page must not be straightened by such a scale, and the
    5-mm lines are searched instead."""
    used, searched = [], []

    def rectify(img, *, raw_grid, **k):
        used.append(raw_grid)
        raise ValueError("far enough")
    monkeypatch.setattr(P, "estimate_grid", lambda img, **k: G.GridEstimate(10.0, y, 9.0, 9.0, "chroma", 1.0 if taken else 0.3))
    monkeypatch.setattr(P, "estimate_grid_tiled", lambda img, **k: None)
    monkeypatch.setattr(P, "without_four_for_five", lambda img, est: est)
    monkeypatch.setattr(P, "estimate_major_grid", lambda img, **k: searched.append(1))
    monkeypatch.setattr(P, "rectify", rectify)
    r = P.scan(cv2.imencode(".png", np.full((1900, 2700, 3), 245, np.uint8))[1].tobytes())
    assert r.status == "rejected" and bool(used) is taken and bool(searched) is not taken
