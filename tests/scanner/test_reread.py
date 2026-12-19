"""SD-203 B: the choice among re-readings (no truth: the most consistent one) and the switch."""
from __future__ import annotations

import copy

import numpy as np

from ecgscan.contract.models import STANDARD_LEADS, Trace
from ecgscan.pipeline import pipeline_config
from ecgscan.reread import agreement, choose, vary


def _with(res, wave_by_lead):
    leads = {k: Trace.from_array(v, start_s=0.0, fs=100.0, quality=0.9) for k, v in wave_by_lead.items()}
    return res.model_copy(update={"leads": leads})


def _bundle(rng, noise):
    t = np.arange(1000) / 100.0
    return {k: np.sin(2 * np.pi * (1 + i / 7) * t) + noise * rng.standard_normal(1000) for i, k in enumerate(STANDARD_LEADS[:6])}


def test_the_odd_reading_out_is_not_kept_and_the_consistent_variant_wins(result_factory):
    rng = np.random.default_rng(0)
    base = result_factory()
    good = _bundle(rng, 0.02)
    a = _with(base, {k: v + 1.5 * rng.standard_normal(1000) for k, v in good.items()})       # first reading: ruined
    b = _with(base, {k: v + 0.02 * rng.standard_normal(1000) for k, v in good.items()})
    c = _with(base, {k: v + 0.02 * rng.standard_normal(1000) for k, v in good.items()})
    assert agreement(b, c) > 0.95 > agreement(a, b)
    assert choose([a, b, c], min_agreement=0.8, margin=0.02) in (1, 2)


def test_without_a_consistent_pair_or_with_two_readings_the_first_stands(result_factory):
    rng = np.random.default_rng(1)
    base = result_factory()
    r = [_with(base, {k: rng.standard_normal(1000) for k in STANDARD_LEADS[:6]}) for _ in range(3)]
    assert choose(r, min_agreement=0.8, margin=0.02) == 0                   # nothing agrees
    assert choose(r[:2], min_agreement=0.0, margin=0.0) == 0                # two readings cannot tell


def test_vary_changes_size_and_brightness_only_as_asked():
    img = np.full((100, 200, 3), 128, np.uint8)
    assert vary(img, 1.0, 1.0) is img
    assert vary(img, 0.5, 1.0).shape[:2] == (50, 100)
    assert vary(img, 1.0, 2.0)[0, 0, 0] < 128


def test_the_switch_is_off_by_default():
    c = pipeline_config()["reread"]
    assert c["enabled"] is False and c["variants"] and copy.deepcopy(c)


def test_dewarp_leaves_a_flat_grid_alone_and_straightens_a_warped_one():
    import cv2

    from ecgscan.geometry.dewarp import dewarp, measure
    ppm = 10.0
    h, w = 600, 900
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def page(dx=0.0, dy=0.0):
        gx, gy = xx + dx, yy + dy
        img = np.full((h, w, 3), 255, np.uint8)
        line = ((gx % 50) < 2.0) | ((gy % 50) < 2.0)
        img[line] = (80, 80, 255)                           # a red 5-mm grid
        return cv2.GaussianBlur(img, (0, 0), 1.0)

    flat = dewarp(page(), ppm)
    assert not flat.applied and flat.drift_mm < 0.3
    wave = 12.0 * np.sin(2 * np.pi * yy / 400.0) * np.sin(2 * np.pi * xx / 600.0)      # up to 1.2 mm
    warped = page(wave, 0.6 * wave)
    before = measure(warped, ppm)[2]
    out = dewarp(warped, ppm, min_drift_mm=0.3)
    assert out.applied and measure(out.bgr, ppm)[2] < 0.6 * before
