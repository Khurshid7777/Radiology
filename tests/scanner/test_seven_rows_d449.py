"""D449: a 6x2 page with a strip of lead II (seven rows) is named by its own curves, and no other seven rows are."""
from __future__ import annotations

import numpy as np
import pytest

from ecgscan.bench.render import RenderSpec, render_page
from ecgscan.layout import get_layout
from ecgscan.layout import six_rows as S
from ecgscan.pipeline import ScanDebug, scan

cv2 = pytest.importorskip("cv2")
FS, N = 500, 5000


def _leads(rate=72.0, seed=1):
    """Twelve leads that obey Einthoven and Goldberger, in mV."""
    t, r = np.arange(N) / FS, np.random.default_rng(seed)
    beats = np.arange(0.35, 10, 60 / rate)

    def wave(amp, at, width):
        return sum(amp * np.exp(-0.5 * ((t - b - at) / width) ** 2) for b in beats)
    one = wave(0.08, -0.16, 0.02) + wave(0.7, 0, 0.012) + wave(-0.15, 0.03, 0.01) + wave(0.2, 0.27, 0.05)
    two = wave(0.14, -0.16, 0.02) + wave(1.1, 0, 0.012) + wave(-0.1, 0.035, 0.01) + wave(0.3, 0.27, 0.05)
    out = {"I": one, "II": two, "III": two - one, "aVR": -(one + two) / 2, "aVL": one - two / 2, "aVF": two - one / 2}
    for k in range(6):
        out[f"V{k + 1}"] = wave(0.05, -0.16, 0.02) + wave(0.25 + 0.2 * k, 0, 0.012) + wave(-1.0 + 0.18 * k, 0.03, 0.012) + wave(0.3, 0.27, 0.05)
    return {k: v + r.normal(0, 0.004, N) for k, v in out.items()}


def _curves(strip="II", swap=None):
    """The seven rows of such a page as ``row_curves`` gives them, in mm."""
    mv, half = _leads(), N // 2
    rows = [np.concatenate([mv[a][:half], mv[b][half:]]) for a, b in get_layout("6x2+rhythm").rows] + [mv[strip]]
    if swap:
        rows[swap[0]], rows[swap[1]] = rows[swap[1]], rows[swap[0]]
    return np.array([S._level(10 * x[::5]) for x in rows])


def test_the_page_proves_itself():
    said, limbs, strip = S.seven_rows(_curves())
    assert said and limbs < 0.05 and strip < 0.02


@pytest.mark.parametrize("kw", [{"strip": "V1"}, {"strip": "III"}, {"swap": (0, 3)}, {"swap": (1, 6), "strip": "V2"}])
def test_another_strip_or_order_is_not_this_page(kw):
    assert not S.seven_rows(_curves(**kw))[0]


def test_each_half_of_the_proof_is_needed(monkeypatch):
    for limbs, strip, said in ((0.1, 0.1, True), (S.SEVEN_LIMBS, 0.1, False), (0.1, S.SEVEN_STRIP, False), (None, 0.1, False), (0.1, None, False)):
        monkeypatch.setattr(S, "_miss", lambda parts, e, a=limbs, b=strip: b if 6 in e[1] else a)
        assert S.seven_rows(np.zeros((7, 1000)))[0] is said


def _scan(layout):
    img, _ = render_page(_leads(), 500.0, get_layout(layout), RenderSpec(header=False, px_per_mm=10.0))
    debug = ScanDebug()
    return scan(cv2.imencode(".png", img)[1].tobytes(), debug=debug), debug


def test_the_scanner_reads_the_page_by_itself():
    """It took such a page for a "3x4 strip" and refused it: PAGE_INCOMPLETE (10 of 10 drawn sheets)."""
    r, debug = _scan("6x2+rhythm")
    assert debug.rows == 7 and r.status != "rejected" and r.layout.name == "6x2+rhythm"


def test_without_the_proof_it_is_refused_as_before(monkeypatch):
    import ecgscan.pipeline as P

    monkeypatch.setattr(P, "is_six_and_strip", lambda *a: False)
    r, _ = _scan("6x2+rhythm")
    assert r.status == "rejected"


@pytest.mark.parametrize(("speed", "said"), [(25.0, True), (25.9, True), (27.6, False), (32.4, False), (22.4, False), (50.0, True), (12.5, False), (None, False)])
def test_the_width_of_the_page_must_agree_with_its_scale(monkeypatch, speed, said):
    """A black grid measured a quarter too fine: the page was shown with a rate of 74 for 93."""
    from types import SimpleNamespace as NS

    monkeypatch.setattr(S, "frame_page", lambda *a: NS(implied_speed_mm_s=speed))
    monkeypatch.setattr(S, "_page_curves", lambda *a: np.zeros((7, 1000)))
    monkeypatch.setattr(S, "seven_rows", lambda c: (True, 0.0, 0.0))
    assert S.is_six_and_strip([0] * 7, None, None, 10.0, []) is said
