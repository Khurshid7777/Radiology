"""D455: a beat on the join of the columns of a 6x2 page was lost: a sinus rhythm of 62 shown as 54 with a pause."""
from __future__ import annotations

import importlib

import numpy as np
import pytest

from cardiolens.layer1_ingestion.synthetic import generate_synthetic_ecg
from cardiolens.pipeline import run_pipeline

M = importlib.import_module("cardiolens.layer3_measure.measure")
FS = 500.0
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SIX_BY_TWO = {n: (0.0, 5.0) if i < 6 else (5.0, 10.0) for i, n in enumerate(LEADS)}


def _page(beats, *, blank=(0.0, 0.0), windows=SIX_BY_TWO):
    """Narrow beats at ``beats`` (s); ``blank``: seconds lost before and after every join, flat as the digitiser leaves them."""
    t = np.arange(5000) / FS
    x = np.zeros((12, 5000))
    for i, n in enumerate(LEADS):
        for b in beats:
            x[i] += 1000 * np.exp(-0.5 * ((t - b) / 0.015) ** 2)
        a, z = windows.get(n, (0.0, 10.0))
        x[i, (t < a) | (t >= z)] = 0.0
        x[i, (t >= z - blank[0]) & (t < z)] = 0.0
        x[i, (t >= a) & (t < a + (blank[1] if a else 0))] = 0.0
    return x


def _put(beats, found, windows=SIX_BY_TWO, **kw):
    return [round(r / FS, 2) for r in M._beats_at_joins(_page(beats, windows=windows, **kw), LEADS, windows,
                                                        np.array([int(b * FS) for b in found]), FS)]


@pytest.mark.parametrize("at", [4.95, 4.98, 5.0, 5.02, 5.05])
def test_a_beat_cut_by_the_join_is_put_back(at):
    beats = [round(at + 0.9 * k, 3) for k in range(-5, 6) if 0.1 < at + 0.9 * k < 9.9]
    got = _put(beats, [b for b in beats if b != at], blank=(0.03, 0.02))
    assert len(got) == 1 and got[0] == pytest.approx(at, abs=0.05)


def test_nothing_left_of_it_puts_it_midway():
    beats = [0.5 + 0.9 * k for k in range(11) if k != 5]
    assert _put(beats, beats) == [5.0]


@pytest.mark.parametrize("case", ["away", "three", "near but off", "covered", "no gap", "few", "strip", "file"])
def test_where_no_beat_is_put(case):
    even = [0.5 + 0.9 * k for k in range(11)]
    windows = SIX_BY_TWO
    beats = [b for i, b in enumerate(even) if i != 5]
    if case == "away":                                   # a pause in the middle of a column
        beats = [b for i, b in enumerate(even) if i != 2]
    elif case == "three":                                # an interval of three: no one beat fills it
        beats = [b for i, b in enumerate(even) if i not in (5, 6)]
    elif case == "near but off":                         # the beat would have stood 0.2 s from the join, on the paper
        beats = [round(b - 0.2, 2) for i, b in enumerate(even) if i != 5]
    elif case == "no gap":
        beats = even
    elif case == "few":
        beats = [3.2, 4.1, 5.9]
    elif case in ("covered", "strip"):                   # II runs through: it would show the beat
        windows = SIX_BY_TWO | {"II": (0.0, 10.0)}
        if case == "strip":
            windows = {k: v for k, v in windows.items() if k != "II"}
    elif case == "file":
        windows = {}
    assert _put(beats, beats, windows) == []


def test_every_join_of_a_page_of_four_columns():
    windows = {n: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, n in enumerate(LEADS)}
    even = [0.5 + 0.5 * k for k in range(19)]
    beats = [b for b in even if b not in (2.5, 7.5)]
    assert _put(beats, beats, windows) == [2.5, 7.5]


def _sheet(at, *, blank=(0.06, 0.04)):
    sig = generate_synthetic_ecg(heart_rate_bpm=60.0, noise_uv=3.0)
    beats = [round(at + 0.95 * k, 3) for k in range(-5, 6) if 0.15 < at + 0.95 * k < 9.85]
    sig.signal = (_page(beats, blank=blank) + np.random.default_rng(0).normal(0, 2.0, (12, 5000))).astype("float32")
    sig.provenance.digitized, sig.provenance.lead_windows = True, dict(SIX_BY_TWO)
    return sig


def test_the_rate_of_the_page_is_right(monkeypatch):
    sig = _sheet(4.98)
    m = run_pipeline(sig, mode="A").measurements
    assert m.heart_rate_bpm == pytest.approx(63.2, abs=1.0) and m.max_rr_ms < 1100
    assert any("D455" in n for n in m.notes) and any(abs(r / FS - 4.98) < 0.06 for r in m.r_peaks_recovered)
    monkeypatch.setattr(M, "JOIN_BEAT", False)
    off = run_pipeline(_sheet(4.98), mode="A").measurements
    assert off.heart_rate_bpm < 58 or off.max_rr_ms > 1700, "the case does not test the rule"


def test_a_recording_is_not_touched(monkeypatch):
    monkeypatch.setattr(M, "_beats_at_joins", lambda *a: pytest.fail("asked of a recording"))
    run_pipeline(generate_synthetic_ecg(heart_rate_bpm=63.0), mode="A")
