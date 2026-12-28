"""D434: a tachycardia above 200/min was read at half its rate (the detector takes no beat within 0.3 s of the last)."""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

M = sys.modules["cardiolens.layer3_measure.measure"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
R = np.array([500, 900, 400, -700, 100, 650, -300, -500, 600, 1200, 1300, 1000.0])


def _draw(peaks, p_uv=0.0, t_uv=0.18, between=None):
    t, v = np.arange(5000), np.random.default_rng(1).normal(0, 4, (12, 5000))
    for i in range(12):
        for p in peaks:
            v[i] += R[i] * np.exp(-0.5 * ((t - p) / 8) ** 2) + t_uv * R[i] * np.exp(-0.5 * ((t - p - 75) / 18) ** 2)
            v[i] += p_uv * R[i] * np.exp(-0.5 * ((t - p + 70) / 11) ** 2)
        for p in ([] if between is None else between):                                   # another wave halfway: wider, other leads
            v[i] += 0.8 * abs(R[11 - i]) * np.exp(-0.5 * ((t - p) / 22) ** 2)
    return v


def _record(v):
    sig = SignalRepresentation(signal=v, sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    sig.patient.age_years = 40
    return sig


def _peaks(rate):
    return np.arange(100, 4950, 500 * 60 / rate).round().astype(int)


@pytest.mark.parametrize("rate", [205, 215, 240])
def test_the_lost_half_comes_back_and_the_tachycardia_is_named(monkeypatch, rate):
    v, out = _draw(_peaks(rate)), {}
    for on in (False, True):
        monkeypatch.setattr(M, "HALVED_RATE", on)
        out[on] = P.run_pipeline(_record(v), mode="A")
    assert out[False].measurements.heart_rate_bpm == pytest.approx(rate / 2, abs=3)          # the fault itself
    assert out[True].measurements.heart_rate_bpm == pytest.approx(rate, abs=4)
    codes = out[True].findings.codes()
    assert "supraventricular_tachycardia" in codes and not codes & {"sinus_tachycardia", "short_qt", "atrial_flutter"}


@pytest.mark.parametrize("rate", [60, 100, 120, 150, 190])
def test_a_rate_the_detector_can_read_is_left_alone(rate):
    peaks = _peaks(rate)
    out, n = M._undo_halved_rate(_draw(peaks, p_uv=0.15 if rate <= 120 else 0.0), peaks, 500.0)
    assert n == 0 and out is peaks


def test_another_wave_between_the_beats_is_not_a_beat():
    peaks = _peaks(110)
    mid = [int((a + b) / 2) for a, b in itertools.pairwise(peaks)]
    assert M._undo_halved_rate(_draw(peaks, between=mid), peaks, 500.0)[1] == 0


def test_a_few_extra_beats_are_not_a_halved_rate():
    peaks = _peaks(110)
    some = np.sort(np.r_[peaks, (peaks[2] + peaks[3]) // 2, (peaks[8] + peaks[9]) // 2])
    assert M._undo_halved_rate(_draw(some), peaks, 500.0)[1] == 0
    assert M._undo_halved_rate(_draw(peaks), peaks[:4], 500.0)[1] == 0


def test_a_flat_record_does_not_fail():
    peaks = _peaks(110)
    assert M._undo_halved_rate(np.zeros((12, 5000)), peaks, 500.0)[1] == 0


def test_a_single_hole_left_in_the_fast_rhythm_is_filled():
    every = _peaks(212)
    found = np.delete(every[::2], 5)                                     # every second beat, and one more of them missing
    out, n = M._undo_halved_rate(_draw(every), found, 500.0)
    assert n and np.diff(out).max() < 1.3 * np.median(np.diff(out))


def _page(v, windows):
    v = v.copy()
    for i, name in enumerate(LEADS):
        keep = np.zeros(v.shape[1], bool)
        keep[int(windows[name][0] * 500):int(windows[name][1] * 500)] = True
        v[i][~keep] = 0
    sig = _record(v)
    sig.provenance.lead_windows, sig.provenance.digitized = windows, True
    return sig


COLUMNS = {n: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, n in enumerate(LEADS)}
STRIP = {**COLUMNS, "II": (0.0, 10.0)}


@pytest.mark.parametrize("windows", [STRIP, {n: (0.0, 10.0) for n in LEADS}])
def test_on_a_page_with_a_rhythm_strip_too(monkeypatch, windows):
    out = {}
    for on in (False, True):
        monkeypatch.setattr(M, "HALVED_RATE", on)
        out[on] = P.run_pipeline(_page(_draw(_peaks(210)), windows), mode="A")
    assert out[False].measurements.heart_rate_bpm == pytest.approx(105, abs=3)
    assert out[True].measurements.heart_rate_bpm == pytest.approx(210, abs=4)
    assert "supraventricular_tachycardia" in out[True].findings.codes()


@pytest.mark.parametrize("rate", [70, 105, 130, 190])
def test_a_slower_page_does_not_change(monkeypatch, rate):
    out = []
    for on in (False, True):
        monkeypatch.setattr(M, "HALVED_RATE", on)
        r = P.run_pipeline(_page(_draw(_peaks(rate), p_uv=0.12 if rate < 150 else 0.0), STRIP), mode="A")
        out.append((r.measurements.model_dump_json(), sorted(r.findings.codes())))
    assert out[0] == out[1]


def test_columns_that_see_t_waves_do_not_double_the_rate():
    peaks = _peaks(105)
    t_waves = peaks[:-1] + 143
    v = _draw(peaks, between=t_waves)
    assert M._undo_halved_page(v[1:2], peaks, np.sort(np.r_[peaks, t_waves]), 500.0)[1] == 0
    assert M._undo_halved_page(v[1:2], peaks, peaks, 500.0)[1] == 0


@pytest.mark.parametrize("rate,named", [(150, True), (190, False)])
def test_flutter_waves_are_not_the_beats_of_a_faster_rhythm(rate, named):
    """A regular rate above half the fastest flutter leaves no room for 2:1."""
    from cardiolens.layer4_findings import rules

    assert rules.FLUTTER_NEEDS_2TO1
    r = P.run_pipeline(_record(_draw(_peaks(rate))), mode="A")
    assert named or "atrial_flutter" not in r.findings.codes()


def test_the_acceptance_is_scored_by_the_written_rules():
    import importlib.util
    from pathlib import Path

    f = Path(P.__file__).parents[2] / "tools" / "halved_check" / "score.py"
    spec = importlib.util.spec_from_file_location("hscore", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    def row(name, old, new, counted, svt=False, normal=False, acted=False, same=None, **kw):
        a, b = ({"hr": x * 6.0, "n": x, "codes": [], "al": []} for x in (old, new))
        return {"name": name, "db": "x", "dx": [], "svt": svt, "normal": normal, "old": a, "new": b, "counted": counted,
                "acted": acted, "same": old == new if same is None else same, **kw}
    good = ([row(f"h{i}", 17, 35, 35, svt=True, acted=True) for i in range(9)] + [row("h9", 17, 17, 35, svt=True)]
            + [row(f"n{i}", 12, 12, 12, normal=True) for i in range(50)])
    assert m.score(good, wrong=set())["accepted"]
    assert not m.score([*good, row("n", 12, 24, 12, normal=True, acted=True)], wrong=set())["accepted"]
    assert not m.score([*good, row("q", 12, 12, 12, same=False)], wrong=set())["accepted"]
    assert not m.score(good, wrong={"h0"})["accepted"]                                   # 1 of 9 wrong to the eye
    assert not m.score([*good, {"name": "e", "db": "x", "dx": [], "svt": True, "normal": False, "error": "x"}],
                       wrong=set())["accepted"]
    lost = row("a", 17, 35, 35, acted=True)
    lost["old"]["al"] = ["ventricular_fibrillation"]
    assert m.score([*good, lost], wrong=set())["alerts lost"] == [("a", ["ventricular_fibrillation"])]
    assert not m.score([*good, lost], wrong=set(), true_alert={"a"})["accepted"]
