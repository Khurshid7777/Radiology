"""D438: an artefact in one or two leads does not hide a standstill: a QRS shows in several leads at once."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

M = sys.modules["cardiolens.layer3_measure.measure"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
QRS = np.array([700, 1100, 500, -900, 200, 800, -600, -900, 500, 900, 1100, 900.0])
P_WAVE = np.array([80, 130, 60, -100, 30, 90, 60, 50, 50, 60, 60, 60.0])
BEATS = [0.6 + 0.8 * k for k in range(12)]


def _record(qrs=(), p=(), noisy=(), noise=4.0):
    t = np.arange(5000) / 500
    v = np.random.default_rng(1).normal(0, noise, (12, 5000))
    for at in qrs:
        v += np.outer(QRS, np.exp(-0.5 * ((t - at) / 0.012) ** 2)) + np.outer(QRS * 0.25, np.exp(-0.5 * ((t - at - 0.3) / 0.045) ** 2))
    for at in p:
        v += np.outer(P_WAVE, np.exp(-0.5 * ((t - at) / 0.025) ** 2))
    for n, lead in enumerate(noisy):
        for at in np.arange(0.3 + 0.35 * n, 10, 1.1):                      # an electrode that moves
            v[lead] += 900 * np.where(t >= at, np.exp(-(t - at) / 0.2), 0)
    sig = SignalRepresentation(signal=v.astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    sig.patient.age_years = 60
    return sig


def _said(sig):
    r = P.run_pipeline(sig, mode="A")
    return r, [a.code for a in r.safety.alerts]


NAMES = {"no_ecg_signal", "rhythm_unread", "poor_quality_signal"}


@pytest.mark.parametrize("noisy", [(11,), (6,), (6, 11), (8, 9)])
@pytest.mark.parametrize("first", [0, 1])
def test_artefacts_in_chest_leads_do_not_hide_a_standstill(noisy, first):
    r, alerts = _said(_record(qrs=BEATS[:first], p=[b - 0.16 for b in BEATS], noisy=noisy))
    assert alerts and "пульс" in " ".join(a.label_ru for a in r.safety.alerts)
    assert r.measurements.heart_rate_bpm is None and not r.findings.codes() - NAMES


def test_silence_at_the_end_beside_a_noisy_lead():
    assert "ventricular_pause" in _said(_record(qrs=BEATS[:7], noisy=(11,)))[1]


@pytest.mark.parametrize("noisy", [(), (11,), (6, 11)])
def test_living_beats_with_noisy_leads_are_left_alone(noisy, monkeypatch):
    on = _said(_record(qrs=BEATS, p=[b - 0.16 for b in BEATS], noisy=noisy))[0]
    monkeypatch.setattr(M, "NO_QRS_SEVERAL", False)
    off = _said(_record(qrs=BEATS, p=[b - 0.16 for b in BEATS], noisy=noisy))[0]
    assert on.measurements.no_qrs_s is None and on.measurements.model_dump_json() == off.measurements.model_dump_json()
    assert [f.model_dump_json() for f in on.findings.findings] == [f.model_dump_json() for f in off.findings.findings]


def _steepness(row):
    from scipy.signal import butter, sosfiltfilt

    y = sosfiltfilt(butter(2, [8, 40], btype="band", fs=500, output="sos"), row)
    v = np.lib.stride_tricks.sliding_window_view(y, 60)
    return float(np.percentile(v.max(-1) - v.min(-1), 97))


@pytest.mark.parametrize("sizes, silent", [((400, 275, 220), False), ((400, 230, 220), True), ((400, 275, 180), True), ((900, 900, 180), True),
                                           ((400, 275, 208), False), ((400, 275, 192), True)])
def test_a_qrs_is_seen_in_three_leads(sizes, silent):
    v = _record(qrs=BEATS, noise=0.5).signal.astype(float)
    want = [*sizes, *[90] * 9]
    v = np.array([row * (w / _steepness(row)) for row, w in zip(v, want, strict=True)])
    assert (M._without_qrs(v, 500.0, LEADS)[0] > 0) == silent


@pytest.mark.parametrize("chest", [3, 4])
def test_three_living_chest_leads_are_enough(chest):
    sig = _record(p=[b - 0.16 for b in BEATS], noisy=(6,))
    sig.signal[6 + chest:] = 0
    assert M._without_qrs(sig.signal, 500.0, LEADS)[0] > 0


@pytest.mark.parametrize("stay", [(1, 10), (0, 1, 2), (1, 6, 7, 10)])
def test_leads_that_end_half_way_leave_the_rate(stay):
    """II and V5 went on, ten rows were empty from the fifth second: "no QRS for 5 s" at 75 a minute."""
    sig = _record(qrs=[b for b in BEATS])
    sig.signal *= 0.35                                      # small enough that the third of the leads left is under 200
    off = [i for i in range(12) if i not in stay]
    sig.signal[off, 2500:] = 0
    r, alerts = _said(sig)
    assert r.measurements.no_qrs_s is None and "rhythm_unread" not in alerts and 70 <= r.measurements.heart_rate_bpm <= 80


def test_a_page_of_columns_given_as_a_recording():
    sig = _record(qrs=BEATS)
    v = np.zeros_like(sig.signal)
    for c in range(4):
        v[3 * c:3 * c + 3, 1250 * c:1250 * (c + 1)] = 0.35 * sig.signal[3 * c:3 * c + 3, 1250 * c:1250 * (c + 1)]
    v[1] = 0.35 * sig.signal[1]
    sig.signal = v
    assert _said(sig)[0].measurements.no_qrs_s is None


def test_six_moving_leads_are_enough():
    sig = _record(p=[b - 0.16 for b in BEATS], noisy=(11,))
    sig.signal[[0, 2, 3, 4, 5, 6]] = 0                      # II and V2-V6 are left
    assert M._without_qrs(sig.signal, 500.0, LEADS)[0] > 0
    sig.signal[7] = 0
    assert M._without_qrs(sig.signal, 500.0, LEADS)[0] == 0


def test_the_limb_leads_alone_are_read_as_before(monkeypatch):
    """One electrode that moves is seen in several limb leads at once: two or three of them prove nothing."""
    sig = _record(qrs=BEATS, noise=0.5)
    v = sig.signal[:6].astype(float)
    v = np.array([row * (w / _steepness(row)) for row, w in zip(v, (190, 90, 90, 90, 90, 90), strict=True)])
    assert M._without_qrs(v, 500.0, LEADS[:6])[0] == 0


# --- the tools of the acceptance


def _load(name):
    spec = importlib.util.spec_from_file_location(f"noisy_lead_{name}", Path(__file__).parents[1] / "tools" / "noisy_lead_check" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(al, codes=("rhythm_unread",)):
    return {"db": "x", "name": "e", **{f"{m} {w}": {"al": al, "codes": list(codes)} for m in ("all", "first", "tail") for w in ("old", "new")}}


def test_the_score():
    s = _load("score")
    good, silent, named = _row(["rhythm_unread"]), _row([]), _row(["rhythm_unread"], ["sinus_rhythm"])
    assert s.score_erased([good] * 100, "erased")["accepted"]
    assert not s.score_erased([good] * 94 + [silent] * 6, "erased")["accepted"] and s.score_erased([good] * 94 + [silent] * 6, "noisy")["accepted"]
    assert not s.score_erased([good] * 89 + [silent] * 11, "noisy")["accepted"]
    assert not s.score_erased([good] * 99 + [named], "erased")["accepted"] and s.score_erased([good] * 399 + [named], "erased")["accepted"]
    assert not s.score_erased([], "erased")["accepted"] and not s.score_erased([good, {"db": "x", "name": "e", "error": "boom"}], "noisy")["accepted"]
    assert s.score_alarms([{"name": "a", "same": True}])["accepted"] and not s.score_alarms([{"name": "a", "same": False}])["accepted"]
    assert not s.score_alarms([])["accepted"]
    assert not s.score_alarms([{"name": "a", "same": True}] * 8 + [{"name": "b", "error": "boom"}] * 2)["accepted"]
    rest = [{"db": "x", "name": str(i), "spoke": False} for i in range(5000)]
    was = {"db": "x", "spoke": True, "old": {"al": ["rhythm_unread"]}, "new": {"al": ["rhythm_unread"]}}
    two = [{**was, "name": "a"}, {**was, "name": "b"}]
    assert not s.score_real([*rest, *two], {"x a": ["false"], "x b": ["false"]})["accepted"]
    assert s.score_real([*rest, *two], {"x a": ["true"], "x b": ["true"]})["accepted"]


def test_the_artefacts_are_of_the_size_of_a_qrs():
    c = _load("check")
    for seed in range(5):
        x = np.random.default_rng(0).normal(0, 4, (12, 5000))
        c.artefacts(x, [7], 500.0, np.random.default_rng(seed))
        assert _steepness(x[7]) > 250 and max(_steepness(x[i]) for i in range(12) if i != 7) < 60
