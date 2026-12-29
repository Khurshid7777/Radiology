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


@pytest.mark.parametrize("sizes, silent", [((400, 275, 220), False), ((400, 230, 220), True), ((400, 275, 180), True), ((900, 900, 180), True)])
def test_a_qrs_is_seen_in_three_leads(sizes, silent):
    v = _record(qrs=BEATS, noise=0.5).signal.astype(float)
    want = [*sizes, *[90] * 9]
    v = np.array([row * (w / _steepness(row)) for row, w in zip(v, want, strict=True)])
    assert (M._without_qrs(v, 500.0, LEADS)[0] > 0) == silent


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


def test_the_artefacts_are_of_the_size_of_a_qrs():
    c = _load("check")
    for seed in range(5):
        x = np.random.default_rng(0).normal(0, 4, (12, 5000))
        c.artefacts(x, [7], 500.0, np.random.default_rng(seed))
        assert _steepness(x[7]) > 250 and max(_steepness(x[i]) for i in range(12) if i != 7) < 60
