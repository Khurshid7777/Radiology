"""D437: seconds without a wave of the size of a QRS in any lead: no beats, no rhythm, and the pulse is asked for."""
from __future__ import annotations

import sys

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

M = sys.modules["cardiolens.layer3_measure.measure"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
QRS = np.array([700, 1100, 500, -900, 200, 800, -600, -900, 500, 900, 1100, 900.0])
P_WAVE = np.array([80, 130, 60, -100, 30, 90, 60, 50, 50, 60, 60, 60.0])


def _record(qrs=(), p=(), broad=(), fs=500, seconds=10.0, noise=4.0, size=1.0, leads=12, digitized=False):
    t = np.arange(int(seconds * fs)) / fs
    v = np.random.default_rng(1).normal(0, noise, (12, len(t)))

    def g(at, s):
        return np.exp(-0.5 * ((t - at) / s) ** 2)
    for at in qrs:
        v += size * (np.outer(QRS, g(at, 0.012) - 0.15 * g(at + 0.035, 0.012)) + np.outer(QRS * 0.25, g(at + 0.3, 0.045)))
    for at in p:
        v += np.outer(P_WAVE, g(at, 0.025))
    for at in broad:
        v += np.outer(QRS * 0.6, g(at, 0.11))
    sig = SignalRepresentation(signal=v[:leads].astype(np.float32), sampling_rate_hz=float(fs), lead_names=LEADS[:leads],
                               duration_s=seconds, source="wfdb")
    sig.patient.age_years, sig.provenance.digitized = 60, digitized
    return sig


def _said(sig):
    r = P.run_pipeline(sig, mode="A")
    return r, [a.code for a in r.safety.alerts]


BEATS = [0.6 + 0.8 * k for k in range(12)]
RHYTHMS = {"sinus_rhythm", "sinus_bradycardia", "sinus_tachycardia", "atrial_fibrillation", "wide_rhythm_unclear", "paced_rhythm"}


@pytest.mark.parametrize("fs", [250, 500, 1000])
@pytest.mark.parametrize("first", [0, 1])
def test_p_waves_over_a_standstill_are_no_rhythm(fs, first):
    """One QRS and nine seconds of P waves were "sinus rhythm 87/min"."""
    r, alerts = _said(_record(qrs=BEATS[:first], p=[b - 0.16 for b in BEATS], fs=fs))
    assert alerts == ["rhythm_unread"] and "пульс" in r.safety.alerts[0].label_ru
    assert r.measurements.heart_rate_bpm is None and not r.findings.codes() & RHYTHMS
    assert r.measurements.no_qrs_s >= 8.0


def test_the_broad_waves_of_a_dying_ventricle_are_not_a_missing_signal():
    r, alerts = _said(_record(broad=[1.0 + 1.6 * k for k in range(6)]))
    assert alerts and r.measurements.heart_rate_bpm is None


def test_silence_after_the_last_beat_is_a_pause():
    r, alerts = _said(_record(qrs=BEATS[:7]))
    assert "ventricular_pause" in alerts and r.measurements.max_rr_ms >= 3500
    assert 70 <= r.measurements.heart_rate_bpm <= 80              # what was read before it stays


def test_silence_before_the_first_beat_is_a_pause():
    assert "ventricular_pause" in _said(_record(qrs=BEATS[5:]))[1]


def test_a_rhythm_that_stops_with_p_waves_going_on():
    r, alerts = _said(_record(qrs=BEATS[:6], p=[b - 0.16 for b in BEATS]))
    assert set(alerts) & {"ventricular_pause", "rhythm_unread"}
    assert max(r.measurements.r_peaks_samples or [0]) <= (BEATS[5] + 0.1) * 500


def test_an_ordinary_and_a_low_voltage_record_are_left_alone(monkeypatch):
    for size in (1.0, 0.33):                                    # 0.33: the largest QRS is under 0.4 mV
        on = P.run_pipeline(_record(qrs=BEATS, p=[b - 0.16 for b in BEATS], size=size), mode="A")
        monkeypatch.setattr(M, "NO_QRS", False)
        off = P.run_pipeline(_record(qrs=BEATS, p=[b - 0.16 for b in BEATS], size=size), mode="A")
        monkeypatch.setattr(M, "NO_QRS", True)
        assert on.measurements.no_qrs_s is None and on.measurements.model_dump_json() == off.measurements.model_dump_json()
        assert [f.model_dump_json() for f in on.findings.findings] == [f.model_dump_json() for f in off.findings.findings]
        assert [a.code for a in on.safety.alerts] == [a.code for a in off.safety.alerts]


def test_two_and_a_half_seconds_are_not_a_standstill():
    beats = [b for b in BEATS if not 3.9 < b < 5.5]             # 0.6 ... 3.8, 6.2 ...: 2.4 s
    r, alerts = _said(_record(qrs=beats))
    assert r.measurements.no_qrs_s is None and "ventricular_pause" not in alerts


def test_two_leads_with_small_complexes_are_beats():
    """Two leads show 0.2 mV and no more: twelve leads with that and nothing larger do not occur in a living rhythm."""
    v = _record(qrs=BEATS, size=0.17)
    assert M._without_qrs(v.signal[:2], 500.0)[0] == 0
    assert M._without_qrs(v.signal, 500.0)[0] >= 9


def test_one_p_wave_in_a_pause_does_not_take_the_rate_away(monkeypatch):
    sig = _record(qrs=BEATS[:4] + BEATS[9:], p=[5.0])
    marks = np.array([round(b * 500) for b in [*BEATS[:4], 5.0, *BEATS[9:]]])
    monkeypatch.setattr(M, "_recover_missed_qrs", lambda s, rp, fs, notes: (marks, 0))
    m = M.measure(sig)
    assert m.n_beats == 7 and m.max_rr_ms >= 4000


def test_p_waves_beside_an_artefact_are_no_beats_either():
    """The artefact cuts the silence: two seconds before it are too short to count, their P waves are no beats all the same."""
    sig = _record(p=[b - 0.16 for b in BEATS])
    sig.signal[8, 1200:1500] += np.concatenate([np.linspace(0, 900, 20), np.linspace(900, 0, 280)]).astype(np.float32)
    r, alerts = _said(sig)
    assert alerts and not r.findings.codes() & RHYTHMS and len(r.measurements.r_peaks_samples) <= 1


def test_a_photo_without_a_trace_raises_no_alert():
    sig = _record(digitized=True)
    r, alerts = _said(sig)
    assert not alerts and r.measurements.no_qrs_s is None


def test_fibrillation_named_already_is_not_said_twice(monkeypatch):
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (True, [{}]))
    monkeypatch.setattr(P, "vf_is_harmonic", lambda *a, **k: False)
    _, alerts = _said(_record())
    assert alerts == ["ventricular_fibrillation"]


@pytest.mark.parametrize("seconds, asked", [(2.5, False), (4.0, True), (6.0, True)])
def test_a_short_strip(seconds, asked):
    assert ("rhythm_unread" in _said(_record(broad=[0.5, 1.6], seconds=seconds))[1]) == asked
