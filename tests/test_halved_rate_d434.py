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
        for p in between or []:                                   # another wave halfway: wider, other leads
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
