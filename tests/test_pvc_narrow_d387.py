"""D387 / D388: a premature beat the PVC rule would call PVC is not a PVC when its QRS is as narrow as the dominant beat's
and alike in shape (12-lead records, and only under a narrow dominant QRS < 120 ms — D388)."""

import numpy as np
import pytest

import cardiolens.arrhythmia.beats as B
from cardiolens.contracts.signal import SignalRepresentation

FS = 500.0
TWELVE = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _record(odd_kind, leads=TWELVE, n=12, rr=0.8):
    """Sinus beats every ``rr`` s; beat 6 comes 35 % early with a pause after it and is either a narrow beat of
    another polarity mix (``narrow``: same width, partly alike) or a wide one (``wide``)."""
    t = np.arange(int((n * rr + 1.0) * FS)) / FS
    times = [0.5 + i * rr for i in range(n)]
    times[6] -= 0.35 * rr
    x = np.zeros((len(leads), t.size))
    for i, b in enumerate(times):
        for j in range(len(leads)):
            sign = -0.6 if leads[j] in ("II", "V1", "V5") else 1.0
            if i == 6 and odd_kind == "wide":
                x[j] += 900 * sign * np.exp(-((t - b) / 0.045) ** 2) - 400 * sign * np.exp(-((t - b - 0.06) / 0.04) ** 2)
            elif i == 6 and odd_kind == "narrow":
                # same QRS, a different P/ST around it (+-100 ms differs, +-50 ms alike)
                x[j] += 1000 * sign * np.exp(-((t - b) / 0.025) ** 2) - 300 * np.exp(-((t - b + 0.085) / 0.04) ** 2)
            else:
                x[j] += 1000 * sign * np.exp(-((t - b) / 0.025) ** 2)
    sig = SignalRepresentation(signal=x.astype(np.float32), sampling_rate_hz=FS, lead_names=list(leads),
                               duration_s=t.size / FS, source="wfdb")
    return sig, [int(b * FS) for b in times]


def test_the_rule_is_off_and_needs_a_narrow_dominant_qrs():
    assert B.PVC_NARROW_SKIP is False and B.PVC_NARROW_QRS_MAX_MS == 120.0      # D388 not accepted


def test_a_wide_premature_beat_stays_a_pvc(monkeypatch):
    monkeypatch.setattr(B, "PVC_NARROW_SKIP", True)
    sig, rp = _record("wide")
    assert 6 in B.detect_pvc_beats(sig, rp, FS, 90.0)


def test_a_narrow_alike_premature_beat_is_not_a_pvc(monkeypatch):
    sig, rp = _record("narrow")
    monkeypatch.setattr(B, "PVC_NARROW_SKIP", False)
    assert 6 in B.detect_pvc_beats(sig, rp, FS, 90.0)           # the old rule calls it PVC (shape +-100 ms differs)
    monkeypatch.setattr(B, "PVC_NARROW_SKIP", True)
    assert 6 not in B.detect_pvc_beats(sig, rp, FS, 90.0)


def test_a_two_lead_holter_keeps_the_old_rule(monkeypatch):
    monkeypatch.setattr(B, "PVC_NARROW_SKIP", True)
    sig, rp = _record("narrow", leads=["II", "V1"])
    assert 6 in B.detect_pvc_beats(sig, rp, FS, 90.0)


@pytest.mark.parametrize(("width", "expect"), [(0.012, True), (0.03, False)])
def test_width_measure(width, expect):
    t = np.arange(int(0.2 * FS)) / FS
    tmpl = np.exp(-((t - 0.1) / 0.012) ** 2)
    beat = np.exp(-((t - 0.1) / width) ** 2)
    ratio = B._qrs_width(beat, FS) / B._qrs_width(tmpl, FS)
    assert (ratio <= B.PVC_NARROW_WIDTH_MAX) is expect


def test_under_a_wide_dominant_qrs_or_without_one_the_old_rule_holds(monkeypatch):
    """D388: bundle-branch block / IVCD (QRS >= 120 ms) or an unmeasured QRS — a PVC is no wider than the dominant beat."""
    monkeypatch.setattr(B, "PVC_NARROW_SKIP", True)
    sig, rp = _record("narrow")
    for qrs in (120.0, 150.0, None):
        assert 6 in B.detect_pvc_beats(sig, rp, FS, qrs)
