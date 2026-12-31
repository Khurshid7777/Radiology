"""D424: on a digitised page pacing is named by the many-lead spikes only when the QRS is wide."""
import numpy as np
import pytest

from cardiolens import pipeline
from cardiolens.contracts.signal import Provenance, SignalRepresentation
from cardiolens.pipeline import SAID_PACED_QRS_MIN_MS, run_pipeline

FS = 500
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def _record(qrs_ms: float, digitized: bool, pacemaker: bool | None = None) -> SignalRepresentation:
    """Regular beats at 60/min; every beat opens with a one-sample spike that all the leads see."""
    n = 10 * FS
    t = np.arange(n) / FS
    x = np.zeros(n)
    for beat in np.arange(0.6, 9.6, 1.0):
        x += 1000 * np.exp(-0.5 * ((t - beat) / (qrs_ms / 1000 / 5)) ** 2) + 250 * np.exp(-0.5 * ((t - beat - 0.32) / 0.05) ** 2)
        x[int((beat - qrs_ms / 2000) * FS)] += 900
    gains = (0.6, 1.0, 0.4, -0.8, 0.3, 0.7, 0.5, 0.8, 1.1, 1.2, 1.0, 0.8)
    sig = np.stack([g * x for g in gains]).astype(np.float32)
    prov = Provenance(digitized=True, lead_windows=dict.fromkeys(LEADS, (0.0, 10.0)),
                      notes=["calibration: speed=25 (user) gain=10 (user)"]) if digitized else Provenance()
    rep = SignalRepresentation(signal=sig, sampling_rate_hz=float(FS), lead_names=list(LEADS), duration_s=10.0,
                               source="image" if digitized else "file", provenance=prov)
    rep.context.pacemaker = pacemaker
    return rep


def _with_qrs(monkeypatch, qrs_ms):
    """The width the measurement gives, set by hand; also what the measurement was told about spikes."""
    real, told = pipeline.measure, []

    def fake(*a, **kw):
        told.append(list(kw["pacing_spikes_s"]))
        m = real(*a, **kw)
        m.intervals.qrs_ms = qrs_ms
        return m

    monkeypatch.setattr(pipeline, "measure", fake)
    return told


@pytest.mark.parametrize("qrs_ms, named", [(None, False), (80.0, False), (SAID_PACED_QRS_MIN_MS - 1, False),
                                           (SAID_PACED_QRS_MIN_MS, True), (180.0, True)])
def test_a_page_is_paced_only_with_a_wide_qrs(monkeypatch, qrs_ms, named):
    _with_qrs(monkeypatch, qrs_ms)
    assert ("paced_rhythm" in run_pipeline(_record(90, True), mode="A").findings.codes()) is named


@pytest.mark.parametrize("qrs_ms", [80.0, 180.0])
def test_a_digital_record_keeps_its_spikes_at_any_width(monkeypatch, qrs_ms):
    told = _with_qrs(monkeypatch, qrs_ms)
    assert "paced_rhythm" in run_pipeline(_record(90, False), mode="A").findings.codes()
    assert told[0]                                        # the measurement still hears of the spikes


@pytest.mark.parametrize("qrs_ms", [None, 80.0])
def test_a_digital_record_is_paced_by_the_many_lead_path_alone(monkeypatch, qrs_ms):
    """18247, 15234: digital paced records named by this path only, with the QRS measured under 120 ms."""
    _with_qrs(monkeypatch, qrs_ms)
    monkeypatch.setattr(pipeline, "pacing_spike_ratio", lambda sig: 0.0)
    assert "paced_rhythm" in run_pipeline(_record(90, False), mode="A").findings.codes()


def test_the_measurement_of_a_page_still_hears_of_spikes(monkeypatch):
    """Without them a paced QRS of 244 ms was measured as 91 ms (21578, 12x1) and the pacing was lost."""
    told = _with_qrs(monkeypatch, 80.0)
    run_pipeline(_record(90, True), mode="A")
    assert told[0]


def test_the_doctors_yes_still_works_on_a_narrow_page(monkeypatch):
    _with_qrs(monkeypatch, 80.0)
    codes = run_pipeline(_record(90, True, pacemaker=True), mode="A").findings.codes()
    assert "pacemaker_said" in codes and "paced_rhythm" not in codes


def test_the_doctors_yes_on_a_wide_page_keeps_one_name(monkeypatch):
    _with_qrs(monkeypatch, 180.0)
    codes = [f.code for f in run_pipeline(_record(90, True, pacemaker=True), mode="A").findings.findings]
    assert codes.count("paced_rhythm") == 1 and "pacemaker_said" not in codes
