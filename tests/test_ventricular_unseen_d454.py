"""D454: ventricular rhythms that went by without an alert: runs small in II or no faster than the rhythm beside them, VF for a part
of the record, a fast wide rhythm behind the quality gate. Synthetic records only."""
from __future__ import annotations

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.arrhythmia.vf import even_beats, vf_window_share
from cardiolens.arrhythmia.wide_runs import wide_run_finding, wide_runs
from cardiolens.contracts.features import Intervals, Measurements
from cardiolens.contracts.findings import Evidence, Finding, FindingSet
from cardiolens.layer1_ingestion.synthetic import generate_synthetic_ecg

FS = 500.0
AXIS = np.array([-0.25, 0.15, 0.4, 0.05, -0.3, 0.3, 1.5, 1.6, 1.4, -1.2, -1.1, -0.9])     # of a wide beat, mV: small in II, tall in V1


def _record(strange=(), *, rr=0.60, n=16, leads=slice(None), wide=True):
    """Narrow beats every ``rr`` s; those numbered in ``strange`` are wide ones of another axis."""
    sig = generate_synthetic_ecg(heart_rate_bpm=60.0, noise_uv=5.0)
    t = np.arange(sig.signal.shape[1]) / FS
    x = np.random.default_rng(1).normal(0, 4.0, sig.signal.shape)
    own = np.array([0.6, 1.0, 0.5, -0.8, 0.2, 0.7, -0.8, -1.0, 0.5, 1.2, 1.2, 1.0])
    at, r = [], 0.45
    for k in range(n):
        at.append(r)
        r += rr
    at = [a for a in at if a < 9.6]
    for k, a in enumerate(at):
        odd = k in strange
        h = AXIS if odd else own
        rows = h.copy()
        if odd and leads != slice(None):                            # the other leads show the usual beat
            rows[:] = own
            rows[leads] = h[leads]
        for q in range(12):
            strange_here = odd and wide and (leads == slice(None) or q in range(12)[leads])
            late = (q % 4 - 1.5) * (0.018 if strange_here else 0.002)      # the leads do not peak at once, least of all in a wide beat

            away = np.abs(t - a - late)
            x[q] += rows[q] * 1000 * (np.clip(1 - away / 0.085, 0, None) if strange_here else np.exp(-0.5 * (away / 0.018) ** 2))
        x += (own * 0.2)[:, None] * 1000 * np.exp(-0.5 * ((t - a - 0.25) / 0.045) ** 2) * (not odd)
    sig.signal = x.astype("float32")
    return sig, [int(a * FS) for a in at]


def test_a_run_no_faster_than_the_rhythm_is_seen():
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    (start, n, rate), = wide_runs(sig.signal, rp, FS, 84.0)
    assert n == 5 and 100 <= rate <= 107 and start == pytest.approx(rp[6] / FS, abs=0.06)


def test_beats_the_detector_lost_are_found_in_the_other_leads():
    sig, rp = _record({6, 7, 8, 9}, rr=0.55)
    (_, n, _), = wide_runs(sig.signal, [r for i, r in enumerate(rp) if i not in {7, 8}], FS, 84.0)
    assert n == 4


@pytest.mark.parametrize("case", ["two", "slow", "narrow", "one lead", "three leads", "none", "every other"])
def test_what_is_no_run(case):
    sig, rp = {"two": lambda: _record({6, 7}), "slow": lambda: _record({5, 6, 7, 8}, rr=0.66),
               "narrow": lambda: _record({6, 7, 8, 9}, wide=False), "one lead": lambda: _record({6, 7, 8, 9}, leads=slice(6, 7)),
               "three leads": lambda: _record({6, 7, 8, 9}, leads=slice(6, 9)), "none": lambda: _record(),
               "every other": lambda: _record({3, 5, 7, 9, 11})}[case]()
    assert wide_runs(sig.signal, rp, FS, 84.0) == []


def test_records_it_cannot_judge():
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    assert wide_runs(sig.signal[:5], rp, FS, 84.0) == [] and wide_runs(sig.signal, rp[:3], FS, 84.0) == []
    assert wide_runs(sig.signal, [], FS) == [] and wide_runs(np.zeros((12, 5000)), rp, FS) == []
    half = sig.signal.copy()
    half[:7] = 0.0                                                  # five living leads
    assert wide_runs(half, rp, FS, 84.0) == []


def test_a_mostly_wide_strip_is_judged_by_its_narrowest_beats():
    sig, rp = _record(set(range(3, 14)), rr=0.58)
    assert max(n for _, n, _ in wide_runs(sig.signal, rp, FS, 140.0)) >= 9


def test_the_words_follow_the_rate():
    slow, fast = wide_run_finding([(5.7, 5, 105)]), wide_run_finding([(1.0, 3, 130), (7.5, 5, 168)])
    assert "ускоренный желудочковый ритм" in slow.label_ru and "неустойчивая ЖТ" in fast.label_ru and "5 подряд, ~168/мин" in fast.label_ru
    assert slow.critical and "tezlashgan" in slow.label_uz and "beqaror" in fast.label_uz


# ---- the pipeline -------------------------------------------------------------------------------------------------

def test_the_run_raises_the_alert():
    sig, _ = _record({6, 7, 8, 9, 10}, rr=0.58)
    r = P.run_pipeline(sig, mode="A")
    assert "ventricular_tachycardia" in r.findings.codes() and "ventricular_tachycardia" in {a.code for a in r.safety.alerts}


@pytest.mark.parametrize("how", ["child", "pacemaker", "digitized", "off"])
def test_where_the_run_rule_keeps_silent(monkeypatch, how):
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    if how == "child":
        sig.patient.age_years = 14.0
    elif how == "pacemaker":
        sig.context.pacemaker = True
    elif how == "digitized":
        sig.provenance.digitized = True
    else:
        monkeypatch.setattr(P, "WIDE_RUNS", False)
    fs, m = FindingSet(findings=[]), Measurements(r_peaks_samples=rp, intervals=Intervals(qrs_ms=84.0))
    P._wide_runs(sig, FS, m, fs, [])
    assert not fs.findings


@pytest.mark.parametrize("code", sorted(P._D454_SILENT))
def test_a_rhythm_already_named_is_left_alone(code):
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    fs = FindingSet(findings=[Finding(code=code, group="rhythm", label_ru="", label_uz="", confidence=0.5)])
    P._wide_runs(sig, FS, Measurements(r_peaks_samples=rp, intervals=Intervals(qrs_ms=84.0)), fs, [])
    assert [f.code for f in fs.findings] == [code]


def test_beats_are_counted_at_the_rate_they_were_found_at():
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    fs = FindingSet(findings=[])
    P._wide_runs(sig, 250.0, Measurements(r_peaks_samples=[r // 2 for r in rp], intervals=Intervals(qrs_ms=84.0)), fs, [])
    assert fs.by_code("ventricular_tachycardia").evidence_map()["run_beats"] == "5"


def _into_vf(from_s=5.0, until_s=10.0):
    sig, rp = _record(rr=0.9)
    t = np.arange(sig.signal.shape[1]) / FS
    on = (t >= from_s) & (t < until_s)
    f = 4.2 + 0.5 * np.sin(2 * np.pi * 0.35 * t)
    wave = np.sin(2 * np.pi * np.cumsum(f) / FS)
    for k in range(12):
        sig.signal[k, on] = (320 + 30 * k) * wave[on] * (1 if k % 2 else -1)
    return sig, rp


def test_a_strip_that_falls_into_vf_raises_the_alert(monkeypatch):
    sig, _ = _into_vf()
    assert vf_window_share(sig.signal.astype(float), FS) >= 0.9
    r = P.run_pipeline(sig, mode="A")
    assert "ventricular_fibrillation" in {a.code for a in r.safety.alerts}


@pytest.mark.parametrize(("rr", "even"), [([0.4] * 10, True), ([0.4, 0.6, 0.35, 0.7, 0.5, 0.4, 0.8], False), ([0.4] * 4, False)])
def test_an_even_row_of_beats_is_no_fibrillation(rr, even):
    assert even_beats(np.cumsum([100, *(r * FS for r in rr)]), FS) is even
    sig, _ = _into_vf()
    m = Measurements(r_peaks_samples=[int(v) for v in np.cumsum([100, *(r * FS for r in rr)])])
    assert P._vf_in_a_window(sig, FS, m, FindingSet(findings=[])) is not even


def test_muscle_noise_is_no_fibrillation():
    sig, _ = _record(rr=0.9)
    sig.signal = (sig.signal + np.random.default_rng(3).normal(0, 250.0, sig.signal.shape)).astype("float32")
    assert not P._vf_in_a_window(sig, FS, Measurements(r_peaks_samples=[]), FindingSet(findings=[]))


def test_beside_vf_the_run_has_no_name_of_its_own(monkeypatch):
    sig, _ = _record({6, 7, 8, 9, 10}, rr=0.58)
    monkeypatch.setattr(P, "vf_window_share", lambda *a: 1.0)
    monkeypatch.setattr(P, "even_beats", lambda *a: False)
    codes = P.run_pipeline(sig, mode="A").findings.codes()
    assert "ventricular_fibrillation" in codes and "ventricular_tachycardia" not in codes


@pytest.mark.parametrize(("hr", "qrs", "beats", "said"), [(129.0, 142.0, 22, True), (100.0, 120.0, 8, True), (99.0, 142.0, 22, False),
                                                          (129.0, 118.0, 22, False), (129.0, 142.0, 7, False), (None, 142.0, 22, False),
                                                          (129.0, None, 22, False)])
def test_fast_and_wide_behind_the_quality_gate(hr, qrs, beats, said):
    sig = generate_synthetic_ecg()
    m = Measurements(r_peaks_samples=list(range(0, beats * 200, 200)), heart_rate_bpm=hr, intervals=Intervals(qrs_ms=qrs))
    f = P._wide_and_fast_behind_the_gate(sig, m, set())
    assert (f is not None) is said
    if said:
        assert f.critical and f.code == "wide_complex_tachycardia" and "исключите желудочковую тахикардию" in f.label_ru
        assert P._wide_and_fast_behind_the_gate(sig, m, {"paced_rhythm"}) is None


def test_the_gate_keeps_the_alert(monkeypatch):
    """The gate drops every finding; this one comes back with it, and the alert with it."""
    monkeypatch.setattr(P, "_wide_and_fast_behind_the_gate", lambda *a: Finding(
        code="wide_complex_tachycardia", group="rhythm", label_ru="x", label_uz="x", confidence=0.5, critical=True,
        evidence=[Evidence(feature="behind_quality_gate", value="1")]))
    cfg = P.load_app_config().model_copy(deep=True)
    cfg.quality.beat_consistency_min = cfg.quality.beat_partner_min = 2.0           # no record passes
    monkeypatch.setattr(P, "load_app_config", lambda *a, **k: cfg)
    r = P.run_pipeline(generate_synthetic_ecg(heart_rate_bpm=80.0), mode="A")
    assert r.findings.codes() == {"poor_quality_signal", "wide_complex_tachycardia"}
    assert "wide_complex_tachycardia" in {a.code for a in r.safety.alerts}
