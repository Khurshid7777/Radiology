"""D440 C: under an artefact QT is read off the averaged beat, and a STEMI alert says that the recording is noisy."""
from __future__ import annotations

import sys

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.features import Measurements, Morphology, STMeasurement
from cardiolens.contracts.findings import Evidence, Finding, FindingSet
from cardiolens.contracts.signal import SignalRepresentation
from cardiolens.layer3_measure import delineation as DL
from cardiolens.safety.critical import scan_critical

M = sys.modules["cardiolens.layer3_measure.measure"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
QRS = np.array([500, 900, 400, -700, 50, 650, -500, -800, 500, 900, 900, 700.0])
RR = 0.9
BEATS = np.arange(0.5, 9.9, RR)


def _signal(t_peak=0.27, wander=0.0, noise=4.0, st=0.0, seed=1):
    """QT = t_peak + about 2 sigma of the T wave after the onset (QRS onset 0.04 s before R)."""
    t = np.arange(5000) / 500
    r = np.random.default_rng(seed)
    v = r.normal(0, noise, (12, 5000))
    for b in BEATS:
        v += np.outer(QRS, np.exp(-0.5 * ((t - b) / 0.012) ** 2)) + np.outer(np.abs(QRS) * 0.35, np.exp(-0.5 * ((t - b - t_peak) / 0.035) ** 2))
        v += np.outer(st * np.isin(LEADS, ["II", "III", "aVF"]), ((t > b + 0.04) & (t < b + t_peak)).astype(float))
    if wander:
        e = sum(np.sin(2 * np.pi * f * t + r.uniform(0, 6)) for f in (0.35, 0.6, 0.9, 1.3)) * wander        # the leg electrode
        v += np.outer([0, 1, 1, -0.5, -0.5, 1, *[-1 / 3] * 6], e)
    return v


def _run(v, age=60, **prov):
    sig = SignalRepresentation(signal=v.astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    sig.patient.age_years = age
    for k, a in prov.items():
        setattr(sig.provenance, k, a)
    return P.run_pipeline(sig, mode="A")


def _averaged(v, fs=500.0, on=None, off=None):
    on = BEATS * fs - 0.04 * fs if on is None else on
    off = BEATS * fs + 0.04 * fs if off is None else off
    return DL.qt_of_averaged_beat(v, on, off, RR, fs)


def test_a_clean_record_is_measured_as_before(monkeypatch):
    on = _run(_signal())
    monkeypatch.setattr(M, "QT_AVERAGED", False)
    off = _run(_signal())
    assert on.measurements.intervals.qt_source == "tangent"
    assert on.measurements.model_dump_json() == off.measurements.model_dump_json()


@pytest.mark.parametrize("seed", range(6))
def test_wander_does_not_move_the_averaged_qt(seed):
    clean, quiet = _averaged(_signal(seed=seed))
    noisy, loud = _averaged(_signal(wander=120.0, seed=seed))
    assert abs(noisy - clean) <= 20 and quiet < 0.05 < loud and DL.QT_NOISY == 0.1


def test_it_is_nearer_the_truth_than_beat_by_beat(monkeypatch):
    truth = _run(_signal()).measurements.intervals.qt_ms
    err = {}
    for on in (True, False):
        monkeypatch.setattr(M, "QT_AVERAGED", on)
        runs = [_run(_signal(wander=160.0, seed=s)).measurements.intervals for s in range(6)]
        err[on] = float(np.mean([abs(i.qt_ms - truth) for i in runs]))
        assert any(i.qt_source == "averaged" for i in runs) == on
    assert err[True] < 0.9 * err[False]                                         # with its margin to the long side


def test_a_long_qt_stays_long_under_wander():
    clean, _ = _averaged(_signal(t_peak=0.45))
    noisy, _ = _averaged(_signal(t_peak=0.45, wander=120.0))
    assert clean > 500 and abs(noisy - clean) <= 25


@pytest.mark.parametrize(("averaged", "noise", "used"), [(400.0, 0.2, True), (400.0, 0.1, False), (None, 0.5, False), (400.0, None, False)])
def test_when_it_is_used(monkeypatch, averaged, noise, used):
    monkeypatch.setattr(M, "qt_of_averaged_beat", lambda *a: (averaged, noise))
    i = _run(_signal()).measurements.intervals
    assert (i.qt_source == "averaged") == used and (i.qt_ms == 400.0) == used


def test_it_may_not_be_much_longer(monkeypatch):
    qt = _run(_signal()).measurements.intervals.qt_ms
    for more, used in ((80.0, True), (81.0, False), (-200.0, True)):
        monkeypatch.setattr(M, "qt_of_averaged_beat", lambda *a, z=more: (qt + z, 0.3))
        assert (_run(_signal()).measurements.intervals.qt_source == "averaged") == used


@pytest.mark.parametrize(("beats", "averaged", "used"), [(505.0, 476.0, False), (505.0, 499.0, False), (505.0, 474.0, True),
                                                        (505.0, 501.0, True), (499.0, 480.0, True)])
def test_a_borderline_qt_takes_no_alert_away(monkeypatch, beats, averaged, used):
    """QTc of both (RR 0.9 s): the averaged one between 475 and 500 leaves an alert as it is."""
    k = 0.9 ** (1 / 3)
    real = M.qt_multilead
    monkeypatch.setattr(M, "qt_multilead", lambda *a, **kw: (beats * k, *real(*a, **kw)[1:]))
    monkeypatch.setattr(M, "qt_of_averaged_beat", lambda *a: (averaged * k, 0.3))
    assert (_run(_signal()).measurements.intervals.qt_source == "averaged") == used


@pytest.mark.parametrize("prov", [{"digitized": True}, {"lead_windows": {ln: (0.0, 10.0) for ln in LEADS}}])
def test_photos_and_pages_are_not_asked(monkeypatch, prov):
    monkeypatch.setattr(M, "qt_of_averaged_beat", lambda *a: pytest.fail("asked"))
    _run(_signal(), **prov)


def test_what_cannot_be_averaged():
    v = _signal()
    few = BEATS[:4] * 500
    assert _averaged(v, on=few - 20, off=few + 20) == (None, None)
    assert _averaged(np.zeros((12, 5000))) == (None, None)
    nan = BEATS * 500 - 20
    nan[3] = np.nan
    assert _averaged(v, on=nan)[0] == pytest.approx(_averaged(v)[0], abs=6)
    short, _ = _averaged(_signal(t_peak=0.13))                                    # a wave 0.13 s after R is no T wave
    assert short is None


def _humps(second, noise=2.0):
    t, v = np.arange(5000) / 500, _signal(noise=noise)
    for b in BEATS:
        v += np.outer(np.abs(QRS) * 0.35 * second, np.exp(-0.5 * ((t - b - 0.42) / 0.03) ** 2))
    return v


def test_a_t_wave_of_two_humps_is_not_cut_at_the_first(monkeypatch):
    """Review: of 13 alerts on such a long QT four were lost, the curve ended the T at its first hump."""
    one = _averaged(_signal(noise=2.0))[0]
    assert _averaged(_humps(0.7))[0] is None and _averaged(_humps(0.3))[0] == pytest.approx(one, abs=12)
    monkeypatch.setattr(DL, "QT_SECOND_HUMP", 99.0)
    assert abs(_averaged(_humps(0.7))[0] - one) < 25                              # what it would have said


def test_a_t_wave_must_stand_over_the_noise(monkeypatch):
    v = _signal(noise=90.0)
    monkeypatch.setattr(DL, "QT_T_SEEN", (0.0, 2))
    assert _averaged(v)[1] is not None
    monkeypatch.setattr(DL, "QT_T_SEEN", (50.0, 2))
    assert _averaged(v) == (None, None)


def test_the_line_through_the_pr_segments_is_taken_off():
    """A slow wander of 0.6 mV in every lead: the beats laid over each other without it differ far more."""
    t = np.arange(5000) / 500
    v = _signal(noise=2.0) + 600 * np.sin(2 * np.pi * 0.3 * t)
    assert abs(_averaged(v)[0] - _averaged(_signal(noise=2.0))[0]) <= 12 and _averaged(v)[1] < 0.25


@pytest.mark.parametrize("n", [1, 2, 3])
def test_a_record_without_bounds_of_beats_is_no_failure(n):
    """No QRS bounds: the averaged QT was asked of a name never set, the whole analysis failed (seen in the rehearsal)."""
    t = np.arange(5000) / 500
    v = np.random.default_rng(1).normal(0, 4, (12, 5000)) + sum(np.outer(QRS, np.exp(-0.5 * ((t - b) / 0.012) ** 2)) for b in BEATS[:n])
    sig = SignalRepresentation(signal=v.astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    assert M.measure(sig).intervals.qt_beats_ms is None


def _st(errors, j=200.0, leads="II,III,aVF", ev=(), digitized=False):
    fs = FindingSet(findings=[Finding(code="st_elevation", group="ischemia", label_ru="Элевация ST", label_uz="ST", confidence=0.8,
                                      evidence=[Evidence(feature="leads", value=leads), *ev])])
    m = Measurements(morphology=Morphology(st=[STMeasurement(lead=ln, j_point_uv=j, j_error_uv=e) for ln, e in zip(leads.split(","), errors, strict=True)]))
    sig = SignalRepresentation(signal=np.zeros((1, 10), dtype=np.float32), sampling_rate_hz=500.0, lead_names=["II"], duration_s=0.02, source="wfdb")
    sig.provenance.digitized = digitized
    audit: list[str] = []
    P._st_noise_words(sig, m, fs, audit)
    return fs, m, audit


@pytest.mark.parametrize(("errors", "said"), [((60, 60, 60), True), ((60, 41, 10), True), ((40, 40, 40), False), ((60, 10, 10), False),
                                              ((None, None, None), False), ((None, 60, 60), True)])
def test_the_words_come_with_the_scatter(errors, said):
    fs, m, audit = _st(errors)
    f = fs.findings[0]
    assert ("сразу повторите ЭКГ" in f.label_ru) == ("darhol takrorlang" in f.label_uz) == bool(audit) == said and f.code == "st_elevation"
    alert = scan_critical(fs, m).alerts
    assert [a.code for a in alert] == ["st_elevation"] and ("сразу повторите ЭКГ" in alert[0].label_ru) == said
    assert ("darhol takrorlang" in alert[0].label_uz) == said
    if said:                     # it must not invite to wait (review): the elevation may be true, and the program says "do not wait" elsewhere
        assert "и истинной, и ложной" in f.label_ru and "не дожидаясь повтора" in f.label_ru and "лечение не откладывать" in alert[0].label_ru
        assert "takrorni kutmasdan" in f.label_uz and "kechiktirmang" in alert[0].label_uz


def test_no_words_on_photos_without_an_elevation_or_switched_off(monkeypatch):
    assert not _st((60, 60, 60), digitized=True)[2] and not _st((60, 60, 60), j=-100.0)[2]
    fs = FindingSet(findings=[])
    P._st_noise_words(None, None, fs, [])
    monkeypatch.setattr(P, "ST_NOISE_WORDS", False)
    assert not _st((60, 60, 60))[2]


def test_the_words_reach_the_doctor():
    """The whole analysis: an inferior elevation on a leg electrode that moves."""
    r = _run(_signal(st=260.0, wander=170.0, seed=3))
    f, a = r.findings.by_code("st_elevation"), [x for x in r.safety.alerts if x.code == "st_elevation"]
    assert f is not None and a and "сразу повторите ЭКГ" in f.label_ru and "сразу повторите ЭКГ" in a[0].label_ru
    r = _run(_signal(st=260.0))
    assert "повторите" not in r.findings.by_code("st_elevation").label_ru and "st_elevation" in [x.code for x in r.safety.alerts]


def _bare(beats=(), noise=4.0, seconds=10.0, vf=False):
    n = int(seconds * 500)
    t, r = np.arange(n) / 500, np.random.default_rng(1)
    v = r.normal(0, noise, (12, n)) if noise else np.zeros((12, n))
    for b in beats:
        v += np.outer(QRS, np.exp(-0.5 * ((t - b) / 0.012) ** 2)) + np.outer(np.abs(QRS) * 0.3, np.exp(-0.5 * ((t - b - 0.27) / 0.035) ** 2))
    if vf:
        phase = 2 * np.pi * np.cumsum(5 + 0.8 * np.sin(2 * np.pi * 0.3 * t)) / 500
        v += np.outer(QRS * 0.6, np.sin(phase) * (1 + 0.4 * np.sin(2 * np.pi * 0.2 * t)))
    sig = SignalRepresentation(signal=v.astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=seconds, source="wfdb")
    sig.patient.age_years = 60
    return P.run_pipeline(sig, mode="A")


@pytest.mark.parametrize("kw", [{"noise": 0.0}, {}, {"beats": (1.0,)}, {"beats": (1.0, 2.0)}, {"beats": (0.5, 2.0), "seconds": 3.0}, {"vf": True}])
def test_the_gravest_records_get_an_answer(kw):
    """Asystole, VF, two beats and a standstill: the first version failed on all of them, no answer and no alert (review)."""
    r = _bare(**kw)
    assert r.measurements.intervals.qt_beats_ms is None
    if kw.get("seconds") is None:
        assert r.safety.alerts or "no_ecg_signal" in r.findings.codes()          # a file of zeros holds no ECG: said, not alarmed


def test_a_t_wave_of_one_lead_is_not_enough():
    v = _signal(noise=2.0)
    one = _signal(noise=2.0)
    t = np.arange(5000) / 500
    for b in BEATS:                                            # the T wave taken off everywhere but in II
        w = np.outer(np.abs(QRS) * 0.35, np.exp(-0.5 * ((t - b - 0.27) / 0.035) ** 2))
        w[1] = 0
        one -= w
    assert _averaged(v)[0] is not None and _averaged(one)[0] is None


def test_premature_beats_are_left_out():
    """Every third beat broad with a late T: the QT is that of the usual beats."""
    t, v = np.arange(5000) / 500, _signal(noise=2.0)
    for b in BEATS[2::3]:
        v -= np.outer(QRS, np.exp(-0.5 * ((t - b) / 0.012) ** 2)) + np.outer(np.abs(QRS) * 0.35, np.exp(-0.5 * ((t - b - 0.27) / 0.035) ** 2))
        v += np.outer(-QRS * 1.3, np.exp(-0.5 * ((t - b) / 0.04) ** 2)) + np.outer(QRS * 0.6, np.exp(-0.5 * ((t - b - 0.38) / 0.05) ** 2))
    usual, _ = _averaged(_signal(noise=2.0))
    mixed, noise = _averaged(v)
    assert abs(mixed - usual) <= 8 and noise < 0.03                              # with them among the averaged: well over 0.1
    few = BEATS[:6] * 500
    w = _signal(noise=2.0)
    for b in BEATS[2:4]:                                       # four usual beats of six are too few
        w[:, int((b - 0.05) * 500):int((b + 0.05) * 500)] *= -1
    assert _averaged(w, on=few - 20, off=few + 20) == (None, None)


def test_a_pacemaker_keeps_the_qt_beat_by_beat(monkeypatch):
    monkeypatch.setattr(M, "qt_of_averaged_beat", lambda *a: pytest.fail("asked"))
    sig = SignalRepresentation(signal=_signal().astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    monkeypatch.setattr(M, "_move_off_pacing_spikes", lambda signal, rpeaks, fs, spikes: (rpeaks, 0))
    assert M.measure(sig, pacing_spikes_s=[float(b - 0.06) for b in BEATS]).intervals.qt_source == "tangent"


def test_the_error_is_measured():
    quiet, loud = (_run(_signal(st=250.0, wander=w)) for w in (0.0, 150.0))
    e = [next(s.j_error_uv for s in r.measurements.morphology.st if s.lead == "II") for r in (quiet, loud)]
    assert e[0] < 10 and e[1] > 30
    assert M._error_of_median([1.0, 2.0]) is None and M._error_of_median([5.0] * 9) == 0
    assert M._error_of_median(list(np.random.default_rng(0).normal(0, 100, 400))) == pytest.approx(1.2533 * 100 / 20, rel=0.2)


def test_only_the_qt_itself_changes(monkeypatch):
    """The windows of P and T, the rhythm model and every other finding keep the QT beat by beat."""
    from cardiolens.ml.features import features_from_result

    v, out = _signal(wander=160.0, seed=2), {}
    for on in (False, True):
        monkeypatch.setattr(M, "QT_AVERAGED", on)
        out[on] = _run(v)
    a, b = out[False].measurements, out[True].measurements
    assert b.intervals.qt_source == "averaged" and b.intervals.qt_ms != a.intervals.qt_ms
    assert b.intervals.qt_window_ms == b.intervals.qt_beats_ms == a.intervals.qt_ms == a.intervals.qt_window_ms
    assert b.intervals.qtc_fridericia_ms / a.intervals.qtc_fridericia_ms == pytest.approx(b.intervals.qt_ms / a.intervals.qt_ms, abs=1e-3)
    skip = {"intervals", "notes"}
    assert a.model_dump(exclude=skip) == b.model_dump(exclude=skip)
    qt = {"long_qt", "short_qt", "qtc_unreliable_af"}
    assert [f.model_dump() for f in out[False].findings.findings if f.code not in qt] == [f.model_dump() for f in out[True].findings.findings if f.code not in qt]
    x, y = (np.asarray(features_from_result(r), dtype=float) for r in (out[False], out[True]))
    assert np.array_equal(x, y, equal_nan=True)


def test_the_score():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("qt_st_score", Path(__file__).parents[1] / "tools" / "qt_st_check" / "score.py")
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)

    def a(*al, words=False):
        return {"al": list(al), "words": words, "qt": 400.0, "source": "tangent"}

    def run(old, new, same=True):
        return {"kind": "em", "old": old, "new": new, "same": same}

    def rows(n, old, new, base=(), dx=(), name="r", same=True):
        return [{"db": "x", "name": f"{name}{i}", "dx": list(dx), "base": list(base), "runs": [run(old, new, same)], "artefacts": "last"} for i in range(n)]

    def rec(n, old, new, dx=(), name="p", same=True):
        return [{"db": "x", "name": f"{name}{i}", "dx": list(dx), "old": old, "new": new, "same": same} for i in range(n)]
    q, st = "long_qt", "st_elevation"
    plain = rec(300, a(), a()) + rec(40, a(q), a(q), ["LNGQT"], "l") + rec(20, a(st), a(st), name="s")
    sinus = rows(11, a(q), a(), name="f") + rows(9, a(q), a(q), name="g") + rows(10, a(st), a(st, words=True), name="h")
    long = rows(5, a(q), a(q), [q], ["LNGQT"], "t") + rows(1, a(), a(q), [q], ["LNGQT"], "u")

    def ok(p=plain, n=sinus, t=long):
        return s.score(p, n, t, len(p), len(n), 6)["accepted"]
    assert ok() and not s.score(plain, sinus, long)["accepted"]
    assert ok(n=sinus[2:] + rows(2, a(q), a(q), name="k"))                                       # 11 of 20 stay: 45 % fewer
    assert not ok(n=sinus[3:] + rows(3, a(q), a(q), name="k"))                                   # 12 of 20
    assert not ok(t=long + rows(2, a(q), a(), [q], ["LNGQT"], "v")) and not ok(t=[])
    assert ok(p=plain + rec(1, a(q), a(), ["146"], "m")) and not ok(p=plain + rec(2, a(q), a(), ["146"], "m"))
    assert ok(p=plain + rec(5, a(q), a(), name="n")) and s.score(plain + rec(1, a(q), a(), name="n"), sinus, long, 361, 30)["to look at"]
    assert not ok(p=plain + rec(1, a(st), a(), name="o")) and not ok(n=sinus + rows(1, a(st), a(), name="o"))
    assert not ok(n=sinus + rows(5, a(st), a(st), name="w")) and not ok(p=plain + rec(2, a(st), a(st, words=True), name="w"))
    assert not ok(p=plain + rec(1, a(), a(), name="d", same=False)) and not ok(n=sinus + rows(1, a(), a(), name="d", same=False))
    bad = {"db": "x", "dx": [], "error": "boom"}
    assert ok(p=plain + [{**bad, "name": "e", "answered before": False}]) and not ok(p=plain + [{**bad, "name": "e", "answered before": True}])
    assert not ok(p=plain + [{**bad, "name": f"e{i}", "answered before": False} for i in range(3)]) and not ok(p=plain + [{**bad, "name": "e"}])
    assert not ok(t=long[1:]) and not ok(n=[{**r, "artefacts": "first"} for r in sinus])
    assert not ok(n=sinus + [{"db": "x", "name": f"z{i}", "dx": [], "skipped": True, "artefacts": "last"} for i in range(2)])
