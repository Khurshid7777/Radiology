"""D435: a regular rhythm of broad waves in which the detector finds hardly a beat ended in an empty report."""
from __future__ import annotations

import sys

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

M = sys.modules["cardiolens.layer3_measure.measure"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
A = np.array([500, -900, -1200, 300, 800, -1000, -900, -1300, -1100, -700, -500, -300.0])


def _wide(rate, seconds=10.0, fs=500, noise=5.0, jitter=0.0):
    """Broad beats pointing down in II, a T the other way: a ventricular or a paced rhythm."""
    n, r = int(seconds * fs), np.random.default_rng(3)
    t, v = np.arange(n) / fs, r.normal(0, noise, (12, n))
    cycle, at = 60.0 / rate, 0.25
    s, w = min(0.045, 0.16 * cycle), min(0.07, 0.2 * cycle)
    while at < seconds:
        q = np.exp(-0.5 * ((t - at) / s) ** 2) + 0.3 * np.exp(-0.5 * ((t - at + 0.02) / 0.009) ** 2) - 0.45 * np.exp(-0.5 * ((t - at - 0.5 * cycle) / w) ** 2)
        v += np.outer(A, q)
        at += cycle * (1 + r.normal(0, jitter))
    return v


def _record(v, fs=500.0, age=60, digitized=False):
    sig = SignalRepresentation(signal=v, sampling_rate_hz=fs, lead_names=list(LEADS), duration_s=v.shape[1] / fs, source="wfdb")
    sig.patient.age_years, sig.provenance.digitized = age, digitized
    return sig


def _none(monkeypatch):
    """The detector finds nothing, as on the records this is for."""
    import neurokit2 as nk

    monkeypatch.setattr(nk, "ecg_peaks", lambda x, sampling_rate: (None, {"ECG_R_Peaks": np.array([], dtype=int)}))


@pytest.mark.parametrize("rate", [45, 60, 75, 110, 130, 160, 190, 215])
def test_the_rate_is_that_of_the_repeat(rate):
    out, n = M._beats_by_repeat(_wide(rate), np.array([], dtype=int), 500.0)
    assert n == len(out) and 60 * 500 / np.median(np.diff(out)) == pytest.approx(rate, rel=0.02)
    assert np.diff(out).max() < 1.3 * np.median(np.diff(out))


@pytest.mark.parametrize("fs", [100, 250, 360, 1000])
def test_other_sampling_rates(fs):
    out, _ = M._beats_by_repeat(_wide(180, fs=fs), np.array([], dtype=int), float(fs))
    assert 60 * fs / np.median(np.diff(out)) == pytest.approx(180, rel=0.03)


@pytest.mark.parametrize("rate,code,alert", [(190, "wide_complex_tachycardia", True), (125, "wide_complex_tachycardia", True),
                                             (60, "wide_rhythm_unclear", False)])
@pytest.mark.parametrize("age", [15, 60])
def test_only_the_rate_is_stated(monkeypatch, rate, code, alert, age):
    _none(monkeypatch)
    r = P.run_pipeline(_record(_wide(rate), age=age), mode="B")
    assert r.measurements.beats_by_repeat and r.measurements.heart_rate_bpm == pytest.approx(rate, rel=0.02)
    assert r.findings.codes() - {"ventricular_fibrillation", "paced_rhythm"} == {code, "limited_reading"}
    assert "не измерена" in r.findings.by_code(code).label_ru and "o'lchanmadi" in r.findings.by_code(code).label_uz
    assert "ST" in r.findings.by_code("limited_reading").label_ru
    alerts = {a.code for a in r.safety.alerts}
    assert all("широкими" not in a.label_ru for a in r.safety.alerts)                            # the width is not known
    assert ("wide_complex_tachycardia" in alerts) == alert and "st_elevation" not in alerts
    iv = r.measurements.intervals
    assert iv.qrs_ms is None and iv.pr_ms is None and iv.qtc_fridericia_ms is None and r.report.mode != "B"
    assert r.measurements.axes == type(r.measurements.axes)() and r.measurements.voltages == type(r.measurements.voltages)()
    assert "wide_complex_tachycardia" not in r.causal_graph.implausible_flags


def test_beats_the_detector_found_stay_and_a_full_list_is_left_alone():
    v = _wide(60)
    some, _ = M._beats_by_repeat(v, np.array([], dtype=int), 500.0)
    out, n = M._beats_by_repeat(v, some[[2, 7]] + 9, 500.0)
    assert {int(some[2]) + 9, int(some[7]) + 9} <= set(out.tolist()) and len(out) == len(some) == n + 2
    assert M._beats_by_repeat(v, some, 500.0) == (some, 0) or M._beats_by_repeat(v, some, 500.0)[1] == 0


def test_what_does_not_repeat_gives_no_beats():
    nothing = np.array([], dtype=int)
    r = np.random.default_rng(1)
    rough = np.cumsum(r.normal(0, 40, (12, 5000)), axis=1)
    for v in (r.normal(0, 200, (12, 5000)), rough - rough.mean(axis=1, keepdims=True), np.zeros((12, 5000)),
              _wide(80, jitter=0.25), _wide(180, seconds=2.0)):
        assert M._beats_by_repeat(v, nothing, 500.0)[1] == 0


def test_a_recording_with_a_signal_and_no_beats_is_never_an_empty_report(monkeypatch):
    _none(monkeypatch)
    v = _wide(80, jitter=0.25)
    r = P.run_pipeline(_record(v), mode="A")
    assert "rhythm_unread" in r.findings.codes() and [a.code for a in r.safety.alerts] == ["rhythm_unread"]
    assert "оцените пациента" in r.safety.alerts[0].label_ru and r.findings.by_code("rhythm_unread").critical
    monkeypatch.setattr(P, "UNREAD_ALERT", False)
    assert "rhythm_unread" not in P.run_pipeline(_record(v), mode="A").findings.codes()


def _grouped(rate, every, share):
    """Beats that differ in groups: the signal repeats best after ``every`` beats, not after one."""
    v, t, at, i = np.random.default_rng(4).normal(0, 5, (12, 5000)), np.arange(5000) / 500, 0.25, 0
    cycle = 60.0 / rate
    while at < 10:
        size = 1 + (share if i % every == 0 else 0)
        turn = np.roll(A, 1) if i % every == 0 else A
        v += size * np.outer(0.8 * A + 0.2 * turn, np.exp(-0.5 * ((t - at) / 0.03) ** 2)
                             - 0.4 * np.exp(-0.5 * ((t - at - 0.5 * cycle) / (0.18 * cycle)) ** 2))
        at, i = at + cycle, i + 1
    return v


@pytest.mark.parametrize("rate", [140, 170, 200])
@pytest.mark.parametrize("every,share", [(2, 0.15), (2, 0.5), (3, 0.3), (4, 0.3)])
def test_a_fast_rhythm_of_unequal_beats_is_never_called_a_calm_one(monkeypatch, rate, every, share):
    """210/min came out as 70/min and no alert: a multiple of the cycle repeats better than the cycle."""
    _none(monkeypatch)
    monkeypatch.setattr(M, "_recover_missed_qrs", lambda s, r, f, n=None: (r, 0))
    r = P.run_pipeline(_record(_grouped(rate, every, share)), mode="A")
    assert "wide_rhythm_unclear" not in r.findings.codes()
    assert {a.code for a in r.safety.alerts} & {"wide_complex_tachycardia", "rhythm_unread"}
    if r.measurements.heart_rate_bpm:
        assert r.measurements.heart_rate_bpm == pytest.approx(rate, rel=0.03)


def test_the_answer_about_a_pacemaker_and_the_age_are_heard(monkeypatch):
    _none(monkeypatch)
    text = {}
    for said in (None, True, False):
        sig = _record(_wide(70))
        sig.context.pacemaker = said
        text[said] = P.run_pipeline(sig, mode="A").findings.by_code("wide_rhythm_unclear").label_ru
    assert "стимулятора" in text[None] and "проверьте" not in text[True] and "стимулятор" not in text[False]
    for said in (None, True, False):                                      # a defibrillator is worn against just this
        sig = _record(_wide(126))
        sig.context.pacemaker = said
        r = P.run_pipeline(sig, mode="A")
        assert "wide_complex_tachycardia" in [a.code for a in r.safety.alerts]
        assert all("QRS 1" not in f.label_ru and "мВ" not in f.label_ru for f in r.findings.findings)
    baby = P.run_pipeline(_record(_wide(125), age=0.5), mode="A")
    assert "wide_complex_tachycardia" not in baby.findings.codes() and "wide_rhythm_unclear" in baby.findings.codes()


def test_a_page_and_a_digitised_signal_are_left_to_their_own_readers(monkeypatch):
    _none(monkeypatch)
    assert not P.run_pipeline(_record(_wide(180), digitized=True), mode="A").measurements.beats_by_repeat


def test_the_st_not_read_is_not_a_resolved_elevation_nor_a_chest_pain_without_ischaemia(monkeypatch):
    from cardiolens.clinical_context import advise
    from cardiolens.serial.compare import UNRELIABLE

    assert {"rhythm_unread", "limited_reading"} <= UNRELIABLE
    a = advise(["chest_pain"], None, {"wide_complex_tachycardia", "limited_reading"}, {})[0]
    assert a.urgent and "без признаков ишемии" not in a.ru and "не оценён" in a.ru
    before = P.run_pipeline(_record(_narrow()), mode="A")
    _none(monkeypatch)
    now = P.run_pipeline(_record(_wide(180)), mode="A", prior=before)
    assert now.serial is None or now.serial.skipped_ru


def test_the_alert_is_not_for_a_photo_a_short_window_a_flat_line_or_a_read_record(monkeypatch):
    normal = P.run_pipeline(_record(_narrow()), mode="A")
    assert "rhythm_unread" not in normal.findings.codes() and not normal.measurements.beats_by_repeat
    _none(monkeypatch)
    v = _wide(80, jitter=0.25)
    for sig in (_record(v, digitized=True), _record(v[:, :1000]), _record(np.zeros((12, 5000)))):
        assert "rhythm_unread" not in P.run_pipeline(sig, mode="A").findings.codes()


def _narrow():
    t, v = np.arange(5000), np.random.default_rng(2).normal(0, 5, (12, 5000))
    r = [500, 900, 400, -700, 100, 650, -300, -500, 600, 1200, 1300, 1000]
    for p in range(300, 4900, 400):
        for i in range(12):
            v[i] += r[i] * (np.exp(-0.5 * ((t - p) / 8) ** 2) + 0.2 * np.exp(-0.5 * ((t - p - 130) / 22) ** 2)
                            + 0.12 * np.exp(-0.5 * ((t - p + 75) / 11) ** 2))
    return v


def test_the_advice_does_not_say_there_is_no_arrhythmia():
    from cardiolens.clinical_context import advise

    for code in ("rhythm_unread", "wide_rhythm_unclear"):
        assert all("аритмии нет" not in a.ru for a in advise(["palpitations"], None, {code}, {code: "x"}))
        assert advise(["syncope"], None, {code}, {code: "x"})[0].urgent


def test_the_acceptance_is_scored_by_the_written_rules():
    import importlib.util
    from pathlib import Path

    f = Path(P.__file__).parents[2] / "tools" / "repeat_check" / "score.py"
    spec = importlib.util.spec_from_file_location("repeat_score", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    def row(name, old_n, new_n, acted=False, al=(), old_al=(), fast=False, counted=None, **kw):
        a, b = ({"hr": x * 6.0 if x > 1 else None, "n": x, "codes": ["wide_complex_tachycardia"] if x > 20 else [], "al": list(y),
                 "texts": []} for x, y in ((old_n, old_al), (new_n, al)))
        return {"db": "x", "name": name, "dx": [], "fast": fast, "sinus": False, "ge": None, "old": a, "new": b, "acted": acted,
                "unread": "rhythm_unread" in al, "same": a == b, "counted": counted or new_n, "dur": 10.0, **kw}
    wct = ("wide_complex_tachycardia",)
    good = [row(f"t{i}", 0, 30, True, wct, fast=True) for i in range(8)] + [row(f"n{i}", 12, 12) for i in range(9992)]
    said = {f"x t{i}": ["ok", "due"] for i in range(8)}

    def ok(rows, verdicts=said):
        return m.score(rows, verdicts)["accepted"]
    assert ok(good)
    for v in ({}, {**said, "x z": ["ok"]}, {**said, "x t0": ["ok"]}, {**said, "x t0": ["fine", "due"]}):
        with pytest.raises(ValueError, match="verdicts"):
            m.score(good, v)
    assert not ok(good, {**said, "x t0": ["wrong", "due"]})                                       # 1 of 8 wrong
    more = [*good, *[row(f"k{i}", 0, 10, True) for i in range(20)]]
    fine = {**said, **{f"x k{i}": ["ok"] for i in range(20)}}
    assert ok(more, fine) and not ok(more, {**fine, "x k3": ["wrong"]})                           # wrong and calm: not one
    assert ok(more, {**fine, "x t0": ["wrong", "due"]})
    assert m.score([*good, row("h", 0, 20, True)], {**said, "x h": ["ok"]})["quiet"] == ["x h"]
    unread = [row(f"u{i}", 0, 0, al=("rhythm_unread",)) for i in range(3)]
    v = {f"x u{i}": ["undue"] for i in range(3)}
    assert ok([*good, *unread[:2]], {**said, "x u0": ["undue"], "x u1": ["undue"]}) and not ok([*good, *unread], {**said, **v})
    assert ok([*good, *unread], {**said, **{k: ["due"] for k in v}})
    assert not ok([*good, row("s", 0, 0)])                                                        # an empty report
    calm = row("c", 4, 4, fast=True, counted=30)                                                  # a tachycardia named otherwise
    calm["new"]["codes"] = calm["old"]["codes"] = ["sinus_bradycardia"]
    assert m.score([*good, calm], said)["silent"] == ["x c"]
    assert not ok([*good, *[row(f"m{i}", 1, 1, fast=True, counted=30, old_al=("ventricular_fibrillation",),
                                al=("ventricular_fibrillation",)) for i in range(4)]])            # 8 of 12 right
    gone = row("g", 3, 10, True, old_al=("severe_bradycardia",))
    assert ok([*good, gone], {**said, "x g": ["ok", "false"]}) and not ok([*good, gone], {**said, "x g": ["ok", "true"]})
    vf = row("v", 1, 20, True, old_al=("ventricular_fibrillation",))
    assert not ok([*good, vf], {**said, "x v": ["ok", "false"]})                                  # never excused
    for how in ({"fast": True}, {"fast": False, "only with the change": True}):
        assert not ok([*good, {"db": "x", "name": "e", "dx": [], "error": "x", **how}])
    ptb = row("p", 0, 10, True, ge=61.0)
    assert ok([*good, ptb], {**said, "x p": ["ok"]}) and not ok([*good, {**ptb, "ge": 90.0}], {**said, "x p": ["ok"]})
    assert not ok([*good, {**row("d", 12, 12), "same": False}])
    assert not ok([*good, {**row("e", 12, 12, sinus=True), "same": False, "unread": True}])
