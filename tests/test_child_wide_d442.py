"""D442: a child's tachycardia with a wide QRS and no P asks to rule a ventricular one out, by the child's own norms."""
from __future__ import annotations

import pytest

import cardiolens.layer4_findings.rules as R
from cardiolens import pipeline as P
from cardiolens.config import load_norms
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer1_ingestion.strip import LEADS_INCONSISTENT_NOTE
from cardiolens.safety.critical import scan_critical
from test_child_svt_d441 import _child

WIDE, ST = "wide_qrs_tachycardia", "sinus_tachycardia"


class _M:
    def __init__(self, rate=130.0, qrs=112.0, mean=None, regular=None):
        self.rhythm_regular = regular
        self.heart_rate_bpm = mean or rate
        self.r_peaks_samples = [int(k * 30000 / rate) + 100 for k in range(20)]
        self.intervals = type("I", (), {"qrs_ms": qrs})()


@pytest.fixture
def diastole(monkeypatch):
    box = {"p": False}
    monkeypatch.setattr(R, "_p_in_diastole", lambda sig, m: box["p"])
    return box


def _rule(codes=(ST,), age=9.0, group="pediatric", **kw):
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    P._child_wide_tachycardia(_child(200.0, age), _M(**kw), load_norms(group), fs, [])
    return fs


def test_a_wide_one_without_a_p_is_no_sinus_tachycardia(diastole):
    fs = _rule((ST, "first_degree_av_block", "rbbb", "st_depression"))
    assert fs.codes() == {WIDE, "rbbb", "st_depression"}
    f = fs.by_code(WIDE)
    assert "130/мин, QRS 112 мс" in f.label_ru and "исключите желудочковую тахикардию" in f.label_ru
    assert "130/daq, QRS 112 ms" in f.label_uz and "qorincha taxikardiyasini istisno" in f.label_uz


def test_with_a_p_it_stays_sinus(diastole):
    diastole["p"] = True
    assert _rule().codes() == {ST}


@pytest.mark.parametrize(("kw", "named"), [
    ({"qrs": 110.0}, True), ({"qrs": 109.0}, False), ({"qrs": None}, False),
    ({"rate": 30000 / 250, "age": 9.0}, True), ({"rate": 105.0}, False),
    ({"rate": 130.0, "mean": 90.0}, False), ({"rate": 90.0, "mean": 130.0}, False),       # both the mean and the usual interval
    ({"rate": 130.0, "age": 1.5}, False), ({"rate": 190.0, "age": 1.5}, True), ({"group": "adult"}, False)])
def test_the_borders(diastole, kw, named):
    assert (WIDE in _rule(**kw).codes()) == named


@pytest.mark.parametrize("code", sorted(P._CHILD_WIDE_SILENT))
def test_silent_beside_what_is_named(diastole, code):
    assert _rule((ST, code)).codes() == {ST, code}


@pytest.mark.parametrize("af", ["atrial_fibrillation", "possible_atrial_fibrillation"])
def test_an_af_stays_and_the_same_is_asked(diastole, af):
    diastole["p"] = True                                # a "P" in an AF excuses nothing
    fs = _rule((af, "irregular_rhythm"))
    assert fs.codes() == {af, "irregular_rhythm", WIDE} and "ФП с блокадой ножки" in fs.by_code(WIDE).label_ru
    assert "исключите ЖТ" in fs.by_code(WIDE).label_ru and "BF yoki qorincha" in fs.by_code(WIDE).label_uz


def test_the_red_alerts_are_as_before(diastole):
    """Over 120 ms from 140 a minute on the alert was raised without a name; at 112 ms there was none."""
    for rate, qrs, alert in ((150.0, 130.0, ["wide_complex_tachycardia"]), (150.0, 112.0, [])):
        fs = _rule(rate=rate, qrs=qrs)
        assert WIDE in fs.codes()
        from cardiolens.contracts.features import Intervals, Measurements
        m = Measurements(heart_rate_bpm=rate, intervals=Intervals(qrs_ms=qrs))
        assert [a.code for a in scan_critical(fs, m).alerts] == alert


def _wide_run(monkeypatch, age=9.0, mode="A", rate=150.0):
    real = P.measure

    def wide(*a, **k):
        m = real(*a, **k)
        m.intervals.qrs_ms = 116.0
        return m
    monkeypatch.setattr(P, "measure", wide)
    monkeypatch.setattr(P, "CHILD_SVT", False)
    return P.run_pipeline(_child(rate, age), mode=mode)


def test_through_the_site(monkeypatch):
    r = _wide_run(monkeypatch)
    assert WIDE in r.findings.codes() and not {ST, "sinus_rhythm", "first_degree_av_block"} & r.findings.codes()
    monkeypatch.setattr(P, "CHILD_WIDE", False)
    off = P.run_pipeline(_child(150.0, 9.0), mode="A")
    assert WIDE not in off.findings.codes() and [a.code for a in off.safety.alerts] == [a.code for a in r.safety.alerts]


def test_mode_b_sends_it_to_a_doctor(monkeypatch):
    """With every other gate open."""
    import cardiolens.layer6_interpret as I
    from cardiolens.layer6_interpret.policy import ModeDecision
    monkeypatch.setattr(I, "decide_mode", lambda *a, **k: ModeDecision(mode="B"))
    r = _wide_run(monkeypatch, mode="B")
    assert WIDE in r.findings.codes() and r.report.mode == "escalate" and "широкими QRS" in r.report.escalation_reason


def test_no_line_off_a_refused_photo(monkeypatch):
    """Review: the rate and the width are of a page whose scale or leads are refused."""
    real = P.measure

    def wide(*a, **k):
        m = real(*a, **k)
        m.intervals.qrs_ms = 116.0
        return m
    monkeypatch.setattr(P, "measure", wide)
    for note, named in ((LEADS_INCONSISTENT_NOTE, False), (None, True)):
        s = _child(150.0, 9.0)
        s.provenance.digitized = True
        s.provenance.notes = [note] if note else []
        r = P.run_pipeline(s, mode="A")
        assert ("photo_unreliable" in r.findings.codes()) == (not named) and (WIDE in r.findings.codes()) == named


def test_the_svt_goes_first(monkeypatch):
    """The wide line before it would silence the SVT of D441."""
    import cardiolens.ml.child_svt_check as N
    real = P.measure

    def wide(*a, **k):
        m = real(*a, **k)
        m.intervals.qrs_ms = 116.0
        return m
    monkeypatch.setattr(P, "measure", wide)
    for z, code in ((3.0, "supraventricular_tachycardia"), (-3.0, WIDE)):
        monkeypatch.setattr(N, "child_svt_score", lambda *a, _z=z: _z)
        r = P.run_pipeline(_child(205.0, 9.0), mode="A")
        assert {"supraventricular_tachycardia", WIDE} & r.findings.codes() == {code}
    f = r.findings.by_code(WIDE)                         # and what D441 asks where the networks are not sure is still asked
    assert "частота наджелудочковой тахикардии — исключите и её" in f.label_ru and "uni ham istisno" in f.label_uz
    assert any(e.feature == "child_svt_rate" for e in f.evidence)


def test_a_possible_af_of_an_even_rhythm_is_not_called_uneven(diastole):
    fs = _rule(("possible_atrial_fibrillation", ST), regular=True)
    assert fs.codes() == {"possible_atrial_fibrillation", WIDE}
    assert "Нерегулярная" not in fs.by_code(WIDE).label_ru and "notekis" not in fs.by_code(WIDE).label_uz
    f = _rule(("atrial_fibrillation",), regular=False).by_code(WIDE)
    assert f.label_ru.startswith("Нерегулярная тахикардия с широкими") and "notekis taxikardiya" in f.label_uz


def test_what_was_read_off_a_p_goes(diastole):
    assert _rule((ST, *P._CHILD_WIDE_REPLACES, "rbbb", "wpw_preexcitation")).codes() == {WIDE, "rbbb", "wpw_preexcitation"}


def test_an_age_in_days_is_an_age(diastole):
    fs = FindingSet(findings=[Finding(code=ST, group="rhythm", label_ru=ST, label_uz=ST, confidence=0.7)])
    s = _child(200.0, None)
    P._child_wide_tachycardia(s, _M(200.0), load_norms("pediatric"), fs, [])
    assert fs.codes() == {ST}
    for days, rate, code in ((200, 150.0, ST), (200, 190.0, WIDE), (20, 175.0, ST), (20, 200.0, WIDE)):      # 170 and 180
        fs = FindingSet(findings=[Finding(code=ST, group="rhythm", label_ru=ST, label_uz=ST, confidence=0.7)])
        s.patient.age_days = days
        P._child_wide_tachycardia(s, _M(rate), load_norms("pediatric"), fs, [])
        assert fs.codes() == {code}
