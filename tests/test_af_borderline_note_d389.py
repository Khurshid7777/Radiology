"""D389: under AF at >= 100/min a borderline QRS (110-119 ms) gets the urgent 'rule out VT' note with its own text."""

import cardiolens.pipeline as P
from cardiolens.contracts.features import Intervals, Measurements
from cardiolens.contracts.findings import Finding, FindingSet

ADULT = {"age_group": "adult"}


def _m(hr, qrs):
    return Measurements(heart_rate_bpm=hr, intervals=Intervals(qrs_ms=qrs))


def _af():
    return FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="ФП", label_uz="BF",
                                        confidence=0.8)])


def test_flag_and_threshold():
    assert P.AF_BORDERLINE_NOTE is True and P.AF_BORDERLINE_QRS_MS == 110.0       # accepted (D389)


def test_borderline_qrs_gets_its_own_text(monkeypatch):
    monkeypatch.setattr(P, "AF_BORDERLINE_NOTE", True)
    fs, audit = _af(), []
    P._af_wide_note(_m(107, 112), ADULT, fs, audit)
    note = fs.by_code("wide_qrs_tachycardia")
    assert note is not None and not note.critical and "atrial_fibrillation" in fs.codes()
    assert "на границе широкого" in note.label_ru and "исключите ЖТ" in note.label_ru and "D389" in audit[-1]
    assert not any("а" <= ch <= "я" for ch in note.label_uz.lower())
    assert any(e.feature == "af_wide_note" for e in note.evidence)          # D259 removes it together with the AF


def test_wide_qrs_keeps_the_d364_text(monkeypatch):
    monkeypatch.setattr(P, "AF_BORDERLINE_NOTE", True)
    fs, audit = _af(), []
    P._af_wide_note(_m(130, 140), ADULT, fs, audit)
    assert "широкими QRS" in fs.by_code("wide_qrs_tachycardia").label_ru and "D364" in audit[-1]


def test_no_note_below_110_slow_or_flag_off(monkeypatch):
    for flag, m in ((True, _m(130, 108)), (True, _m(95, 115)), (False, _m(130, 115))):
        monkeypatch.setattr(P, "AF_BORDERLINE_NOTE", flag)
        fs, audit = _af(), []
        P._af_wide_note(m, ADULT, fs, audit)
        assert "wide_qrs_tachycardia" not in fs.codes() and not audit
