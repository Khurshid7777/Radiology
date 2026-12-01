"""D383: AF below 50/min keeps its code and gains the note "slow AF or AV block II — check the P waves"."""

import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer1_ingestion import generate_synthetic_ecg


@pytest.fixture(scope="module")
def m():
    return P.run_pipeline(generate_synthetic_ecg(heart_rate_bpm=70, seed=3), mode="A").measurements


def _fs(*codes):
    return FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])


def test_the_note_goes_on_a_slow_af_only(m):
    for code in ("atrial_fibrillation", "possible_atrial_fibrillation"):
        fs, audit = _fs(code, "left_axis_deviation"), []
        P._af_slow_note(m.model_copy(update={"heart_rate_bpm": 44.0}), fs, audit)
        af = fs.by_code(code)
        assert fs.codes() == {code, "left_axis_deviation"}                   # codes unchanged
        assert "АВ-блокада II" in af.label_ru and "AV-blokada" in af.label_uz and "D383" in audit[0]
        assert any(e.feature == "slow_af_note" and e.value == "44" for e in af.evidence)
        assert fs.by_code("left_axis_deviation").label_ru == "left_axis_deviation"
    fs = _fs("atrial_fibrillation")
    P._af_slow_note(m.model_copy(update={"heart_rate_bpm": 50.0}), fs, [])   # 50 is not below 50
    assert fs.by_code("atrial_fibrillation").label_ru == "atrial_fibrillation"
    fs = _fs("sinus_bradycardia")
    P._af_slow_note(m.model_copy(update={"heart_rate_bpm": 40.0}), fs, [])   # no AF: nothing
    assert fs.by_code("sinus_bradycardia").label_ru == "sinus_bradycardia"


def test_the_note_is_added_once_and_follows_the_flag(m, monkeypatch):
    slow = m.model_copy(update={"heart_rate_bpm": 40.0})
    fs = _fs("atrial_fibrillation")
    P._af_slow_note(slow, fs, [])
    P._af_slow_note(slow, fs, [])
    assert fs.by_code("atrial_fibrillation").label_ru.count("АВ-блокада II") == 1
    monkeypatch.setattr(P, "AF_SLOW_NOTE", False)
    fs = _fs("atrial_fibrillation")
    P._af_slow_note(slow, fs, [])
    assert fs.by_code("atrial_fibrillation").label_ru == "atrial_fibrillation"


def test_in_the_pipeline_a_slow_af_keeps_its_alerts_and_shows_the_note(monkeypatch):
    sig = generate_synthetic_ecg(heart_rate_bpm=42, seed=3)
    real_find = P.detect_findings

    def with_af(*a, **k):
        fs = real_find(*a, **k)
        fs.findings.append(_fs("atrial_fibrillation").findings[0])
        return fs
    monkeypatch.setattr(P, "detect_findings", with_af)
    monkeypatch.setattr(P, "AF_SAME_P_WITHDRAW", False)          # keep the planted AF
    on = P.run_pipeline(sig, mode="A")
    monkeypatch.setattr(P, "AF_SLOW_NOTE", False)
    off = P.run_pipeline(sig, mode="A")
    assert on.findings.codes() == off.findings.codes() and "atrial_fibrillation" in on.findings.codes()
    assert {a.code for a in on.safety.alerts} == {a.code for a in off.safety.alerts}
    assert "АВ-блокада II" in on.findings.by_code("atrial_fibrillation").label_ru
    assert any("D383" in x for x in on.audit_log)
