"""D383: the D305 note ("rule out AV block II-III") on every adult AF / possible AF below 55/min, never twice."""

import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer1_ingestion import generate_synthetic_ecg
from cardiolens.layer4_findings.rules import _AF_SLOW_RU, _AF_SLOW_UZ

ADULT = {"rhythm": {"af_slow_av_block_note_bpm": 55}}
CHILD = {"age_group": "pediatric", "rhythm": {}}


@pytest.fixture(scope="module")
def m():
    return P.run_pipeline(generate_synthetic_ecg(heart_rate_bpm=70, seed=3), mode="A").measurements


def _fs(*codes):
    return FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])


def _hr(m, hr):
    return m.model_copy(update={"heart_rate_bpm": hr})


def test_the_note_goes_on_a_slow_af_from_any_path(m):
    for code in ("atrial_fibrillation", "possible_atrial_fibrillation"):
        fs, audit = _fs(code, "left_axis_deviation"), []
        P._af_slow_note(_hr(m, 52.0), ADULT, fs, audit)
        af = fs.by_code(code)
        assert fs.codes() == {code, "left_axis_deviation"}                   # codes unchanged
        assert af.label_ru == code + _AF_SLOW_RU and af.label_uz == code + _AF_SLOW_UZ and "D383" in audit[0]
        assert fs.by_code("left_axis_deviation").label_ru == "left_axis_deviation"
    for hr, norms in ((55.0, ADULT), (40.0, CHILD), (None, ADULT)):         # at the norm, a child, no rate: nothing
        fs = _fs("atrial_fibrillation")
        P._af_slow_note(_hr(m, hr), norms, fs, [])
        assert fs.by_code("atrial_fibrillation").label_ru == "atrial_fibrillation"


def test_never_twice_beside_the_d305_note(m, monkeypatch):
    fs = FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="ФП" + _AF_SLOW_RU,
                                      label_uz="BF" + _AF_SLOW_UZ, confidence=0.7)])   # D305 already wrote it
    audit = []
    P._af_slow_note(_hr(m, 44.0), ADULT, fs, audit)
    P._af_slow_note(_hr(m, 44.0), ADULT, fs, audit)
    assert fs.by_code("atrial_fibrillation").label_ru.count(_AF_SLOW_RU) == 1 and not audit
    monkeypatch.setattr(P, "AF_SLOW_NOTE", False)
    fs = _fs("possible_atrial_fibrillation")
    P._af_slow_note(_hr(m, 44.0), ADULT, fs, [])
    assert fs.by_code("possible_atrial_fibrillation").label_ru == "possible_atrial_fibrillation"


def test_in_the_pipeline_a_slow_af_keeps_its_alerts_and_has_one_note(monkeypatch):
    sig = generate_synthetic_ecg(heart_rate_bpm=42, seed=3)
    real_find = P.detect_findings

    def with_af(*a, **k):
        fs = real_find(*a, **k)
        fs.findings.append(_fs("possible_atrial_fibrillation").findings[0])
        return fs
    monkeypatch.setattr(P, "detect_findings", with_af)
    monkeypatch.setattr(P, "AF_SAME_P_WITHDRAW", False)          # keep the planted AF
    monkeypatch.setattr(P, "AF_P_BEFORE_QRS", False)             # D393 would withdraw it too (P before each QRS)
    monkeypatch.setattr(P, "AF_NET_WITHDRAW", False)             # and D426, by the network
    on = P.run_pipeline(sig, mode="A")
    monkeypatch.setattr(P, "AF_SLOW_NOTE", False)
    off = P.run_pipeline(sig, mode="A")
    assert on.findings.codes() == off.findings.codes() and "possible_atrial_fibrillation" in on.findings.codes()
    assert {a.code for a in on.safety.alerts} == {a.code for a in off.safety.alerts}
    assert on.findings.by_code("possible_atrial_fibrillation").label_ru.count(_AF_SLOW_RU) == 1
