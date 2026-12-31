"""D440 B: a flutter the network does not see is worded as a possible one; the code and everything else stay."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import cardiolens.ml.af_check as A
import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.contracts.signal import SignalRepresentation

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
@pytest.fixture(autouse=True)
def _on(monkeypatch):
    """Off on the site: not accepted."""
    monkeypatch.setattr(P, "FLUTTER_NET_DOUBT", True)


def test_it_is_off_by_default():
    import importlib.util

    source = importlib.util.find_spec("cardiolens.pipeline").origin
    with open(source, encoding="utf-8") as f:
        assert "\nFLUTTER_NET_DOUBT = False " in f.read()


SURE = "Трепетание предсердий, вероятно с проведением 2:1 (регулярный ритм 134/мин, волны трепетания)"


def _run(monkeypatch, p, extra=(), hr=134.0, regular=True, digitized=False, norms=None, confidence=0.6,
         age=60, seconds=10.0, leads=LEADS):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: p)
    fs = FindingSet(findings=[Finding(code="atrial_flutter", group="rhythm", label_ru=SURE, label_uz="x", confidence=confidence),
                              *(Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in extra)])
    sig = SimpleNamespace(provenance=SimpleNamespace(digitized=digitized), patient=SimpleNamespace(age_years=age), duration_s=seconds,
                          lead_names=list(leads))
    audit: list[str] = []
    P._flutter_doubted_by_net(sig, SimpleNamespace(heart_rate_bpm=hr, rhythm_regular=regular), norms or {}, fs, audit)
    return fs, audit


def test_a_regular_tachycardia_is_sinus_rather_than_flutter(monkeypatch):
    fs, audit = _run(monkeypatch, 0.02)
    f = fs.findings[0]
    assert f.code == "atrial_flutter" and f.confidence == 0.5 and [(e.feature, e.value) for e in f.evidence] == [("af_net_p", "0.020")]
    assert f.label_ru.startswith("Возможно трепетание предсердий: регулярная тахикардия 134/мин, синусовая вероятнее, но трепетание 2:1 не исключено")
    assert "bo'lishi mumkin" in f.label_uz and "134/daq" in f.label_uz and "D440" in audit[0]
    assert _run(monkeypatch, 0.02, confidence=0.3)[0].findings[0].confidence == 0.3


@pytest.mark.parametrize(("hr", "regular"), [(None, True), (100.0, True), (134.0, False), (134.0, None)])
def test_without_a_regular_tachycardia_nothing_is_said_of_sinus(monkeypatch, hr, regular):
    f = _run(monkeypatch, 0.02, hr=hr, regular=regular)[0].findings[0]
    assert f.label_ru.startswith("Возможно трепетание предсердий: автоматически не подтверждено, проверьте") and "вероятнее" not in f.label_ru
    assert "tasdiqlanmadi" in f.label_uz


@pytest.mark.parametrize("p", [None, 0.05, 0.9, float("nan")])
def test_a_flutter_the_network_sees_or_no_answer(monkeypatch, p):
    fs, audit = _run(monkeypatch, p)
    assert fs.findings[0].label_ru == SURE and fs.findings[0].confidence == 0.6 and not fs.findings[0].evidence and not audit


@pytest.mark.parametrize("kw", [{"digitized": True}, {"norms": {"age_group": "pediatric"}}, {"extra": ("paced_rhythm",)},
                                {"extra": ("atrial_fibrillation",)}, {"extra": ("possible_atrial_fibrillation",)},
                                {"extra": ("ventricular_tachycardia",)}, {"extra": ("wide_complex_tachycardia",)}])
def test_where_it_does_not_speak(monkeypatch, kw):
    fs, audit = _run(monkeypatch, 0.01, **kw)
    assert fs.findings[0].label_ru == SURE and not audit


@pytest.mark.parametrize(("hr", "age", "speaks"), [(150.0, 60, True), (151.0, 60, False), (150.0, None, True), (163.0, 74, False),
                                                   (140.0, 85, False), (135.0, 85, True), (136.0, 85, False)])
def test_a_rate_no_sinus_node_reaches_keeps_the_flutter(monkeypatch, hr, age, speaks):
    """Review: "sinus rather" was said of two true flutters at 163 and 167 a minute, aged 74 and 85."""
    fs, audit = _run(monkeypatch, 0.01, hr=hr, age=age)
    assert bool(audit) == speaks and (fs.findings[0].label_ru == SURE) != speaks


@pytest.mark.parametrize("kw", [{"seconds": 4.0}, {"leads": ["II"]}, {"leads": LEADS[:6]}, {"leads": ["II", "aVF", "V1"]}])
def test_too_little_to_look_at(monkeypatch, kw):
    assert not _run(monkeypatch, 0.01, **kw)[1]
    assert _run(monkeypatch, 0.01, leads=["ii", "III", "AVF", "v1"], seconds=5.0)[1]


@pytest.mark.parametrize(("hr", "regular"), [(134.0, True), (80.0, True)])
def test_one_p_wave_is_not_called_a_sinus_rhythm(monkeypatch, hr, regular):
    """In a 2:1 flutter the second wave hides in the QRS or on the T: "one P before each QRS is sinus" would send the doctor wrong."""
    f = _run(monkeypatch, 0.01, hr=hr, regular=regular)[0].findings[0]
    assert "ритм синусовый" not in f.label_ru and "sinus ritmi" not in f.label_uz and "скрыт" in f.label_ru and "yashiringan" in f.label_uz
    assert ("трепетание не исключает" in f.label_ru) == ("istisno qilmaydi" in f.label_uz) == (hr > 100)


def test_switched_off_and_without_a_flutter(monkeypatch):
    monkeypatch.setattr(P, "FLUTTER_NET_DOUBT", False)
    assert _run(monkeypatch, 0.01)[0].findings[0].label_ru == SURE
    monkeypatch.setattr(P, "FLUTTER_NET_DOUBT", True)
    monkeypatch.setattr(A, "af_net_probability", lambda sig: pytest.fail("asked without a flutter"))
    P._flutter_doubted_by_net(None, None, {}, FindingSet(findings=[]), [])


def _tachycardia(two_waves: bool):
    """134 a minute: a sinus tachycardia whose P and T stand half a cycle apart, or true saw teeth at 268."""
    t, rr = np.arange(5000) / 500, 60 / 134
    qrs = np.array([300, 900, 600, -600, -150, 750, -500, -700, 300, 800, 900, 700.0])
    p = np.array([60, 150, 90, -105, -15, 120, 50, 40, 40, 40, 40, 40.0])
    v = np.random.default_rng(1).normal(0, 4, (12, 5000))
    for b in np.arange(0.3, 10, rr):
        v += np.outer(qrs, np.exp(-0.5 * ((t - b) / 0.012) ** 2))
        if two_waves:
            v += np.outer(p, np.exp(-0.5 * ((t - b + 0.14) / 0.025) ** 2)) + np.outer(p * 1.6, np.exp(-0.5 * ((t - b - 0.14) / 0.04) ** 2))
    if not two_waves:
        v += np.outer(p * 1.5, 2 * ((t * 268 / 60) % 1) - 1)
    sig = SignalRepresentation(signal=v.astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    sig.patient.age_years = 60
    return sig


def test_only_the_words_change_in_the_whole_analysis(monkeypatch):
    out = {}
    monkeypatch.setattr(A, "af_net_probability", lambda sig: 0.01)
    for on in (False, True):
        monkeypatch.setattr(P, "FLUTTER_NET_DOUBT", on)
        out[on] = P.run_pipeline(_tachycardia(False), mode="A")
    a, b = out[False], out[True]
    assert "atrial_flutter" in a.findings.codes() and a.findings.codes() == b.findings.codes()
    assert "Возможно трепетание" in b.findings.by_code("atrial_flutter").label_ru
    assert a.measurements.model_dump_json() == b.measurements.model_dump_json()
    assert [repr(x) for x in a.safety.alerts] == [repr(x) for x in b.safety.alerts]
    rest = [[json.loads(f.model_dump_json()) for f in r.findings.findings if f.code != "atrial_flutter"] for r in (a, b)]
    assert rest[0] == rest[1]


def test_the_score():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("flutter_score", Path(__file__).parents[1] / "tools" / "flutter_check" / "score.py")
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    d = "Возможно трепетание предсердий: регулярная тахикардия 134/мин, синусовая вероятнее"

    def rows(n, new, dx, db="geo", old=SURE, **kw):
        return [{"db": db, "name": f"{db}{dx}{new and new[:9]}{i}{kw}", "dx": [dx], "old": old, "new": new, "same": True, "hr": 134.0, "seconds": 10.0, **kw}
                for i in range(n)]

    def ok(*parts):
        v = [r for p in parts for r in p]
        return s.score(v, len(v))["accepted"]
    false, true = rows(5, d, "427084000") + rows(5, SURE, "427084000"), rows(23, SURE, "164890007") + rows(2, d, "164890007")
    assert ok(false, true) and not s.score(false + true)["accepted"]
    assert not ok(false, rows(1, SURE, "1"), true) and not ok(false, true, rows(1, d, "AFLT"))
    assert not ok(rows(20, d, "1", "chap"), rows(3, d, "1"), rows(5, SURE, "1"), true)          # outside Chapman 3 of 8
    assert not ok(false, true, rows(1, None, "x")) and not ok(false, true, rows(1, SURE, "x", old=None))
    assert not ok(false, true, [{**rows(1, SURE, "164890007")[0], "same": False}])
    assert not ok(false, true, [{"db": "geo", "name": "e", "dx": [], "error": "boom"}])
    assert not ok(false) and not ok(true) and not ok([])
    got = s.score(false + true + rows(1, d, "426761007"), 36)
    assert len(got["'sinus rather' said of a labelled flutter"]) == 2 and len(got["'sinus rather' said of a labelled SVT / atrial tachycardia"]) == 1
