"""D445: an SVT named by the rate alone is worded as rather a sinus tachycardia where the network sees one; nothing else changes."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

import cardiolens.ml.svt_check as N
import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer1_ingestion import generate_synthetic_ecg

SVT = "supraventricular_tachycardia"
SURE = "Суправентрикулярная тахикардия (ЧСС 160/мин, регулярная узкокомплексная)"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setattr(P, "SVT_DOUBT", True)


def _run(monkeypatch, p, hr=160.0, age=40.0, ru=SURE, norms=None, confidence=0.7, leads=LEADS, beside=(), repeat=False, photo=False):
    monkeypatch.setattr(N, "svt_probability", lambda sig: p)
    f = Finding(code=SVT, group="rhythm", label_ru=ru, label_uz="uz", confidence=confidence)
    fs = FindingSet(findings=[f, *(Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.5) for c in beside)])
    audit: list[str] = []
    P._svt_doubted_by_net(NS(patient=NS(age_years=age), lead_names=leads, provenance=NS(digitized=photo)), NS(heart_rate_bpm=hr, beats_by_repeat=repeat), norms or {}, fs, audit)
    return f, audit


def test_the_wording_changes_and_the_code_stays(monkeypatch):
    f, audit = _run(monkeypatch, 0.05)
    assert f.code == SVT and f.confidence == 0.5 and f.evidence_map()["svt_net_p"] == "0.050" and "D445" in audit[0]
    assert f.label_ru == ("Регулярная тахикардия с узкими QRS (ЧСС 160.0/мин): вероятнее синусовая, но не исключены суправентрикулярная и "
                          "трепетание предсердий 2:1 — проверьте зубец P: синусовый положителен в I, II, aVF и отрицателен в aVR; вторая "
                          "волна P может скрываться в T")
    for said in ("YUT 160.0/daq", "sinus taxikardiyasi ehtimoli ko'proq", "supraventrikulyar taxikardiya va 2:1 bo'lmachalar titrashi istisno",
                 "I, II, aVF da musbat, aVR da manfiy", "ikkinchi P to'lqini T ichida yashiringan bo'lishi mumkin"):
        assert said in f.label_uz
    assert _run(monkeypatch, 0.05, confidence=0.4)[0].confidence == 0.4          # never raised


@pytest.mark.parametrize("kw", [
    {"p": None}, {"p": float("nan")}, {"p": P.SVT_DOUBT_MAX_P}, {"p": 0.9}, {"p": 0.0, "hr": 181.0}, {"p": 0.0, "hr": None},
    {"p": 0.0, "age": None}, {"p": 0.0, "norms": {"age_group": "pediatric"}}, {"p": 0.0, "repeat": True}, {"p": 0.0, "photo": True},
    {"p": 0.0, "leads": ["V1"]}, {"p": 0.0, "leads": [x for x in LEADS if x != "II"]},
    {"p": 0.0, "ru": "Похоже на суправентрикулярную тахикардию у ребёнка"},
    *({"p": 0.0, "beside": (c,)} for c in ("atrial_flutter", "atrial_fibrillation", "possible_atrial_fibrillation", "ventricular_fibrillation",
                                            "ventricular_tachycardia", "wide_complex_tachycardia", "wide_qrs_tachycardia", "paced_rhythm"))])
def test_what_keeps_the_svt_as_it_is(monkeypatch, kw):
    f, audit = _run(monkeypatch, **kw)
    assert f.label_ru == kw.get("ru", SURE) and f.confidence == 0.7 and not f.evidence and not audit


def test_it_is_off_until_it_is_accepted():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(P.__file__).read_text(encoding="utf-8"))
    assert [n.value.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SVT_DOUBT"] == [False]


def test_the_limits_are_those_of_the_acceptance(monkeypatch):
    assert P.SVT_DOUBT_MAX_P == 0.3
    assert _run(monkeypatch, 0.0, hr=180.0)[1] and _run(monkeypatch, 0.0, leads=["ii"])[1]       # 220 - 40; the lead's name in any case
    monkeypatch.setattr(P, "SVT_DOUBT", False)
    assert not _run(monkeypatch, 0.0)[1]


def _whole(monkeypatch, p, hr=160.0):
    monkeypatch.setattr(N, "svt_probability", lambda sig: p)
    return P.run_pipeline(generate_synthetic_ecg(heart_rate_bpm=hr, seed=3, age_years=40.0, pr_ms=110.0, qt_ms=240.0), mode="B")


def test_the_whole_site_changes_the_line_only(monkeypatch):
    sure, doubt = _whole(monkeypatch, 0.9), _whole(monkeypatch, 0.01)
    a, b = sure.findings.by_code(SVT), doubt.findings.by_code(SVT)
    assert a.label_ru.startswith(P._SVT_SURE_RU) and P.RETROGRADE_P[0] in a.label_ru
    assert "вероятнее синусовая" in b.label_ru and P.RETROGRADE_P[0] not in b.label_ru and P.RETROGRADE_P[1] not in b.label_uz
    assert P._short_label(b).endswith("трепетание предсердий 2:1")     # quoted elsewhere without what to check
    rest = [[(f.code, f.label_ru, f.confidence) for f in x.findings.findings if f.code != SVT] for x in (sure, doubt)]
    assert rest[0] == rest[1] and sure.findings.codes() == doubt.findings.codes()
    assert [x.code for x in sure.safety.alerts] == [x.code for x in doubt.safety.alerts]
    assert sure.measurements == doubt.measurements and sure.report.mode == doubt.report.mode == "escalate"


@pytest.mark.parametrize(("p", "says"), [(0.9, "суправентрикулярная тахикардия —"), (0.01, "регулярная тахикардия, синусовая или суправентрикулярная —")])
def test_it_still_goes_to_a_doctor_with_the_right_reason(monkeypatch, p, says):
    import cardiolens.layer6_interpret as L6

    real = L6.decide_mode
    monkeypatch.setattr(L6, "decide_mode", lambda requested, *a, **k: real(requested, *a, **{**k, "min_overall": 0.0}))
    a = _whole(monkeypatch, p)
    assert a.report.mode == "escalate" and a.report.escalation_reason.startswith(says)


def test_not_beside_the_alert_of_the_vf_gate(monkeypatch):
    """Review: the VF gate adds its alert late; "rather sinus" must not stand beside "VT possible, assess the patient at once"."""
    real = P.detect_vf
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (True, real(*a, **k)[1]))
    a = _whole(monkeypatch, 0.0)
    assert "ventricular_fibrillation" in a.findings.codes()
    assert all("вероятнее синусовая" not in f.label_ru for f in a.findings.findings)
