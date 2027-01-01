"""D445: an SVT named by the rate alone is worded as rather a sinus tachycardia where the network sees one; nothing else changes."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

import cardiolens.ml.svt_check as N
import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer1_ingestion import generate_synthetic_ecg

SVT = "supraventricular_tachycardia"
SURE, FLUTTER = "Суправентрикулярная тахикардия (ЧСС 160/мин, регулярная узкокомплексная", "; исключить трепетание предсердий 2:1"


def _run(monkeypatch, p, hr=160.0, age=40.0, ru=SURE + ")", norms=None, confidence=0.7):
    monkeypatch.setattr(N, "svt_probability", lambda sig: p)
    f = Finding(code=SVT, group="rhythm", label_ru=ru, label_uz="uz", confidence=confidence)
    audit: list[str] = []
    P._svt_doubted_by_net(NS(patient=NS(age_years=age)), NS(heart_rate_bpm=hr), norms or {}, FindingSet(findings=[f]), audit)
    return f, audit


def test_the_wording_changes_and_the_code_stays(monkeypatch):
    f, audit = _run(monkeypatch, 0.05)
    assert f.code == SVT and f.confidence == 0.5 and f.evidence_map()["svt_doubt_p"] == "0.050" and "D445" in audit[0]
    assert "ЧСС 160.0/мин" in f.label_ru and "вероятнее синусовая, но не исключена суправентрикулярная" in f.label_ru
    assert "YUT 160.0/daq" in f.label_uz and "supraventrikulyar taxikardiya istisno qilinmagan" in f.label_uz
    assert "трепетание" not in f.label_ru and "titrash" not in f.label_uz
    assert _run(monkeypatch, 0.05, confidence=0.4)[0].confidence == 0.4          # never raised


def test_near_150_the_flutter_is_still_named(monkeypatch):
    f, _ = _run(monkeypatch, 0.05, hr=148.0, ru=SURE + FLUTTER + ")")
    assert "трепетание предсердий 2:1" in f.label_ru and "2:1 bo'lmachalar titrashi" in f.label_uz


@pytest.mark.parametrize("kw", [{"p": None}, {"p": float("nan")}, {"p": P.SVT_DOUBT_MAX_P}, {"p": 0.9}, {"p": 0.0, "hr": 181.0},
                                {"p": 0.0, "hr": None}, {"p": 0.0, "norms": {"age_group": "pediatric"}},
                                {"p": 0.0, "ru": "Похоже на суправентрикулярную тахикардию у ребёнка"}])
def test_what_keeps_the_svt_as_it_is(monkeypatch, kw):
    ru = kw.get("ru", SURE + ")")
    f, audit = _run(monkeypatch, **kw)
    assert f.label_ru == ru and f.confidence == 0.7 and not f.evidence and not audit


def test_the_limits_are_those_accepted(monkeypatch):
    assert P.SVT_DOUBT is True and P.SVT_DOUBT_MAX_P == 0.3
    assert _run(monkeypatch, 0.0, hr=180.0)[1] and _run(monkeypatch, 0.0, age=None, hr=210.0)[1]       # 220 - 40; no age: 220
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
    assert P._short_label(b).endswith("трепетание предсердий 2:1")                     # quoted elsewhere without what to check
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
