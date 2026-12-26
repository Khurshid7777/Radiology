"""D427: a confident AF the network does not see is worded as a possible one; nothing else changes."""
from __future__ import annotations

import pytest

import cardiolens.ml.af_check as A
import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet
from test_af_net_d426 import RR, _uneven_record

SURE = "Фибрилляция предсердий (нерегулярный ритм, отсутствие P)"


def _run(monkeypatch, p, extra=(), ru=SURE + ", частый ответ желудочков", norms=None, code="atrial_fibrillation"):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: p)
    fs = FindingSet(findings=[Finding(code=code, group="rhythm", label_ru=ru,
                                      label_uz="Bo'lmachalar fibrillyatsiyasi (notekis ritm, P yo'q)", confidence=0.7),
                              *(Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in extra)])
    audit: list[str] = []
    P._af_doubted_by_net(None, norms or {}, fs, audit)
    return fs.by_code(code), audit


def test_the_wording_changes_and_the_code_stays(monkeypatch):
    f, audit = _run(monkeypatch, 0.03)
    assert f.label_ru.startswith("Возможна фибрилляция предсердий") and f.label_ru.endswith(", частый ответ желудочков")
    assert "проверьте зубцы P" in f.label_ru and "отсутствие P" not in f.label_ru
    assert f.label_uz.startswith("Bo'lmachalar fibrillyatsiyasi bo'lishi mumkin") and "P yo'q" not in f.label_uz
    assert f.confidence == 0.5 and [(e.feature, e.value) for e in f.evidence] == [("af_net_p", "0.030")]
    assert "D427" in audit[0]


@pytest.mark.parametrize("p", [None, 0.08, 0.99, float("nan")])
def test_a_seen_af_or_no_answer_changes_nothing(monkeypatch, p):
    f, audit = _run(monkeypatch, p)
    assert f.label_ru.startswith(SURE) and f.confidence == 0.7 and not f.evidence and not audit


@pytest.mark.parametrize("extra", ["paced_rhythm", "atrial_flutter", "wide_qrs_tachycardia", "ventricular_tachycardia"])
def test_not_beside_a_pacemaker_flutter_or_a_wide_tachycardia(monkeypatch, extra):
    assert _run(monkeypatch, 0.0, (extra,))[0].label_ru.startswith(SURE)


def test_not_for_children_nor_with_the_switch_off_nor_on_a_possible_af(monkeypatch):
    assert _run(monkeypatch, 0.0, norms={"age_group": "pediatric"})[0].label_ru.startswith(SURE)
    assert _run(monkeypatch, 0.0, ru="Возможна ФП", code="possible_atrial_fibrillation")[0].label_ru == "Возможна ФП"
    monkeypatch.setattr(P, "AF_NET_DOUBT", False)
    assert _run(monkeypatch, 0.0)[0].label_ru.startswith(SURE)


def test_the_rule_knows_the_label_the_site_writes():
    from pathlib import Path

    import cardiolens.layer4_findings.rules as R

    src = Path(R.__file__).read_text(encoding="utf-8")
    assert f'label_ru="{P._AF_SURE_RU}"' in src and f'label_uz="{P._AF_SURE_UZ}"' in src


def test_in_the_pipeline_only_the_text_of_the_af_differs(monkeypatch):
    from cardiolens.layer4_findings import detect_findings

    def sure(*a, **k):
        fs = detect_findings(*a, **k)
        fs.findings = [f for f in fs.findings if f.code not in ("atrial_fibrillation", "irregular_rhythm")]
        fs.findings.append(Finding(code="atrial_fibrillation", group="rhythm", label_ru=P._AF_SURE_RU,
                                   label_uz=P._AF_SURE_UZ, confidence=0.7))
        return fs
    monkeypatch.setattr(P, "detect_findings", sure)
    got = {}
    for p in (0.99, 0.0):
        monkeypatch.setattr(A, "af_net_probability", lambda sig, p=p: p)
        got[p] = P.run_pipeline(_uneven_record(RR), mode="A")
    a, b = got[0.99], got[0.0]
    assert a.findings.codes() == b.findings.codes() and "atrial_fibrillation" in b.findings.codes()
    assert sorted(x.code for x in a.safety.alerts) == sorted(x.code for x in b.safety.alerts)
    differs = [f.code for f in a.findings.findings if f.label_ru != b.findings.by_code(f.code).label_ru]
    assert differs == ["atrial_fibrillation"]
