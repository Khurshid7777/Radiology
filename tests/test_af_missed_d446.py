"""D446: no AF or flutter named, but the network is sure of one: the line says it is possible; the rate and the alerts stay."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

import cardiolens.ml.af_check as A
import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer1_ingestion import generate_synthetic_ecg
from cardiolens.layer5_causal.engine import _standalone_codes

CODE = "possible_atrial_fibrillation"


def _run(monkeypatch, p, codes=("sinus_rhythm",), hr=63.0, norms=None):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: p)
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.8) for c in codes])
    audit: list[str] = []
    P._af_missed_by_net(None, NS(heart_rate_bpm=hr), norms or {}, fs, audit)
    return fs, audit


def test_the_line_and_what_it_takes_back(monkeypatch):
    fs, audit = _run(monkeypatch, 0.93, ("sinus_rhythm", "sinus_arrhythmia", "supraventricular_ectopy", "first_degree_av_block", "pr_borderline",
                                         "sinus_tachycardia", "irregular_rhythm", "st_depression", "rbbb"))
    assert fs.codes() == {CODE, "sinus_tachycardia", "irregular_rhythm", "st_depression", "rbbb"}
    f = fs.by_code(CODE)
    assert f.label_ru.startswith("Возможно трепетание или фибрилляция предсердий (ЧСС 63.0/мин): автоматически не подтверждено")
    assert f.label_ru.endswith("зубцы P это или волны трепетания; при ровном ритме вероятнее трепетание") and "II, III, aVF и V1" in f.label_ru
    assert f.label_uz.startswith("Bo'lmachalar titrashi yoki fibrillyatsiyasi bo'lishi mumkin (YUT 63.0/daq)")
    assert "{hr}" not in f.label_ru + f.label_uz and f.confidence == 0.5 and not f.critical and f.evidence_map() == {"af_net_p": "0.930"}
    assert "D446" in audit[0] and "first_degree_av_block" in audit[0]
    assert "(" not in _run(monkeypatch, 0.93, hr=None)[0].by_code(CODE).label_ru


@pytest.mark.parametrize("p", [None, float("nan"), 0.0, P.AF_MISSED_MIN_P - 0.001])
def test_an_unsure_network_changes_nothing(monkeypatch, p):
    fs, audit = _run(monkeypatch, p)
    assert fs.codes() == {"sinus_rhythm"} and not audit


@pytest.mark.parametrize("code", ["atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter", "paced_rhythm", "pacemaker_said",
                                  "complete_av_block", "second_degree_av_block_mobitz1", "slow_wide_escape_rhythm", "ventricular_tachycardia",
                                  "wide_complex_tachycardia", "wide_qrs_tachycardia"])
def test_silent_beside_what_already_says_it_or_stands_against_it(monkeypatch, code):
    fs, audit = _run(monkeypatch, 1.0, ("sinus_rhythm", code))
    assert fs.codes() == {"sinus_rhythm", code} and not audit


def test_not_for_children_nor_with_the_switch_off(monkeypatch):
    assert not _run(monkeypatch, 1.0, norms={"age_group": "pediatric"})[1]
    monkeypatch.setattr(P, "AF_MISSED", False)
    assert not _run(monkeypatch, 1.0)[1]
    assert P.AF_MISSED_MIN_P == 0.8


def _site(monkeypatch, p, mode="A", **kw):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: p)
    return P.run_pipeline(generate_synthetic_ecg(heart_rate_bpm=72, seed=5, age_years=60.0, **kw), mode=mode)


def test_the_whole_site(monkeypatch):
    a, b = _site(monkeypatch, 0.5), _site(monkeypatch, 0.95)
    assert "sinus_rhythm" in a.findings.codes() and CODE not in a.findings.codes()
    assert CODE in b.findings.codes() and "sinus_rhythm" not in b.findings.codes()
    assert a.measurements == b.measurements and [x.code for x in a.safety.alerts] == [x.code for x in b.safety.alerts]
    assert CODE not in b.causal_graph.implausible_flags and CODE in _standalone_codes()       # not "an artefact or swapped electrodes"


def test_mode_b_sends_it_to_a_doctor_with_the_right_reason(monkeypatch):
    import cardiolens.layer6_interpret as L6

    real = L6.decide_mode
    monkeypatch.setattr(L6, "decide_mode", lambda requested, *a, **k: real(requested, *a, **{**k, "min_overall": 0.0}))
    r = _site(monkeypatch, 0.95, mode="B").report
    assert r.mode == "escalate" and r.escalation_reason == "возможна фибрилляция или трепетание предсердий — нужен просмотр врача"
