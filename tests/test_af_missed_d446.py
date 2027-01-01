"""D446: no AF or flutter named, but the network is sure of one: a line of its own says it is possible; all else stays."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

import cardiolens.ml.af_check as A
import cardiolens.pipeline as P
from cardiolens.clinical_context import advise
from cardiolens.config import load_norms
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer1_ingestion import generate_synthetic_ecg
from cardiolens.layer5_causal.engine import _standalone_codes
from cardiolens.serial.compare import compare

CODE = "possible_af_flutter"
ADULT = load_norms("adult")
STAYS = ("first_degree_av_block", "pr_borderline", "sinus_pause", "sinus_bradycardia", "sinus_tachycardia", "irregular_rhythm", "supraventricular_ectopy",
         "ventricular_ectopy", "atrial_bigeminy", "ectopic_atrial_rhythm", "long_qt", "st_elevation", "rbbb", "possible_wpw", "electrical_alternans",
         "left_atrial_enlargement", "supraventricular_tachycardia")


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setattr(P, "AF_MISSED", True)


def _f(code, ru=None):
    return Finding(code=code, group="rhythm", label_ru=ru or code, label_uz=code, confidence=0.8)


def _run(monkeypatch, p, codes=("sinus_rhythm",), hr=63.0, norms=ADULT, repeat=False, even=None):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: p)
    fs, audit = FindingSet(findings=[_f(c) for c in codes]), []
    P._af_missed_by_net(None, NS(heart_rate_bpm=hr, beats_by_repeat=repeat, rhythm_regular=even), norms, fs, audit)
    return fs, audit


def test_the_line_and_what_it_takes_back(monkeypatch):
    fs, audit = _run(monkeypatch, 0.93, ("sinus_rhythm", "sinus_arrhythmia", *STAYS))
    assert [f.code for f in fs.findings] == [*STAYS, CODE]
    assert all((f.label_ru, f.label_uz, f.confidence) == (f.code, f.code, 0.8) for f in fs.findings[:-1])
    f = fs.by_code(CODE)
    assert f.label_ru == ("Возможно трепетание или фибрилляция предсердий (ЧСС 63.0/мин): автоматически не подтверждено — проверьте в II, III, aVF и V1, "
                          "зубцы P это или волны трепетания; при ровном ритме трепетание вероятнее фибрилляции")
    assert f.label_uz.startswith("Bo'lmachalar titrashi yoki fibrillyatsiyasi bo'lishi mumkin (YUT 63.0/daq)") and f.label_uz.endswith("ko'proq")
    assert f.confidence == 0.5 and not f.critical and f.evidence_map() == {"af_net_p": "0.930"} and "D446" in audit[0]
    assert "(" not in _run(monkeypatch, 0.93, hr=None)[0].by_code(CODE).label_ru


@pytest.mark.parametrize(("hr", "note"), [(40.0, True), (54.9, True), (55.0, False), (90.0, False)])
def test_a_slow_rhythm_asks_to_rule_out_an_av_block(monkeypatch, hr, note):
    """Review: JS12482, 40/min, a complete block with a flutter."""
    f = _run(monkeypatch, 0.93, hr=hr)[0].by_code(CODE)
    assert f.label_ru.endswith("исключите АВ-блокаду II–III степени (проверьте зубцы P)") is note and ("AV blokadani" in f.label_uz) is note


def test_rather_not_af_does_not_stand_beside_it(monkeypatch):
    """Review: JS18944, E01586, A07955: "a P with a constant PR: rather not AF" (D393)."""
    f = _run(monkeypatch, 0.93, ("irregular_rhythm_p_before_qrs",))[0].by_code("irregular_rhythm_p_before_qrs")
    assert (f.label_ru, f.label_uz) == (P.IRREGULAR_PLAIN_RU, P.IRREGULAR_PLAIN_UZ)


def test_nor_does_the_same_p_line(monkeypatch):
    """Review: on 14 of 149 hints "the same P before most QRS: AF is not confirmed" (D361) stood beside it; other words of that code stay."""
    monkeypatch.setattr(A, "af_net_probability", lambda sig: 0.9)
    for ru, after in ((P.SAME_P_RU, P.IRREGULAR_PLAIN_RU), ("Нерегулярный ритм (исключить ФП)", "Нерегулярный ритм (исключить ФП)")):
        fs = FindingSet(findings=[_f("irregular_rhythm", ru)])
        P._af_missed_by_net(None, NS(heart_rate_bpm=80.0, beats_by_repeat=False, rhythm_regular=False), ADULT, fs, [])
        assert fs.by_code("irregular_rhythm").label_ru == after and CODE in fs.codes()
    assert P.SAME_P_RU.startswith("Нерегулярный ритм; перед большинством комплексов") and P.SAME_P_RU.endswith("проверьте по записи")


@pytest.mark.parametrize(("hr", "even", "said"), [(230.0, True, False), (175.1, True, False), (175.0, True, True), (230.0, False, True), (230.0, None, True)])
def test_not_over_half_the_fastest_flutter_in_an_even_rhythm(monkeypatch, hr, even, said):
    """D434; review: JS10332, a re-entrant tachycardia of 230 a minute."""
    assert (CODE in _run(monkeypatch, 0.9, hr=hr, even=even)[0].codes()) is said


@pytest.mark.parametrize("p", [None, float("nan"), 0.0, P.AF_MISSED_MIN_P - 0.001])
def test_an_unsure_network_changes_nothing(monkeypatch, p):
    fs, audit = _run(monkeypatch, p)
    assert fs.codes() == {"sinus_rhythm"} and not audit


@pytest.mark.parametrize("code", ["atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter", "paced_rhythm", "pacemaker_said",
                                  "complete_av_block", "second_degree_av_block_mobitz1", "probable_av_block_2to1", "slow_wide_escape_rhythm",
                                  "poor_quality_signal", "rhythm_unread", "pacing_without_answer", "ventricular_tachycardia", "ventricular_fibrillation",
                                  "wide_complex_tachycardia", "wide_qrs_tachycardia"])
def test_silent_beside_what_already_says_it_or_stands_against_it(monkeypatch, code):
    fs, audit = _run(monkeypatch, 1.0, ("sinus_rhythm", code))
    assert fs.codes() == {"sinus_rhythm", code} and not audit


def test_the_edges(monkeypatch):
    assert P.AF_MISSED_MIN_P == 0.6 and _run(monkeypatch, 0.6)[1]
    assert not _run(monkeypatch, 1.0, norms=load_norms("pediatric"))[1] and not _run(monkeypatch, 1.0, repeat=True)[1]
    monkeypatch.setattr(P, "AF_MISSED", False)
    assert not _run(monkeypatch, 1.0)[1]


def _site(monkeypatch, p, mode="A", symptoms=(), vf=False, **kw):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: p)
    sig = generate_synthetic_ecg(**{"heart_rate_bpm": 72, "seed": 5, "age_years": 60.0, "pr_ms": 240.0, **kw})
    sig.context.symptoms = list(symptoms)
    return P.run_pipeline(sig, mode=mode)


def test_the_whole_site_changes_the_rhythm_name_only(monkeypatch):
    a, b = _site(monkeypatch, 0.5), _site(monkeypatch, 0.95)
    assert {"sinus_rhythm", "first_degree_av_block"} <= a.findings.codes() and a.findings.codes() - {"sinus_rhythm"} == b.findings.codes() - {CODE}
    assert CODE in b.findings.codes() and CODE not in a.findings.codes() and a.measurements == b.measurements
    lines = [[f for f in x.findings.findings if f.code not in ("sinus_rhythm", CODE)] for x in (a, b)]
    assert lines[0] == lines[1] and [x.code for x in a.safety.alerts] == [x.code for x in b.safety.alerts]
    assert CODE not in b.causal_graph.implausible_flags and {CODE, "possible_atrial_fibrillation"} <= _standalone_codes()


def test_it_never_opens_or_joins_the_vf_alert(monkeypatch):
    """Review: a possible AF opens the soft VF gate; the hint comes after it and is silent beside its alert."""
    monkeypatch.setattr(P, "vf_soft_share", lambda mts: 1.0)
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (False, [object()]))
    monkeypatch.setattr(P, "vf_is_harmonic", lambda *a, **k: False)
    assert "ventricular_fibrillation" not in _site(monkeypatch, 0.95).findings.codes()
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (True, [object()]))
    codes = _site(monkeypatch, 0.95).findings.codes()
    assert "ventricular_fibrillation" in codes and CODE not in codes


def test_palpitations_are_not_told_there_is_no_arrhythmia(monkeypatch):
    assert "аритмии нет" in str(_site(monkeypatch, 0.5, symptoms=["palpitations"]).symptom_advice)
    assert "аритмии нет" not in str(_site(monkeypatch, 0.95, symptoms=["palpitations"]).symptom_advice)
    for code in (CODE, "possible_atrial_fibrillation"):
        assert not advise(["palpitations"], None, {code}, {code: "x"})


@pytest.mark.parametrize(("now", "resolved"), [(CODE, False), ("possible_atrial_fibrillation", False), ("sinus_rhythm", True)])
def test_a_former_af_is_not_called_resolved(now, resolved):
    d = compare(FindingSet(findings=[_f(now)]), Measurements(), FindingSet(findings=[_f("atrial_fibrillation")]), Measurements()).deltas
    assert any("Разрешилось" in x.label_ru for x in d) is resolved


@pytest.mark.parametrize("mode", ["A", "B"])
def test_mode_b_sends_it_to_a_doctor(monkeypatch, mode):
    import cardiolens.layer6_interpret as L6

    real = L6.decide_mode
    monkeypatch.setattr(L6, "decide_mode", lambda requested, *a, **k: real(requested, *a, **{**k, "min_overall": 0.0}))
    r = _site(monkeypatch, 0.95, mode=mode).report
    assert (r.mode, r.escalation_reason) == (("escalate", "возможна фибрилляция или трепетание предсердий — нужен просмотр врача") if mode == "B" else ("A", r.escalation_reason))


def test_not_on_a_photo_the_site_refused(monkeypatch):
    from cardiolens.layer1_ingestion.strip import SCALE_CONFLICT_NOTE

    monkeypatch.setattr(A, "af_net_probability", lambda sig: 0.95)
    for note, said in (("", True), (SCALE_CONFLICT_NOTE, False)):
        sig = generate_synthetic_ecg(heart_rate_bpm=72, seed=5, age_years=60.0)
        sig.provenance.digitized, sig.provenance.notes = True, [note] if note else []
        codes = P.run_pipeline(sig, mode="A").findings.codes()
        assert (CODE in codes) is said and ("photo_unreliable" in codes) is not said


def test_the_trial_counts_it_for_either_rhythm():
    from cardiolens.trial import REF

    assert CODE in REF["AF"] and CODE in REF["AFL"]


def test_it_is_off_until_it_is_accepted():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(P.__file__).read_text(encoding="utf-8"))
    assert [n.value.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "AF_MISSED"] == [False]
