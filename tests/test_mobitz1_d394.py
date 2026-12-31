"""D394 / D395: second-degree AV block Mobitz I (Wenckebach) by the D366 P detections — Wenckebach events in two
leads, HR < 90."""
from types import SimpleNamespace

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.clinical_context import ARRHYTHMIA, SYNCOPE_ORDER, SYNCOPE_RHYTHM
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Evidence, Finding, FindingSet
from cardiolens.layer3_measure import p_resid
from cardiolens.safety.critical import _AV_BLOCK_NAMED

FS = 500
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
CODE = "second_degree_av_block_mobitz1"


@pytest.fixture(autouse=True)
def _no_pr_rerun(monkeypatch):
    """The stub signal has no patient for the PR rule (D371) the rule re-runs; tested on its own below. The rule is
    tested switched on whatever the flag."""
    monkeypatch.setattr(P, "_pr_after_af_withdrawn", lambda *a, **k: None)
    monkeypatch.setattr(P, "MOBITZ1_P", True)
    monkeypatch.setattr(P, "AVB2_BY_P", False)       # the D394 rule alone; D432 has tests/test_avb2_by_p_d432.py


def _wenck(groups=3, pp=0.8, prs=(0.16, 0.22, 0.26)):
    """4:3 Wenckebach: P every ``pp`` s, PR lengthening over the group, the last P of each group blocked.
    Returns (P centres, R peaks) at 500 Hz."""
    p, r = [], []
    t = 0.3
    for _ in range(groups):
        for pr in prs:
            p.append(t)
            r.append(t + pr)
            t += pp
        p.append(t)                       # blocked
        t += pp
    p.append(t)
    r.append(t + prs[0])
    return (np.array(p) * FS).astype(int), (np.array(r) * FS).astype(int)


def _sig(digitized=False, leads=LEADS):
    return SimpleNamespace(sampling_rate_hz=FS, lead_names=leads, lead=lambda ln: np.full(5000, float(LEADS.index(ln))),
                           provenance=SimpleNamespace(digitized=digitized))


def _run(monkeypatch, codes, det=None, age_group="adult", digitized=False, leads=LEADS, rp=None, hr=56.0):
    p, r = _wenck()
    rp = r if rp is None else rp
    det = det if det is not None else {"II": p, "V1": p}
    monkeypatch.setattr(p_resid, "available", lambda: True)
    monkeypatch.setattr(p_resid, "p_raw", lambda x, fs, rp500: det.get(LEADS[int(x[0])]))
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    m = Measurements(heart_rate_bpm=hr, r_peaks_samples=list(map(int, rp)))
    audit: list[str] = []
    P._mobitz1_by_p(_sig(digitized, leads), m, {"age_group": age_group}, fs, audit)
    return fs, audit


def test_frozen(monkeypatch):
    monkeypatch.undo()
    assert P.MOBITZ1_P is True                    # D395 accepted (4.12); D394 alone was not
    assert P.MOBITZ1_LEADS == ("II", "V1", "III", "aVF") and P.MOBITZ1_MIN_LEADS == 2
    assert (P.MOBITZ1_PAUSE, P.MOBITZ1_PR_S, P.MOBITZ1_PR_DROP_S, P.MOBITZ1_PP_TOL, P.MOBITZ1_PROG_TOL_S) == (
        (1.25, 2.2), (0.08, 0.45), 0.04, 0.2, 0.01)
    assert P.MOBITZ1_HR_MAX == 90.0                 # D395


def test_events_on_wenckebach():
    p, r = _wenck()
    assert P.wenckebach_events(p, r) == 3


def test_no_events_on_sinus_or_without_the_pattern():
    p, r = _wenck()
    # Regular sinus rhythm, constant PR: no pause.
    sp = np.arange(0.3, 9.5, 0.8)
    assert P.wenckebach_events((sp * FS).astype(int), ((sp + 0.16) * FS).astype(int)) == 0
    # The blocked P not seen (hidden in T): no event.
    blocked = set(p.tolist()) - {int(x - 0.16 * FS) for x in r} - {int(x - 0.22 * FS) for x in r} \
        - {int(x - 0.26 * FS) for x in r}
    assert blocked and P.wenckebach_events(np.array(sorted(set(p.tolist()) - blocked)), r) == 0
    # The PR does not shorten after the pause (constant PR): not Wenckebach.
    p2, r2 = _wenck(prs=(0.2, 0.2, 0.2))
    assert P.wenckebach_events(p2, r2) == 0
    # A premature blocked P (blocked PAC): the P-P around it are unequal.
    pac = np.array([x - int(0.3 * FS) if x in blocked else x for x in p.tolist()])
    assert P.wenckebach_events(pac, r) == 0
    assert P.wenckebach_events(None, r) == 0 and P.wenckebach_events(p, r[:3]) == 0


def test_named_and_af_withdrawn(monkeypatch):
    fs, audit = _run(monkeypatch, ["atrial_fibrillation", "irregular_rhythm", "sinus_bradycardia", "lvh"])
    assert fs.codes() == {CODE, "lvh"}
    f = fs.by_code(CODE)
    assert "Мобитц I" in f.label_ru and "Venkebax" in f.label_uz and not f.critical
    # D396: cautious — Mobitz II is not ruled out by the rule
    assert "вероятно Мобитц I" in f.label_ru and "исключите Мобитц II" in f.label_ru
    assert "ehtimol Mobits I" in f.label_uz and "Mobits II ni istisno" in f.label_uz
    assert any(e.feature == "wenckebach_events_II" and e.value == "3" for e in f.evidence)
    assert any("(D394)" in a for a in audit)


def test_sinus_arrhythmia_and_possible_af_withdrawn(monkeypatch):
    fs, _ = _run(monkeypatch, ["sinus_rhythm", "sinus_arrhythmia"])
    assert fs.codes() == {"sinus_rhythm", CODE}
    fs, _ = _run(monkeypatch, ["possible_atrial_fibrillation"])
    assert fs.codes() == {CODE}


def test_pr_rule_runs_only_after_af_withdrawn(monkeypatch):
    seen = []
    monkeypatch.setattr(P, "_pr_after_af_withdrawn", lambda sig, m, findings, audit, norms=None: seen.append(
        findings.codes()))
    _run(monkeypatch, ["sinus_rhythm"])
    assert not seen
    _run(monkeypatch, ["atrial_fibrillation"])
    assert seen and "atrial_fibrillation" not in seen[0]


def test_qtc_after_af_withdrawn(monkeypatch):
    p, r = _wenck()
    monkeypatch.setattr(p_resid, "available", lambda: True)
    monkeypatch.setattr(p_resid, "p_raw", lambda x, fs, rp500: p)
    q = Finding(code="qtc_unreliable_af", group="interval", label_ru="q", label_uz="q", confidence=0.6,
                evidence=[Evidence(feature="qtc_ms", value="510"), Evidence(feature="formula", value="Fridericia")])
    fs = FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="a", label_uz="a",
                                      confidence=0.8), q])
    P._mobitz1_by_p(_sig(), Measurements(heart_rate_bpm=56.0, r_peaks_samples=r.tolist()), {}, fs, [])
    assert "long_qt" in fs.codes() and "qtc_unreliable_af" not in fs.codes()


def test_one_lead_is_not_enough_two_of_four_are(monkeypatch):
    p, _ = _wenck()
    fs, audit = _run(monkeypatch, ["atrial_fibrillation"], det={"II": p})
    assert fs.codes() == {"atrial_fibrillation"} and not audit
    fs, _ = _run(monkeypatch, ["atrial_fibrillation"], det={"III": p, "aVF": p})
    assert fs.codes() == {CODE}


@pytest.mark.parametrize("kw", [
    {"age_group": "pediatric"},
    {"hr": 90.0},                                            # D395
    {"hr": 120.0},
    {"hr": None},
    {"digitized": True},
    {"codes": ["paced_rhythm"]},
    {"codes": ["atrial_flutter"]},
    {"codes": ["wide_qrs_tachycardia"]},
    {"codes": ["ventricular_tachycardia"]},
    {"codes": ["complete_av_block", "irregular_rhythm"]},   # the critical alert stays (D394: owner's decision)
    {"codes": ["probable_av_block_2to1"]},
])
def test_gates(monkeypatch, kw):
    codes = kw.pop("codes", ["atrial_fibrillation"])
    fs, audit = _run(monkeypatch, codes, **kw)
    assert fs.codes() == set(codes) and not audit


def test_too_few_qrs_flag_off_and_no_detector(monkeypatch):
    _p, r = _wenck()
    fs, audit = _run(monkeypatch, ["atrial_fibrillation"], rp=r[:3])
    assert fs.codes() == {"atrial_fibrillation"} and not audit
    monkeypatch.setattr(P, "MOBITZ1_P", False)
    fs, audit = _run(monkeypatch, ["atrial_fibrillation"])
    assert fs.codes() == {"atrial_fibrillation"} and not audit
    monkeypatch.setattr(P, "MOBITZ1_P", True)
    fs, audit = _run(monkeypatch, ["atrial_fibrillation"], det={})        # the detector returns None
    assert fs.codes() == {"atrial_fibrillation"} and not audit
    monkeypatch.setattr(p_resid, "available", lambda: False)
    fs = FindingSet(findings=[])
    P._mobitz1_by_p(_sig(), Measurements(heart_rate_bpm=56.0, r_peaks_samples=r.tolist()), {}, fs, [])
    assert not fs.codes()


def test_ratio_pause_not_named_under_mobitz1():
    from cardiolens.config import load_app_config
    pc = load_app_config().pause
    m = Measurements(heart_rate_bpm=56.0, r_peaks_samples=[0, 400, 800, 1550, 1950], max_rr_ms=1500.0,
                     pause_ratio=1.9)
    assert pc.finding_ms > 1500 and pc.ratio <= 1.9
    assert P._pause_finding(m, pc, {"sinus_rhythm"}, set()) is not None
    assert P._pause_finding(m, pc, {"sinus_rhythm", CODE}, set()) is None


def test_code_is_wired():
    assert CODE in _AV_BLOCK_NAMED and CODE in SYNCOPE_RHYTHM and CODE in SYNCOPE_ORDER and CODE in ARRHYTHMIA
