"""D393: AF / possible AF is withdrawn when a P with a constant PR precedes nearly every QRS in both II and V1
(frequent atrial ectopy, atrial tachycardia with variable conduction)."""
from types import SimpleNamespace

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Evidence, Finding, FindingSet
from cardiolens.layer3_measure import p_resid

FS = 500
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


@pytest.fixture(autouse=True)
def _no_pr_rerun(monkeypatch):
    """The stub signal has no patient for the PR rule (D371) the rule re-runs; tested on its own below."""
    monkeypatch.setattr(P, "_pr_after_af_withdrawn", lambda *a, **k: None)


def _rp():
    """An irregular ventricular rhythm (RR 0.45-0.95 s)."""
    rr = [0.6, 0.45, 0.9, 0.5, 0.75, 0.95, 0.55, 0.7, 0.48, 0.85, 0.6, 0.65]
    return (np.cumsum([0.4] + rr) * FS).astype(int)


def _p_before(rp, pr_ms=160, jitter_ms=0):
    rng = np.random.default_rng(0)
    return np.array([q - int((pr_ms + rng.uniform(-jitter_ms, jitter_ms)) / 2) for q in rp])


def _sig(digitized=False, leads=LEADS):
    return SimpleNamespace(sampling_rate_hz=FS, lead_names=leads, lead=lambda ln: np.full(5000, float(LEADS.index(ln))),
                           provenance=SimpleNamespace(digitized=digitized))


def _run(monkeypatch, codes, det=None, age_group="adult", digitized=False, leads=LEADS):
    rp = _rp()
    det = det if det is not None else {"II": _p_before(rp), "V1": _p_before(rp, 150)}
    monkeypatch.setattr(p_resid, "available", lambda: True)
    monkeypatch.setattr(p_resid, "p_raw", lambda x, fs, rp500: det.get(LEADS[int(x[0])]))
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    m = Measurements(heart_rate_bpm=95.0, r_peaks_samples=rp.tolist())
    audit: list[str] = []
    P._af_withdrawn_by_p(_sig(digitized, leads), m, {"age_group": age_group}, fs, audit)
    return fs, audit


def test_rule_on_and_frozen():
    assert P.AF_P_BEFORE_QRS is True
    assert P.AF_P_LEADS == ("II", "V1")
    assert (P.AF_P_SHARE, P.AF_P_PR_IQR_MS, P.AF_P_WINDOW_S) == (0.8, 25.0, (0.08, 0.35))


def test_p_before_qrs_measure():
    rp = _rp()
    share, iqr = P.p_before_qrs(_p_before(rp), rp)
    assert share == 1.0 and iqr == 0.0
    share, _ = P.p_before_qrs(_p_before(rp)[::2], rp)
    assert share < 0.6
    assert P.p_before_qrs([], rp) is None and P.p_before_qrs(_p_before(rp), rp[:3]) is None
    # A P closer than 80 ms or farther than 350 ms from the R is not "before" it.
    assert P.p_before_qrs(rp - 30, rp)[0] == 0.0 and P.p_before_qrs(rp - 200, rp)[0] == 0.0


def test_af_withdrawn_and_named(monkeypatch):
    fs, audit = _run(monkeypatch, ["atrial_fibrillation", "irregular_rhythm", "lvh"])
    # "Irregular rhythm (rule out AF)" goes too: the new finding says the rhythm is irregular and why.
    assert fs.codes() == {"irregular_rhythm_p_before_qrs", "lvh"}
    f = fs.by_code("irregular_rhythm_p_before_qrs")
    assert "скорее не ФП" in f.label_ru and "ehtimol BF emas" in f.label_uz and not f.critical
    assert "АВ-блокаду" not in f.label_ru                      # HR 95
    assert any("(D393)" in a for a in audit)


def test_slow_rhythm_keeps_av_block_hint(monkeypatch):
    rp = _rp()
    det = {"II": _p_before(rp), "V1": _p_before(rp)}
    monkeypatch.setattr(p_resid, "available", lambda: True)
    monkeypatch.setattr(p_resid, "p_raw", lambda x, fs, rp500: det.get(LEADS[int(x[0])]))
    fs = FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="a", label_uz="a",
                                      confidence=0.8)])
    P._af_withdrawn_by_p(_sig(), Measurements(heart_rate_bpm=52.0, r_peaks_samples=rp.tolist()), {}, fs, [])
    f = fs.by_code("irregular_rhythm_p_before_qrs")
    assert "исключите АВ-блокаду II степени" in f.label_ru and "AV blokadani istisno" in f.label_uz


def test_pr_rule_runs_after_af_withdrawn(monkeypatch):
    seen = []
    monkeypatch.setattr(P, "_pr_after_af_withdrawn", lambda sig, m, findings, audit, norms=None: seen.append(
        findings.codes()))
    _run(monkeypatch, ["atrial_fibrillation"])
    assert seen and "atrial_fibrillation" not in seen[0]


def test_possible_af_withdrawn(monkeypatch):
    fs, _ = _run(monkeypatch, ["possible_atrial_fibrillation", "irregular_rhythm"])
    assert "possible_atrial_fibrillation" not in fs.codes() and "irregular_rhythm_p_before_qrs" in fs.codes()


def test_qtc_after_af_withdrawn(monkeypatch):
    rp = _rp()
    det = {"II": _p_before(rp), "V1": _p_before(rp)}
    monkeypatch.setattr(p_resid, "available", lambda: True)
    monkeypatch.setattr(p_resid, "p_raw", lambda x, fs, rp500: det.get(LEADS[int(x[0])]))
    q = Finding(code="qtc_unreliable_af", group="interval", label_ru="q", label_uz="q", confidence=0.6,
                evidence=[Evidence(feature="qtc_ms", value="510"), Evidence(feature="formula", value="Fridericia")])
    fs = FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="a", label_uz="a",
                                      confidence=0.8), q])
    P._af_withdrawn_by_p(_sig(), Measurements(heart_rate_bpm=95.0, r_peaks_samples=rp.tolist()), {}, fs, [])
    assert "long_qt" in fs.codes() and "qtc_unreliable_af" not in fs.codes()


def test_one_lead_is_not_enough(monkeypatch):
    rp = _rp()
    fs, audit = _run(monkeypatch, ["atrial_fibrillation"], det={"II": _p_before(rp)})
    assert "atrial_fibrillation" in fs.codes() and not audit
    fs, _ = _run(monkeypatch, ["atrial_fibrillation"], det={"II": _p_before(rp), "V1": _p_before(rp)[::2]})
    assert "atrial_fibrillation" in fs.codes()


def test_variable_pr_keeps_af(monkeypatch):
    rp = _rp()
    det = {"II": _p_before(rp, 200, jitter_ms=100), "V1": _p_before(rp, 200, jitter_ms=100)}
    fs, _ = _run(monkeypatch, ["atrial_fibrillation"], det=det)
    assert "atrial_fibrillation" in fs.codes()


def test_gates(monkeypatch):
    for kw in ({"age_group": "pediatric"}, {"digitized": True}, {"leads": tuple(x for x in LEADS if x != "V1")}):
        fs, _ = _run(monkeypatch, ["atrial_fibrillation"], **kw)
        assert "atrial_fibrillation" in fs.codes(), kw
    for extra in ("atrial_flutter", "paced_rhythm", "wide_qrs_tachycardia", "ventricular_tachycardia"):
        fs, _ = _run(monkeypatch, ["atrial_fibrillation", extra])
        assert "atrial_fibrillation" in fs.codes(), extra
    fs, audit = _run(monkeypatch, ["sinus_rhythm"])          # no AF named: nothing to do
    assert fs.codes() == {"sinus_rhythm"} and not audit


def test_flag_off(monkeypatch):
    monkeypatch.setattr(P, "AF_P_BEFORE_QRS", False)
    fs, _ = _run(monkeypatch, ["atrial_fibrillation"])
    assert "atrial_fibrillation" in fs.codes()


def test_detector_unavailable_keeps_af(monkeypatch):
    rp = _rp()
    monkeypatch.setattr(p_resid, "available", lambda: True)
    monkeypatch.setattr(p_resid, "p_raw", lambda x, fs, rp500: None)
    fs = FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="a", label_uz="a",
                                      confidence=0.8)])
    P._af_withdrawn_by_p(_sig(), Measurements(heart_rate_bpm=95.0, r_peaks_samples=rp.tolist()), {}, fs, [])
    assert "atrial_fibrillation" in fs.codes()


def test_p_train_still_grid_gated(monkeypatch):
    """p_train = grid_gate(p_raw) — the D391/D392 input is unchanged by the D393 split."""
    raw = np.array([100, 500, 900, 1300, 1700, 2100, 333])
    monkeypatch.setattr(p_resid, "p_raw", lambda x, fs, rp500: raw)
    assert list(p_resid.p_train(np.zeros(5000), FS, np.array([0]))) == list(p_resid.grid_gate(raw))
    monkeypatch.setattr(p_resid, "p_raw", lambda x, fs, rp500: None)
    assert p_resid.p_train(np.zeros(5000), FS, np.array([0])) is None


def test_palpitations_are_answered_by_the_new_finding():
    """Review D393: irregular_rhythm is dropped, so the new code itself must stop the "no arrhythmia" palpitation hint."""
    from cardiolens.clinical_context import advise
    assert advise(["palpitations"], None, {"irregular_rhythm_p_before_qrs"}, {}) == []
