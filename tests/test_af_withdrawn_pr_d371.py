"""D371: once an AF is withdrawn the PR rule runs as for a regular rhythm; a D106-withdrawn AF is not offered back by
the AF model's second path."""

import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer1_ingestion import generate_synthetic_ecg


@pytest.fixture(scope="module")
def sinus():
    sig = generate_synthetic_ecg(heart_rate_bpm=70, seed=3)
    res = P.run_pipeline(sig, mode="A")
    return sig, res.measurements


def _with_pr(m, pr):
    return m.model_copy(update={"intervals": m.intervals.model_copy(update={"pr_ms": pr}), "p_wave_ratio": 1.0})


def _af():
    return FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="ФП", label_uz="BF",
                                        confidence=0.8)])


def test_a_long_pr_is_named_once_the_af_is_gone(sinus):
    sig, m = sinus
    fs, audit = FindingSet(), []
    P._pr_after_af_withdrawn(sig, _with_pr(m, 260), fs, audit)
    av = fs.by_code("first_degree_av_block")
    assert av is not None and "260" in av.label_ru and "D371" in audit[-1]
    fs2 = FindingSet()
    P._pr_after_af_withdrawn(sig, _with_pr(m, 205), fs2, [])
    assert fs2.codes() == {"pr_borderline"}


def test_nothing_while_af_stays_or_pr_is_named_or_off(sinus, monkeypatch):
    sig, m = sinus
    mm = _with_pr(m, 260)
    fs = _af()
    P._pr_after_af_withdrawn(sig, mm, fs, [])
    assert "first_degree_av_block" not in fs.codes()
    fs = FindingSet(findings=[Finding(code="pr_borderline", group="interval", label_ru="x", label_uz="x",
                                      confidence=0.6)])
    P._pr_after_af_withdrawn(sig, mm, fs, [])
    assert [f.code for f in fs.findings] == ["pr_borderline"]
    monkeypatch.setattr(P, "AF_WITHDRAWN_PR", False)
    fs = FindingSet()
    P._pr_after_af_withdrawn(sig, mm, fs, [])
    assert not fs.findings


def test_the_same_p_withdrawal_names_the_long_pr(sinus, monkeypatch):
    sig, m = sinus
    monkeypatch.setattr(P, "AF_SAME_P_WITHDRAW", True)
    fs, audit = _af(), []
    if not P._withdraw_af_on_same_p(sig, _with_pr(m, 260), fs, audit):
        pytest.skip("P detector model not available")
    assert "atrial_fibrillation" not in fs.codes() and "first_degree_av_block" in fs.codes()
    assert any("D371" in a for a in audit)


def _d106(monkeypatch, sig):
    """Force the D106 path: AF named, PVCs found, the RR regular without them."""
    real = P.detect_findings

    def with_af(*a, **k):
        fs = real(*a, **k)
        fs.findings.append(_af().findings[0])
        return fs
    calls = []
    monkeypatch.setattr(P, "detect_findings", with_af)
    monkeypatch.setattr(P, "detect_pvc_beats", lambda *a, **k: [3])
    monkeypatch.setattr(P, "_rr_cv_without", lambda *a, **k: 0.01)
    monkeypatch.setattr(P, "_af_second_path", lambda *a, **k: calls.append(1))
    res = P.run_pipeline(sig, mode="A")
    return res, calls


def test_a_d106_withdrawal_closes_the_second_path(monkeypatch):
    sig = generate_synthetic_ecg(heart_rate_bpm=70, seed=3)
    res, calls = _d106(monkeypatch, sig)
    assert "atrial_fibrillation" not in res.findings.codes() and not calls
    assert any("D106" in a for a in res.audit_log)
    monkeypatch.setattr(P, "AF_WITHDRAWN_STAYS", False)
    _, calls = _d106(monkeypatch, sig)
    assert calls == [1]
