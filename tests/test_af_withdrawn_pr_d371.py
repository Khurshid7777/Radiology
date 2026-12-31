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


def _d106(monkeypatch, sig, pr=260, second=None):
    """Force the D106 path: AF named, PVCs found, the RR regular without them; PR measured at ``pr``."""
    real_find, real_measure = P.detect_findings, P.measure

    def with_af(*a, **k):
        fs = real_find(*a, **k)          # as if AF had been named: the PR rule stays silent under it
        fs.findings = [f for f in fs.findings if f.code not in ("first_degree_av_block", "pr_borderline")]
        fs.findings.append(_af().findings[0])
        return fs

    def with_pr(*a, **k):
        return _with_pr(real_measure(*a, **k), pr)
    monkeypatch.setattr(P, "detect_findings", with_af)
    monkeypatch.setattr(P, "measure", with_pr)
    monkeypatch.setattr(P, "detect_pvc_beats", lambda *a, **k: [3])
    monkeypatch.setattr(P, "_rr_cv_without", lambda *a, **k: 0.01)
    monkeypatch.setattr(P, "_af_second_path", second or (lambda *a, **k: None))
    return P.run_pipeline(sig, mode="A")


def test_a_d106_withdrawal_names_the_long_pr(monkeypatch):
    res = _d106(monkeypatch, generate_synthetic_ecg(heart_rate_bpm=70, seed=3))
    codes = res.findings.codes()
    assert "atrial_fibrillation" not in codes and "first_degree_av_block" in codes
    assert any("D106" in a for a in res.audit_log) and any("D371" in a for a in res.audit_log)


def test_a_possible_af_from_the_second_path_keeps_the_pr_silent(monkeypatch):
    """Review D371: the second path stays open after D106 (it was right on PTB-XL) — if it raises a possible AF, no
    AV block I is named beside it."""
    def raise_possible(sig, m, findings, audit):
        findings.findings.append(Finding(code="possible_atrial_fibrillation", group="rhythm", label_ru="x",
                                         label_uz="x", confidence=0.6))
    monkeypatch.setattr(P, "_withdraw_af_on_same_p", lambda *a, **k: False)
    monkeypatch.setattr(P, "AF_P_BEFORE_QRS", False)             # D393 would withdraw it too (P before each QRS)
    monkeypatch.setattr(P, "AF_NET_WITHDRAW", False)             # and D426, by the network
    res = _d106(monkeypatch, generate_synthetic_ecg(heart_rate_bpm=70, seed=3), second=raise_possible)
    codes = res.findings.codes()
    assert "possible_atrial_fibrillation" in codes and not codes & {"first_degree_av_block", "pr_borderline"}


def test_the_scanner_pr_unstable_still_withholds_it(monkeypatch):
    sig = generate_synthetic_ecg(heart_rate_bpm=70, seed=3)
    sig.provenance.notes.append("warnings: PR_UNSTABLE")
    codes = _d106(monkeypatch, sig).findings.codes()
    assert "pr_approximate" in codes and "first_degree_av_block" not in codes


def test_a_bifascicular_block_gets_the_trifascicular_words(sinus):
    sig, m = sinus
    fs = FindingSet(findings=[
        Finding(code="rbbb", group="interval", label_ru="БПНПГ", label_uz="x", confidence=0.8),
        Finding(code="left_anterior_fascicular_block", group="interval", confidence=0.8,
                label_ru="Блокада передней ветви левой ножки (ось -60°) в сочетании с полной БПНПГ — двухпучковая блокада",
                label_uz="Chap oyoqcha old tarmog'i blokadasi (o'q -60°) to'liq o'ng oyoqcha blokadasi bilan — ikki "
                         "tutamli blokada")])
    P._pr_after_af_withdrawn(sig, _with_pr(m, 260), fs, [])
    lafb = fs.by_code("left_anterior_fascicular_block")
    assert "трёхпучковая" in lafb.label_ru and "uch tutamli" in lafb.label_uz
