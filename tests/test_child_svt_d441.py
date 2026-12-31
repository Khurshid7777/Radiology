"""D441: a supraventricular tachycardia of a child: by the rate for the age and two networks together."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import cardiolens.ml.child_svt_check as N
from cardiolens import pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
QRS = np.array([500, 900, 400, -700, 60, 650, -500, -300, 300, 900, 1000, 800], float)
P_WAVE = np.array([60, 130, 70, -95, -5, 100, 40, 50, 50, 50, 50, 45], float)
SVT, ST = "supraventricular_tachycardia", "sinus_tachycardia"


def _child(rate=205.0, age=8.0, p=False, seconds=10.0, width=0.011, jitter=0.0, skip=(), leads=LEADS, seed=1):
    n = int(seconds * 500)
    t, r = np.arange(n) / 500, np.random.default_rng(seed)
    v = r.normal(0, 4, (12, n))
    beats = [b + r.normal(0, jitter) for b in np.arange(0.3, seconds - 0.1, 60 / rate)]
    for i, b in enumerate(beats):
        if i in skip:
            continue
        v += np.outer(QRS, np.exp(-0.5 * ((t - b) / width) ** 2)) + np.outer(np.abs(QRS) * 0.2, np.exp(-0.5 * ((t - b - 0.13) / 0.025) ** 2))
        if p:
            v += np.outer(P_WAVE, np.exp(-0.5 * ((t - b + 0.11) / 0.016) ** 2))
    k = [LEADS.index(ln) for ln in leads]
    s = SignalRepresentation(signal=v[k].astype(np.float32), sampling_rate_hz=500.0, lead_names=list(leads), duration_s=seconds, source="wfdb")
    s.patient.age_years = age
    return s


@pytest.fixture
def score(monkeypatch):
    """The rule with the networks' answer set by the test; the calls are kept."""
    monkeypatch.setattr(P, "CHILD_SVT", True)
    box = {"z": 3.0, "calls": []}

    def asked(sig, rp, age, uneven):
        box["calls"].append((age, uneven, len(rp)))
        return box["z"]
    monkeypatch.setattr(N, "child_svt_score", asked)
    return box


def _run(sig):
    return P.run_pipeline(sig, mode="A")


def test_an_attack_is_named(score):
    r = _run(_child())
    f = r.findings.by_code(SVT)
    assert f is not None and "205" in f.label_ru and "ретроградный P" in f.label_ru and "retrograd P" in f.label_uz
    assert not r.findings.codes() & {ST, "sinus_rhythm", "first_degree_av_block", "atrial_flutter", "sinus_arrhythmia"}
    assert "желудочковую" not in f.label_ru and score["calls"][0][0] == 8.0 and score["calls"][0][1] < 0.03


@pytest.mark.parametrize(("age", "rate", "z", "named"), [
    (8.0, 205.0, -0.4, True), (8.0, 205.0, -0.6, False),            # from 180 a minute on a moderate score is enough
    (8.0, 165.0, 0.8, True), (8.0, 165.0, 0.6, False),              # below it a sure one is asked
    (0.5, 230.0, -0.4, True), (0.5, 205.0, -0.4, False), (0.5, 205.0, 0.8, True),    # under a year the line is 220
    (8.0, 205.0, None, False)])
def test_the_rate_for_the_age_sets_the_bar(score, age, rate, z, named):
    score["z"] = z
    assert (_run(_child(rate, age)).findings.by_code(SVT) is not None) == named


@pytest.mark.parametrize(("age", "rate"), [(8.0, 105.0), (0.5, 145.0), (2.0, 148.0), (13.0, 100.0)])
def test_a_rate_within_the_norm_is_not_asked_about(score, age, rate):
    assert _run(_child(rate, age, p=True)).findings.by_code(SVT) is None and not score["calls"]


def test_a_fast_one_not_named_says_what_to_rule_out(score):
    score["z"] = -3.0
    t = _run(_child(205.0)).findings.by_code(ST)
    assert t is not None and "исключите её" in t.label_ru and "istisno qiling" in t.label_uz and any(e.feature == "child_svt_rate" for e in t.evidence)
    t = _run(_child(165.0)).findings.by_code(ST)
    assert t is not None and "исключите её" not in t.label_ru


def test_adults_and_unknown_age_keep_their_rule(score):
    for age in (16.0, 40.0, None):
        r = _run(_child(205.0, age))
        f = r.findings.by_code(SVT)
        assert f is not None and "ребёнка" not in f.label_ru and "ретроградный P" in f.label_ru
    assert not score["calls"]


def test_an_uneven_rhythm_is_no_attack(score):
    assert _run(_child(190.0, jitter=0.05)).findings.by_code(SVT) is None and not score["calls"]


def test_one_lost_beat_does_not_hide_it(score):
    r = _run(_child(205.0, skip=(14,)))
    f = r.findings.by_code(SVT)
    assert f is not None and "205" in f.label_ru and not r.findings.codes() & {"atrial_fibrillation", "possible_atrial_fibrillation"}


def test_a_qrs_wide_for_a_child_asks_to_rule_a_ventricular_one_out(score, monkeypatch):
    real = P.measure

    def wide(*a, **k):
        m = real(*a, **k)
        m.intervals.qrs_ms = 104.0
        return m
    monkeypatch.setattr(P, "measure", wide)
    f = _run(_child(205.0)).findings.by_code(SVT)
    assert f is not None and "104 мс для ребёнка широк — исключите желудочковую" in f.label_ru and "qorincha taxikardiyasini istisno" in f.label_uz


def test_a_photo_is_not_named_but_told(score):
    s = _child(205.0)
    s.provenance.digitized = True
    r = _run(s)
    assert not score["calls"] and "ребёнка" not in (r.findings.by_code(SVT).label_ru if r.findings.by_code(SVT) else "")


@pytest.mark.parametrize("code", ["ventricular_fibrillation", "ventricular_tachycardia", "wide_complex_tachycardia", "paced_rhythm", "complete_av_block"])
def test_silent_beside_the_graver_names(score, code):
    from cardiolens.contracts.findings import Finding, FindingSet

    sig = _child(205.0)
    r = _run(sig)
    fs = FindingSet(findings=[Finding(code=code, group="rhythm", label_ru="x", label_uz="x", confidence=0.7)])
    score["calls"].clear()
    P._child_svt(sig, r.measurements, {"age_group": "pediatric", "heart_rate_bpm_by_age": [{"age_years_max": 15, "range": [60, 110]}]}, fs, [])
    assert fs.codes() == {code} and not score["calls"]


def test_the_alerts_do_not_change(score):
    on = _run(_child(205.0))
    P.CHILD_SVT = False
    off = _run(_child(205.0))
    assert [a.code for a in on.safety.alerts] == [a.code for a in off.safety.alerts] and off.findings.by_code(SVT) is None
    assert "ретроградный" not in str([f.label_ru for f in off.findings.findings])


def test_the_networks_tell_them_apart():
    """The files themselves: an attack without a P, a sinus tachycardia with one; nine leads; the usual refusals."""
    def z(sig, age=8.0):
        rp = [int(b * 500) for b in np.arange(0.3, sig.duration_s - 0.1, 60 / 190.0)]
        return N.child_svt_score(sig, rp, age, 0.01)
    attack, sinus = z(_child(190.0)), z(_child(190.0, p=True))
    assert attack is not None and sinus is not None and attack > sinus + 1.0
    assert z(_child(190.0, leads=[ln for ln in LEADS if ln not in ("V2", "V4", "V6")])) is not None
    s = _child(190.0)
    assert N.child_svt_score(s, [100, 250, 400], 8.0, 0.01) is None and N.child_svt_score(s, None, 8.0, 0.01) is None
    assert N.child_svt_score(s, [100] * 9, 8.0, 0.01) is None


def test_without_the_files_nothing_is_named(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "CHILD_SVT", True)
    monkeypatch.setattr(N, "FOLDER", tmp_path)
    N._session.cache_clear()
    try:
        r = _run(_child(205.0))
        assert r.findings.by_code(SVT) is None and "исключите её" in r.findings.by_code(ST).label_ru
    finally:
        N._session.cache_clear()


def test_the_score():
    spec = importlib.util.spec_from_file_location("score441", Path(__file__).resolve().parents[1] / "tools" / "child_svt_check" / "score.py")
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)

    def row(i, dx, named, hr=200.0, al=(), **kw):
        old = {"codes": [ST], "al": list(al), "hr": hr, "score": None, "note": False}
        return {"file": f"P/{i:010d}", "pt": f"P{i}", "age": 5.0, "dx": dx, "old": old,
                "new": {**old, "codes": [SVT] if named else [ST], "score": 2.0 if named else None}, **kw}
    svt = [row(i, ["Supraventricular tachycardia"], i < 9) for i in range(10)]
    sinus = [row(100 + i, ["Sinus tachycardia"], i < 2) for i in range(200)]
    normal = [row(1000 + i, ["Normal ECG"], False, 80.0) for i in range(20)]
    lei = [{**row(i, [], i % 5 < 4), "kind": "AVRT", "rec": f"x{i // 5}"} for i in range(20)]
    adults = [{**row(i, [], False), "name": str(i)} for i in range(5)]
    n = 230

    def ok(z=None, le=lei, a=adults):
        z = svt + sinus + normal if z is None else z
        return s.score(z, le, a, len(z), 5)["accepted"]
    assert ok() and len(svt + sinus + normal) == n
    assert not ok(svt[2:] + [row(50, ["Supraventricular tachycardia"], False)] * 6 + sinus + normal)                   # under 80 % of the fast
    slow = [row(60 + i, ["Supraventricular tachycardia"], False, 150.0) for i in range(12)]
    assert not ok(svt + slow + sinus + normal) and ok(svt + slow[:6] + sinus + normal)                                 # under half of all
    assert not ok(svt + [row(99, ["Sinus tachycardia"], True)] + sinus + normal)                                       # 3 of 201
    assert not ok(svt + sinus + normal + [row(98, ["Normal ECG"], True)])
    assert not ok(svt + sinus + normal + [row(200 + i, ["Atrial flutter"], True) for i in range(9)])                   # half true is asked
    assert not ok(svt + sinus + normal[1:] + [{**normal[0], "error": "boom"}])
    assert ok(svt + sinus + normal[1:] + [{**normal[0], "error": "unread", "answered before": False}])
    assert not ok(svt + [{a: b for a, b in r.items() if a != "old"} for r in sinus + normal])                          # hardly compared
    assert not ok(svt + sinus + normal[1:] + [{**normal[0], "new": {**normal[0]["new"], "al": ["long_qt"]}}])
    assert not ok(svt + sinus + normal[1:] + [{**normal[0], "new": {**normal[0]["new"], "codes": ["rbbb"]}}])
    assert not ok(le=[{**r, "new": r["old"]} if r["rec"] in ("x0", "x1") else r for r in lei]) and not ok(le=[])
    assert not ok(a=[{**adults[0], "new": {**adults[0]["new"], "codes": ["rbbb"]}}, *adults[1:]])
    assert not s.score(svt + sinus + normal, lei, adults, n + 1, 5)["accepted"]
