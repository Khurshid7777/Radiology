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
    assert not r.findings.codes() & {ST, "sinus_rhythm", "first_degree_av_block", "sinus_arrhythmia"}
    assert "исключите трепетание предсердий 2:1 и желудочковую тахикардию;" in f.label_ru and "qorincha taxikardiyasini istisno" in f.label_uz
    assert "ровный" not in f.label_ru and "средняя ЧСС" not in f.label_ru           # nothing the record may not show
    assert "артефакт" not in str(r.causal_graph.implausible_flags) + str([x.label_ru for x in r.findings.findings]) and SVT not in str(r.causal_graph.implausible_flags)
    assert score["calls"][0][0] == 8.0 and score["calls"][0][1] < 0.03


@pytest.mark.parametrize(("age", "rate", "z", "named"), [
    (8.0, 205.0, -0.4, True), (8.0, 205.0, -0.6, False),            # from 180 a minute on a moderate score is enough
    (8.0, 165.0, 9.0, False),                                       # below it nothing is named, however sure (the acceptance)
    (0.5, 230.0, -0.4, True), (0.5, 205.0, -0.4, False), (0.5, 205.0, 9.0, False),    # under a year the line is 220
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
    assert f is not None and "желудочковую тахикардию — её в первую очередь: QRS 104 мс для ребёнка широк" in f.label_ru and "avvalo uni: QRS 104 ms" in f.label_uz


def test_a_photo_is_not_named_but_told(score):
    s = _child(205.0)
    s.provenance.digitized = True
    r = _run(s)
    assert not score["calls"] and "ребёнка" not in (r.findings.by_code(SVT).label_ru if r.findings.by_code(SVT) else "")


PEDIATRIC = {"age_group": "pediatric", "heart_rate_bpm_by_age": [{"age_years_max": 1, "range": [100, 170]}, {"age_years_max": 3, "range": [90, 150]},
                                                                 {"age_years_max": 15, "range": [60, 110]}]}


class _M:
    """Measurements set by hand: the borders of the rule."""

    def __init__(self, rate, qrs=70.0, uneven=0.01, mean=None):
        self.heart_rate_bpm, self.rr_mad_cv = mean or rate, uneven
        self.r_peaks_samples = [int(k * 30000 / rate) + 100 for k in range(20)]
        self.intervals = type("I", (), {"qrs_ms": qrs})()


def _rule(score, codes=(ST,), age=8.0, digitized=False, **kw):
    from cardiolens.contracts.findings import Finding, FindingSet

    sig = _child(200.0, age)
    sig.provenance.digitized = digitized
    score["calls"].clear()
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    P._child_svt(sig, _M(**{"rate": 205.0, **kw}), PEDIATRIC, fs, [])
    return fs


@pytest.mark.parametrize("code", ["ventricular_fibrillation", "ventricular_tachycardia", "wide_complex_tachycardia", "wide_qrs_tachycardia",
                                  "paced_rhythm", "pacemaker_said", "poor_quality_signal", "rhythm_unread", "complete_av_block",
                                  "probable_av_block_2to1", "second_degree_av_block_mobitz1"])
def test_silent_beside_the_graver_names(score, code):
    assert _rule(score, (ST, code)).codes() == {ST, code} and not score["calls"]


@pytest.mark.parametrize("af", ["atrial_fibrillation", "possible_atrial_fibrillation"])
def test_an_af_of_the_rules_stays_unless_the_rhythm_is_even(score, af):
    """Review: with an accessory pathway an AF is the danger; the first version took away one proven by an electrophysiological study."""
    assert _rule(score, (af, "irregular_rhythm", "rr_pause_af"), uneven=0.031).codes() == {af, "irregular_rhythm", "rr_pause_af"} and not score["calls"]
    fs = _rule(score, (af, "irregular_rhythm", "rr_pause_af"), uneven=0.029)
    assert fs.codes() == {SVT, "irregular_rhythm", "sinus_pause"} and "фибрилляции" not in fs.by_code("sinus_pause").label_ru      # the pause stays
    assert _rule(score, (af, "atrial_flutter", "rr_pause_af"), uneven=0.029).codes() == {SVT, "atrial_flutter", "rr_pause_af"}
    assert _rule(score, ("irregular_rhythm", ST), uneven=0.09).codes() == {SVT, "irregular_rhythm"}


def test_the_pause_keeps_its_length_and_its_weight(score):
    """Review: 2.7 s of a child of two went with the name of the AF."""
    from cardiolens.contracts.findings import Evidence, Finding, FindingSet

    pause = Finding(code="rr_pause_af", group="rhythm", label_ru="Пауза при фибрилляции", label_uz="x", confidence=0.7, critical=True,
                    evidence=[Evidence(feature="max_rr_ms", value="2716")])
    fs = FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="x", label_uz="x", confidence=0.7), pause])
    P._child_svt(_child(200.0, 8.0), _M(205.0), PEDIATRIC, fs, [])
    f = fs.by_code("sinus_pause")
    assert f.label_ru == "Пауза ритма 2716 мс" and f.label_uz == "Ritm pauzasi 2716 ms" and f.critical and f.evidence and fs.by_code("rr_pause_af") is None


def test_the_words_say_when_the_networks_are_not_sure(score):
    score["z"] = -0.2
    f = _rule(score).by_code(SVT)
    assert "нейросеть не уверена" in f.label_ru and "не синусовая" not in f.label_ru and "ishonchsiz" in f.label_uz
    score["z"] = 0.1
    f = _rule(score).by_code(SVT)
    assert "по оценке нейросети не синусовая" in f.label_ru and "sinus taxikardiyasi emas" in f.label_uz


def test_what_goes_and_what_stays(score):
    gone = {"sinus_rhythm", "sinus_arrhythmia", "first_degree_av_block", "pr_borderline", "short_pr", "short_qt", "left_atrial_enlargement",
            "right_atrial_enlargement", "ectopic_atrial_rhythm", "qtc_unreliable_af", ST}
    kept = {"atrial_flutter", "irregular_rhythm", "st_elevation", "st_depression", "long_qt", "rbbb", "wpw_preexcitation", "sinus_pause"}
    assert _rule(score, sorted(gone | kept)).codes() == kept | {SVT}


@pytest.mark.parametrize(("kw", "named"), [
    ({"qrs": 119.0}, True), ({"qrs": 120.0}, False), ({"qrs": None}, False), ({"uneven": 0.1}, True), ({"uneven": 0.101}, False), ({"uneven": None}, False),
    ({"rate": 181.0, "z": 0.0}, True), ({"rate": 178.0, "z": 9.0}, False), ({"rate": 112.0, "z": 9.0}, False),
    ({"rate": 222.0, "age": 0.9, "z": 0.0}, True), ({"rate": 217.0, "age": 0.9, "z": 9.0}, False), ({"rate": 200.0, "age": 1.1, "z": 0.0}, True),
    ({"rate": 30000 / 166}, True), ({"rate": 30000 / 167, "z": 9.0}, False),                             # 180.7 and 179.6
    ({"rate": 30000 / 136, "age": 0.9}, True), ({"rate": 30000 / 137, "age": 0.9, "z": 9.0}, False),    # 220.6 and 219.0
    ({"rate": 205.0, "z": -0.5}, True), ({"rate": 205.0, "z": -0.51}, False)])
def test_the_borders(score, kw, named):
    kw = dict(kw)
    score["z"] = kw.pop("z", 3.0)
    fs = _rule(score, **kw)
    assert (SVT in fs.codes()) == named
    assert not (kw.get("rate", 205.0) < 180 and (score["calls"] or fs.by_code(ST).label_ru != ST))      # a slower one: neither asked nor told


@pytest.mark.parametrize(("kw", "codes", "said"), [
    ({"qrs": 90.0}, (ST,), "QRS 90 мс для ребёнка широк"), ({"qrs": 89.0}, (ST,), None), ({}, (ST, "rbbb"), "форма или ось"),
    ({}, (ST, "lbbb"), "форма или ось"), ({}, (ST, "wide_qrs_nonspecific"), "форма или ось"), ({}, (ST, "extreme_axis"), "форма или ось")])
def test_when_a_ventricular_one_comes_first(score, kw, codes, said):
    f = _rule(score, codes, **kw).by_code(SVT)
    assert "желудочковую тахикардию" in f.label_ru and ((said in f.label_ru and "avvalo uni" in f.label_uz) if said else "первую очередь" not in f.label_ru)


def test_two_rates_are_explained(score):
    assert "средняя" not in _rule(score, rate=200.0, mean=191.0).by_code(SVT).label_ru and "средняя" in _rule(score, rate=200.0, mean=189.0).by_code(SVT).label_ru
    f = _rule(score, rate=208.0, mean=145.0).by_code(SVT)
    assert "208" in f.label_ru and "по обычному интервалу, средняя ЧСС 145/мин" in f.label_ru and "o'rtacha YUT 145/daq" in f.label_uz


def test_not_on_photos(score):
    fs = _rule(score, digitized=True)
    assert fs.codes() == {ST} and "исключите её" in fs.by_code(ST).label_ru and not score["calls"]


def test_the_advice_quotes_the_name_only(score):
    s = _child()
    s.context.symptoms = ["syncope"]
    said = str(P.run_pipeline(s, mode="A").symptom_advice)
    assert "Похоже на суправентрикулярную тахикардию" in said and "ретроградный" not in said and "проверьте, есть ли P" not in said


def test_mode_b_sends_both_to_a_doctor(score):
    r = P.run_pipeline(_child(), mode="B")
    assert r.report.mode == "escalate" and "артефакт" not in r.report.escalation_reason
    score["z"] = -3.0
    r = P.run_pipeline(_child(), mode="B")
    assert r.report.mode == "escalate"


@pytest.mark.parametrize("age", [8.0, 40.0])
@pytest.mark.parametrize("on", [True, False])
def test_an_svt_never_goes_out_without_a_doctor(score, monkeypatch, age, on):
    """Review: with the false "artefact" gone, a sure enough mean (low potassium entered) let one of an adult through in mode B."""
    import cardiolens.layer5_causal.engine as E

    monkeypatch.setattr(P, "CHILD_SVT", on)
    monkeypatch.setattr(E, "_graph_confidence", lambda *a, **k: 0.95)
    r = P.run_pipeline(_child(205.0, age), mode="B")
    if on or age == 40.0:
        assert SVT in r.findings.codes() and r.report.mode == "escalate" and "тахикардия" in r.report.escalation_reason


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
    assert z(_child(190.0, leads=LEADS[:6])) is not None and z(_child(190.0, leads=LEADS[:5])) is None and z(_child(190.0, leads=LEADS[:3])) is None and z(_child(190.0, leads=("II", "V1"))) is None
    assert z(_child(190.0), age=0.5) != attack                                    # the rate is told as a share of the age's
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


def test_a_long_record_is_read_by_its_first_forty_seconds():
    a, b = _child(190.0, seconds=80.0), _child(190.0, seconds=80.0)
    b.signal[:, 21000:] = np.random.default_rng(2).normal(0, 300, (12, 19000))
    rp = [int(k * 500) for k in np.arange(0.3, 39, 60 / 190.0)]
    assert N.child_svt_score(a, rp, 8.0, 0.01) is not None
    assert N.child_svt_score(a, rp, 8.0, 0.01) == pytest.approx(N.child_svt_score(b, rp, 8.0, 0.01), abs=0.02)


@pytest.mark.parametrize("what", ["broken", "raises", "nan"])
def test_a_damaged_file_or_answer_names_nothing(monkeypatch, tmp_path, what):
    s, rp = _child(190.0), [int(k * 500) for k in np.arange(0.3, 9.8, 60 / 190.0)]
    if what == "broken":
        for f in ("child_svt_long_d441.onnx", "child_svt_beat_d441.onnx"):
            (tmp_path / f).write_bytes(b"no model")
        monkeypatch.setattr(N, "FOLDER", tmp_path)
        N._session.cache_clear()
    else:
        class S:
            def run(self, *a):
                if what == "raises":
                    raise RuntimeError("shape")
                return [np.array([np.nan])]
        monkeypatch.setattr(N, "_session", lambda name: S())
    try:
        assert N.child_svt_score(s, rp, 8.0, 0.01) is None
    finally:
        if what == "broken":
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
        return s.score(z, le, a, len(z), 5, len(le))["accepted"]
    assert ok() and len(svt + sinus + normal) == n
    assert not ok(svt[2:] + [row(50, ["Supraventricular tachycardia"], False)] * 6 + sinus + normal)                   # under 80 % of the fast
    slow = [row(60 + i, ["Supraventricular tachycardia"], False, 150.0) for i in range(12)]
    assert not ok(svt + slow + sinus + normal) and ok(svt + slow[:6] + sinus + normal)                                 # under half of all
    fast = [row(80 + i, ["Supraventricular tachycardia"], i < 1) for i in range(3)]
    assert not ok(svt + fast + sinus + normal) and ok(svt + fast[:2] + sinus + normal)                                 # 10 of 13, 10 of 12
    assert not ok(svt + [row(99, ["Sinus tachycardia"], True)] + sinus + normal)                                       # 3 of 201
    assert not ok(svt + sinus + normal + [row(98, ["Normal ECG"], True)])
    assert not ok(svt + sinus + normal + [row(500 + i, ["Atrial flutter"], True) for i in range(9)])                   # half true is asked
    assert not ok(svt + sinus + normal[1:] + [{**normal[0], "error": "boom"}])
    unread = {"error": "unread", "answered before": False}
    assert ok(svt + sinus + normal[1:] + [{**normal[0], **unread}])
    assert not ok(svt + sinus + normal[3:] + [{**r, **unread} for r in normal[:3]])                                    # over 1 % unread
    assert not ok([{**{a: b for a, b in r.items() if a not in ("old", "new")}, **unread} for r in svt[:2]] + svt[2:] + sinus + normal)                                       # unread is missed: 7 of 10
    assert not ok(svt + sinus + normal + [row(2000 + i, ["Normal ECG"], i == 0, 80.0) for i in range(940)])            # 1 of 960 is over 0.1 %
    assert ok(svt + sinus + normal + [row(2000 + i, ["Normal ECG"], i == 0, 80.0) for i in range(980)])
    assert not ok([*svt, svt[0], *sinus, *normal])                                                                     # one twice
    assert not ok(svt + [{a: b for a, b in r.items() if a != "old"} for r in sinus + normal])                          # hardly compared
    assert not ok(svt + sinus + normal[1:] + [{**normal[0], "new": {**normal[0]["new"], "al": ["long_qt"]}}])
    assert not ok(svt + sinus + normal[1:] + [{**normal[0], "new": {**normal[0]["new"], "codes": ["rbbb"]}}])
    assert not ok(le=[{**r, "new": r["old"]} if r["rec"] in ("x0", "x1") else r for r in lei]) and not ok(le=[])
    assert not ok(a=[{**adults[0], "new": {**adults[0]["new"], "codes": ["rbbb"]}}, *adults[1:]])
    assert not ok(a=[{**adults[0], "new": {**adults[0]["new"], "al": ["long_qt"]}}, *adults[1:]])
    old = [{**r, "age": 17.0, "new": r["old"], "file": r["file"] + "a", "rec": "y" + r["rec"]} for r in lei]
    assert not ok(le=old)                                                                                              # no child at all
    small = [{**r, "kind": "avnrt", "rec": "z", "new": r["old"], "file": r["file"] + "b"} for r in lei]
    assert ok(le=lei + old) and not ok(le=lei + small * 1 + [{**r, "rec": "w", "file": r["file"] + "c"} for r in small])  # adults out, small letters in
    near = [row(300 + i, ["Sinus tachycardia", "Ectopic atrial tachycardia, unifocal"], True) for i in range(3)]
    assert ok(svt + sinus + normal + near)                                                                             # not counted as sinus
    assert not s.score(svt + sinus + normal, lei, adults, n + 1, 5, 20)["accepted"] and not s.score(svt + sinus + normal, lei, adults, n, 5, 21)["accepted"]


def test_an_af_taken_away_stays_a_question(score):
    """Review: an attack that turns into an AF for under half of the record has an even median."""
    from cardiolens.contracts.findings import Finding, FindingSet

    def uneven(codes):
        fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
        fs.findings.append(Finding(code="irregular_rhythm", group="rhythm", label_ru=P.IRREGULAR_PLAIN_RU, label_uz=P.IRREGULAR_PLAIN_UZ, confidence=0.6))
        P._child_svt(_child(), _M(205.0), PEDIATRIC, fs, [])
        assert SVT in fs.codes()
        return fs.by_code("irregular_rhythm")
    for af in ("atrial_fibrillation", "possible_atrial_fibrillation"):
        assert "исключить ФП" in uneven([af]).label_ru and "BF ni istisno" in uneven([af]).label_uz
    assert "ФП" not in uneven([ST]).label_ru and "ФП" not in uneven(["atrial_fibrillation", "atrial_flutter"]).label_ru


def test_the_pause_beside_an_attack_is_no_artefact():
    from cardiolens.contracts.findings import Finding, FindingSet
    from cardiolens.layer5_causal.engine import _standalone_codes, analyze

    def flags(*codes):
        fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
        return analyze(fs, P.load_rule_base()).implausible_flags
    assert flags(SVT, "sinus_pause") == [] and flags("sinus_pause") == ["sinus_pause"] and "sinus_pause" not in _standalone_codes()


@pytest.mark.parametrize("photo", [False, True])
def test_palpitations_are_not_told_there_is_no_arrhythmia(score, photo):
    score["z"] = -3.0
    s = _child(205.0)
    s.provenance.digitized, s.context.symptoms = photo, ["palpitations"]
    r = P.run_pipeline(s, mode="A")
    said = str(r.symptom_advice)
    assert "исключите её" in r.findings.by_code(ST).label_ru and "аритмии нет" not in said and "как при наджелудочковой тахикардии" in said


def test_networks_without_an_answer_are_told_apart(score, monkeypatch, caplog):
    for z, said in ((None, "gave no answer"), (-3.0, "networks -3.00")):
        score["z"] = z
        assert said in str(_run(_child(205.0)).audit_log)
    monkeypatch.undo()
    monkeypatch.setattr(N, "median_beats", lambda *a, **k: 1 / 0)
    assert N.child_svt_score(_child(190.0), [int(k * 500) for k in np.arange(0.3, 9.8, 60 / 190.0)], 8.0, 0.01) is None
    assert "ZeroDivisionError" in caplog.text
