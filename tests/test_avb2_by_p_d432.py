"""D432: second-degree AV block when the beats come in pairs (3:2), and 2:1 seen in V1."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.arrhythmia.descriptive import avb_2to1_finding
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer3_measure import p_resid

FS = 500
LEADS = ("II", "V1", "III", "aVF")
M1, TWO = "second_degree_av_block_mobitz1", "probable_av_block_2to1"


def _ints(x):
    return (np.array(x) * FS).astype(int)


def _pairs(pp=0.6, prs=(0.18, 0.28), groups=5):
    p, r, t = [], [], 0.3
    for _ in range(groups):
        for pr in prs:
            p.append(t)
            r.append(t + pr)
            t += pp
        p.append(t)                                # blocked
        t += pp
    return _ints(p), _ints(r)


def _two(rr=1.4, pr=0.18, n=7):
    r = [1.0 + rr * k for k in range(n)]
    return _ints([x - pr for x in r]), _ints([x - pr + rr / 2 for x in r[:-1]]), _ints(r)


def _run(monkeypatch, det, rp, codes=("atrial_fibrillation",), hr=60.0, on=True, digitized=False, age="adult"):
    monkeypatch.setattr(P, "AVB2_BY_P", on)
    monkeypatch.setattr(P, "_pr_after_af_withdrawn", lambda *a, **k: None)
    monkeypatch.setattr(p_resid, "available", lambda: True)
    monkeypatch.setattr(p_resid, "p_raw", lambda x, fs, rp500: det.get(LEADS[int(x[0])]))
    sig = SimpleNamespace(sampling_rate_hz=FS, lead_names=LEADS, provenance=SimpleNamespace(digitized=digitized),
                          lead=lambda ln: np.full(5000, float(LEADS.index(ln))))
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    m = Measurements(heart_rate_bpm=hr, r_peaks_samples=[int(x) for x in rp])
    P._mobitz1_by_p(sig, m, {"age_group": age}, fs, [])
    return fs, sig, m


def test_frozen():
    assert P.AVB2_BY_P is True                                                 # accepted 27.12
    assert (P.GROUPED_PP_TOL, P.GROUPED_MIN_EVENTS, P.TWO_P_MERGE_S, P.TWO_P_MID_TOL, P.TWO_P_PR_TOL_S,
            P.TWO_P_SHARE) == (0.15, 2, 0.06, 0.05, 0.03, 0.5)


def test_pairs_are_missed_by_the_old_rule_and_seen_by_the_new():
    p, r = _pairs()
    r = r[1:]                                                  # as many long RR as short: the median is no short RR
    assert P.wenckebach_events(p, r) == 0 and P.grouped_events(p, r) == 3


def test_pairs_name_mobitz1_and_withdraw_af(monkeypatch):
    p, r = _pairs()
    r = r[1:]
    assert _run(monkeypatch, {"V1": p}, r)[0].codes() == {M1}
    assert _run(monkeypatch, {"V1": p}, r, codes=("atrial_bigeminy", "atrial_trigeminy"))[0].codes() == {M1}
    assert _run(monkeypatch, {"V1": p}, r, on=False)[0].codes() == {"atrial_fibrillation"}


@pytest.mark.parametrize("kw", [{"digitized": True}, {"age": "pediatric"}, {"hr": 95.0},
                                {"codes": ("paced_rhythm",)}, {"codes": ("atrial_flutter",)},
                                {"codes": ("pacemaker_said",)},
                                {"codes": ("complete_av_block",)}])
def test_pairs_gates(monkeypatch, kw):
    p, r = _pairs()                          # r[1:]: only the new rule sees it (the old one ignores pacemaker_said, D394)
    assert M1 in _run(monkeypatch, {"V1": p}, r[1:])[0].codes()
    assert M1 not in _run(monkeypatch, {"V1": p}, r[1:], **kw)[0].codes()


def test_atrial_bigeminy_is_not_a_block():
    """Early P every second beat, and even a wave after it taken for a P: the P-P steps differ."""
    p, r, t = [], [], 0.3
    for _ in range(5):
        p += [t, t + 0.55, t + 1.0]
        r += [t + 0.16, t + 0.55 + 0.22]
        t += 1.5
    assert P.grouped_events(_ints(p), _ints(r)) == 0


def test_one_event_is_not_enough(monkeypatch):
    p, r = _pairs(groups=2)
    r = np.concatenate([r, r[-1:] + 1500])
    assert P.grouped_events(p, r) == 1
    assert _run(monkeypatch, {"V1": p}, r)[0].codes() == {"atrial_fibrillation"}


def test_two_to_one_seen_in_v1_only():
    cond, extra, r = _two()
    both = np.sort(np.concatenate([cond, extra]))
    assert P.two_p_share_by_detector({"II": cond, "V1": both}, r) == 1.0
    limb = {"II": both, "III": both, "aVF": both, "V1": cond}                  # a T taken for a P
    assert P.two_p_share_by_detector(limb, r) == 0.0
    assert P.two_p_share_by_detector({"II": cond, "V1": cond}, r) == 0.0
    assert P.two_p_share_by_detector({"II": None, "V1": None}, r) == 0.0
    off = np.sort(np.concatenate([cond, extra + 60]))                          # 120 ms off the middle
    assert P.two_p_share_by_detector({"II": cond, "V1": off}, r) == 0.0


def test_two_to_one_is_named(monkeypatch):
    cond, extra, r = _two()
    det = {"II": cond, "V1": np.sort(np.concatenate([cond, extra]))}
    _, sig, m = _run(monkeypatch, det, r, codes=("sinus_bradycardia",), hr=43.0)

    def look(codes=(), age="adult"):
        return P._two_p_by_detector(sig, m, {"age_group": age}, set(codes))

    f = avb_2to1_finding(sig, m, set(), look)
    assert f is not None and f.code == TWO and f.evidence[0].feature == "two_p_by_detector"
    assert avb_2to1_finding(sig, m, set()) is None                             # lead II alone does not show it
    for codes in ({M1}, {"paced_rhythm"}, {"pacemaker_said"}, {"atrial_flutter"}):
        assert look(codes) is None
    assert look(age="pediatric") is None
    monkeypatch.setattr(P, "AVB2_BY_P", False)
    assert look() is None


def test_the_acceptance_is_scored_by_the_written_rules():
    import importlib.util
    from pathlib import Path

    path = Path(P.__file__).parents[2] / "tools" / "avb2_check" / "score.py"
    spec = importlib.util.spec_from_file_location("avb2_score", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def rec(name, c, plus=(), minus=(), **more):
        return {"name": name, "db": "chap", "c": c, "af": False, "codes": [], "plus": list(plus), "minus": list(minus),
                "al": [], "al2": [], "sec": 10.0, "dx": [], "differs": False, **more}
    good = [rec(f"a{i}", "av2", [M1]) for i in range(4)] + [rec(f"o{i}", "oth") for i in range(1000)]
    assert mod.score(good)["accepted"]
    assert not mod.score(good[1:])["accepted"]                                       # three new right
    assert mod.score([*good, rec("f", "oth", [TWO]), rec("g", "oth", [TWO])])["accepted"]
    for bad in (rec("n", "norm", [TWO]), rec("x", "av2", al=["complete_av_block"]), rec("l", "av2", minus=[M1]),
                rec("m", "av2", [M1], mode=["escalate", "B"]), rec("e", "av2", error="x"),
                rec("s", "oth", differs=True)):
        assert not mod.score([*good, bad])["accepted"]
    one = mod.score([*good, rec("two", "av2", [M1], dx=["28189009"], sec=30.0), rec("fl", "avb", [TWO], af=True)])
    assert len(one["Mobitz I named on Mobitz II, high-grade or III"]) == 1 and one["accepted"]
    assert len(one["new on flutter with a block, III, no degree (not counted)"]) == 1
    assert one["by length"]["longer"]["new right"] == 1
    had = rec("had", "av2", [M1], codes=[TWO])                                        # already named: not a new one
    assert not mod.score([*good[1:], had])["accepted"]
    af = [rec(f"af{i}", "oth", [M1], ["atrial_fibrillation"], af=True) for i in range(2)]
    assert not mod.score([*good, *af])["conditions"]["c: true AF withdrawn <= 1"]


def test_two_events_in_one_lead_are_enough_where_the_old_rule_asks_two_leads(monkeypatch):
    p, r = _pairs()                                            # the old rule sees these events too, in one lead only
    assert P.wenckebach_events(p, r) >= 2
    assert _run(monkeypatch, {"II": p}, r)[0].codes() == {M1}
    assert _run(monkeypatch, {"II": p}, r, on=False)[0].codes() == {"atrial_fibrillation"}
