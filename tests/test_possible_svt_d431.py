"""D431: "possible atrial or other supraventricular tachycardia" is a line of its own; no rule, alert or ST context reads it."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import cardiolens.ml.svt_check as S
import cardiolens.pipeline as P
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.contracts.signal import SignalRepresentation

SRC = Path(P.__file__).parent
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


@pytest.fixture(autouse=True)
def _switched_on(monkeypatch):
    monkeypatch.setattr(P, "SVT_NET", True)


def _record(rate=120, st_uv=0.0):
    """A drawn regular narrow tachycardia with an upright P in II."""
    t, v = np.arange(5000), np.zeros((12, 5000))
    r = [500, 900, 400, -700, 100, 650, 200, 400, 800, 1400, 1300, 1000]
    for p in range(300, 4800, round(500 * 60 / rate)):
        for i in range(12):
            v[i] += r[i] * np.exp(-0.5 * ((t - p) / 8) ** 2) + 0.2 * r[i] * np.exp(-0.5 * ((t - p - 110) / 22) ** 2)
            v[i] += 0.1 * r[i] * np.exp(-0.5 * ((t - p + 70) / 11) ** 2)
            if st_uv and i in (1, 2, 5):
                v[i] += st_uv / (1 + np.exp(-(t - p - 24) / 3)) / (1 + np.exp((t - p - 120) / 10))
    sig = SignalRepresentation(signal=v, sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    sig.patient.age_years = 50
    return sig


def _run(monkeypatch, p, codes=(), norms=None, hr=120.0):
    monkeypatch.setattr(S, "svt_probability", lambda sig: p)
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    audit: list[str] = []
    P._possible_svt(None, Measurements(heart_rate_bpm=hr), norms or {}, fs, audit)
    return fs, audit


def test_the_line_is_added_and_nothing_is_taken_away(monkeypatch):
    fs, audit = _run(monkeypatch, 0.99, ("sinus_tachycardia", "st_depression"))
    assert [f.code for f in fs.findings] == ["sinus_tachycardia", "st_depression", "possible_svt"]
    f = fs.by_code("possible_svt")
    assert f.label_ru.startswith("Возможна предсердная") and "ehtimoli" in f.label_uz and f.confidence == 0.5
    assert [(e.feature, e.value) for e in f.evidence] == [("svt_net_p", "0.99")] and "D431" in audit[0]


@pytest.mark.parametrize("p", [None, float("nan"), 0.0])
def test_silent_below_the_threshold_without_a_model_and_on_nan(monkeypatch, p):
    assert not _run(monkeypatch, p)[0].findings
    assert not _run(monkeypatch, np.nextafter(P.SVT_NET_MIN_P, 0))[0].findings


@pytest.mark.parametrize("code", ["supraventricular_tachycardia", "atrial_fibrillation", "possible_atrial_fibrillation",
                                  "atrial_flutter", "paced_rhythm", "pacemaker_said", "wide_qrs_tachycardia", "ventricular_tachycardia"])
def test_silent_beside_another_named_tachycardia(monkeypatch, code):
    assert _run(monkeypatch, 0.99, (code,))[0].codes() == {code}


@pytest.mark.parametrize("hr", [None, 60.0, 99.9, float("nan")])
def test_silent_below_100_a_minute(monkeypatch, hr):
    assert not _run(monkeypatch, 0.99, hr=hr)[0].findings


def test_silent_for_a_child_and_when_switched_off(monkeypatch):
    assert not _run(monkeypatch, 0.99, norms={"age_group": "pediatric"})[0].findings
    monkeypatch.setattr(P, "SVT_NET", False)
    assert not _run(monkeypatch, 0.99)[0].findings


def test_no_finding_or_alert_rule_reads_the_code():
    users = {f.relative_to(SRC).as_posix() for f in SRC.rglob("*.py")
             if re.search(r"possible_svt\b|POSSIBLE_SVT\b", f.read_text(encoding="utf-8").replace("def _possible_svt", "")
                          .replace("_possible_svt(", ""))}
    assert users == {"pipeline.py", "layer5_causal/engine.py", "clinical_context.py"}


@pytest.mark.parametrize("st_uv", [0.0, 350.0])
def test_on_a_whole_record_only_the_line_and_the_confidence_change(monkeypatch, st_uv):
    monkeypatch.setattr(S, "svt_probability", lambda sig: 0.999)
    out = {}
    for on in (False, True):
        monkeypatch.setattr(P, "SVT_NET", on)
        out[on] = P.run_pipeline(_record(st_uv=st_uv), mode="B")
    off, on = out[False], out[True]
    assert "possible_svt" in on.findings.codes()
    assert bool(off.safety.alerts) == bool(st_uv)                            # there is an alert to lose
    assert on.report.mode != "B"                                             # a doctor reads it
    assert [f.model_dump() for f in on.findings.findings if f.code != "possible_svt"] == [
        f.model_dump() for f in off.findings.findings]
    assert on.safety.alerts == off.safety.alerts and on.causal_graph.critical_flags == off.causal_graph.critical_flags
    assert on.report.confidence_value <= max(off.report.confidence_value, 0.5)


def test_the_advice_does_not_contradict_the_line():
    from cardiolens.clinical_context import advise

    lab = {"possible_svt": "Возможна предсердная или другая наджелудочковая тахикардия"}
    beats = advise(["palpitations"], None, {"possible_svt", "sinus_tachycardia"}, lab)
    assert len(beats) == 1 and "аритмии нет" not in beats[0].ru and "наджелудочковая" in beats[0].ru
    faint = advise(["syncope"], None, {"possible_svt"}, lab)
    assert len(faint) == 1 and faint[0].urgent and lab["possible_svt"] in faint[0].ru


def test_the_advice_names_both_hints():
    from cardiolens.clinical_context import advise

    a = advise(["palpitations"], None, {"possible_svt", "possible_wpw"}, {})
    assert len(a) == 1 and "наджелудочковая" in a[0].ru and "WPW" in a[0].ru and "WPW" in a[0].uz


def test_a_ventricular_fibrillation_found_later_takes_the_line_away(monkeypatch):
    monkeypatch.setattr(S, "svt_probability", lambda sig: 0.99)
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (True, []))
    monkeypatch.setattr(P, "vf_is_harmonic", lambda *a, **k: False)
    codes = P.run_pipeline(_record(), mode="A").findings.codes()
    assert "ventricular_fibrillation" in codes and "possible_svt" not in codes


def test_a_broken_or_missing_model_changes_nothing(monkeypatch, tmp_path):
    class Bad:
        def run(self, *a):
            raise RuntimeError("no such operator")
    with monkeypatch.context() as mp:
        mp.setattr(S, "_session", lambda: Bad())
        assert S.svt_probability(_record()) is None
    S._session.cache_clear()
    monkeypatch.setattr(S, "MODEL", tmp_path / "none.onnx")
    try:
        assert S.svt_probability(_record()) is None
    finally:
        S._session.cache_clear()


def test_the_model_in_the_repository_calls_a_drawn_sinus_tachycardia_nothing():
    pytest.importorskip("onnxruntime")
    assert S.MODEL.exists() and S.MODEL.stat().st_size <= 2_000_000
    p = S.svt_probability(_record(rate=115))
    assert p is not None and 0.0 <= p < P.SVT_NET_MIN_P


def test_a_page_with_neither_lead_ii_nor_v1_gives_no_answer():
    pytest.importorskip("onnxruntime")
    sig = _record()
    sig.provenance.lead_windows = {n: (0.0, 2.5) for n in LEADS}
    assert S.svt_probability(sig) is None
    sig.provenance.lead_windows = {**{n: (0.0, 2.5) for n in LEADS}, "II": (0.0, 10.0)}
    assert S.svt_probability(sig) is not None


def test_the_acceptance_is_scored_by_the_written_rules():
    import importlib.util

    spec = importlib.util.spec_from_file_location("svt_score", SRC.parents[1] / "tools" / "svt_check" / "score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.SILENT == P._SVT_SILENT | P._VT_FAMILY

    def rec(name, db, c, new=False, hr=120.0, **more):
        return {"name": name, "db": db, "c": c, "at": False, "dx": [], "codes": [], "hr": hr, "new": new, "diff": [],
                "long": False, **more}
    good = ([rec(f"c{i}", "chap", "svt", i < 5) for i in range(10)] + [rec(f"g{i}", "geo", "svt", i < 4) for i in range(12)]
            + [rec(f"t{i}", "geo", "st", i < 8) for i in range(500)] + [rec(f"s{i}", "sph", "st") for i in range(50)])
    out = m.score(good)
    assert out["accepted"] and out["chap"]["svt"] == (5, 10) and out["geo"]["st"] == (8, 500)
    worse = [*good, rec("x", "geo", "oth", True)]                                          # 4 right of 13 in Georgia
    assert not m.score(worse)["conditions"]["e: a third right in Georgia"] and not m.score(worse)["accepted"]
    more = [*good, rec("JS09908", "chap", "svt", True), rec("w", "chap", "svt", codes=["wide_qrs_tachycardia"]),
            rec("slow", "chap", "svt", hr=99.0), rec("e", "chap", "svt", hr=None, error="x")]
    assert m.score(more)["chap"]["svt"] == (5, 11)          # the copy, the silenced and the slow are out; the error is a miss
    assert not m.score([*good, rec("d", "geo", "st", diff=["alerts"])])["accepted"]
