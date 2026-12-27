"""D433: "possible junctional rhythm" is a line of its own; no rule, alert or ST context reads it, and nothing is taken back."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

import cardiolens.ml.junction_check as J
import cardiolens.pipeline as P
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.contracts.signal import SignalRepresentation

SRC = Path(P.__file__).parent
CODE = "possible_junctional_rhythm"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
EVEN = list(range(300, 4800, 500))


@pytest.fixture(autouse=True)
def _switched_on(monkeypatch):
    monkeypatch.setattr(P, "JUNCTION_NET", True)


def _record(rate=60, p_uv=0.12, st_uv=0.0, digitized=False):
    """A drawn regular narrow rhythm; ``p_uv``: height of the P before the QRS as a share of the R (0: none)."""
    t, v = np.arange(5000), np.zeros((12, 5000))
    r = [500, 900, 400, -700, 100, 650, 200, 400, 800, 1400, 1300, 1000]
    for p in range(300, 4800, round(500 * 60 / rate)):
        for i in range(12):
            v[i] += r[i] * np.exp(-0.5 * ((t - p) / 8) ** 2) + 0.2 * r[i] * np.exp(-0.5 * ((t - p - 130) / 22) ** 2)
            v[i] += p_uv * r[i] * np.exp(-0.5 * ((t - p + 75) / 11) ** 2)
            if st_uv and i in (1, 2, 5):
                v[i] += st_uv / (1 + np.exp(-(t - p - 24) / 3)) / (1 + np.exp((t - p - 120) / 10))
    sig = SignalRepresentation(signal=v, sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    sig.patient.age_years = 50
    sig.provenance.digitized = digitized
    return sig


def _run(monkeypatch, p, codes=(), norms=None, peaks=EVEN, digitized=False):
    monkeypatch.setattr(J, "junctional_probability", lambda sig, rp: p)
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    audit: list[str] = []
    P._possible_junctional(_record(digitized=digitized), Measurements(heart_rate_bpm=60, r_peaks_samples=list(peaks)),
                           norms or {}, fs, audit)
    return fs, audit


def test_the_line_is_added_and_nothing_is_taken_away(monkeypatch):
    fs, audit = _run(monkeypatch, 0.99, ("sinus_rhythm", "first_degree_av_block"))
    assert [f.code for f in fs.findings] == ["sinus_rhythm", "first_degree_av_block", CODE]
    f = fs.by_code(CODE)
    assert f.label_ru.startswith("Возможен узловой ритм") and "ehtimoli" in f.label_uz and f.confidence == 0.5
    assert [(e.feature, e.value) for e in f.evidence] == [("junction_net_p", "0.99")] and "D433" in audit[0]


@pytest.mark.parametrize("p", [None, float("nan"), 0.0])
def test_silent_below_the_threshold_without_a_model_and_on_nan(monkeypatch, p):
    assert not _run(monkeypatch, p)[0].findings
    assert not _run(monkeypatch, np.nextafter(P.JUNCTION_NET_MIN_P, 0))[0].findings


@pytest.mark.parametrize("code", sorted(P._JUNCTION_SILENT | P._VT_FAMILY))
def test_silent_beside_a_rhythm_that_excludes_it(monkeypatch, code):
    assert _run(monkeypatch, 0.99, (code,))[0].codes() == {code}


@pytest.mark.parametrize("peaks", [[], EVEN[:3], [300, 800, 1000, 1700, 2100, 3000, 3300]])
def test_silent_on_too_few_or_uneven_beats(monkeypatch, peaks):
    assert not _run(monkeypatch, 0.99, peaks=peaks)[0].findings


def test_silent_for_a_child_on_a_photo_and_when_switched_off(monkeypatch):
    assert not _run(monkeypatch, 0.99, norms={"age_group": "pediatric"})[0].findings
    assert not _run(monkeypatch, 0.99, digitized=True)[0].findings
    monkeypatch.setattr(P, "JUNCTION_NET", False)
    assert not _run(monkeypatch, 0.99)[0].findings


def test_no_finding_or_alert_rule_reads_the_code():
    users = {f.relative_to(SRC).as_posix() for f in SRC.rglob("*.py")
             if re.search(r"possible_junctional_rhythm|POSSIBLE_JUNCTIONAL\b", f.read_text(encoding="utf-8"))}
    assert users == {"pipeline.py", "layer5_causal/engine.py", "clinical_context.py"}


@pytest.mark.parametrize("st_uv", [0.0, 350.0])
def test_on_a_whole_record_only_the_line_and_the_confidence_change(monkeypatch, st_uv):
    monkeypatch.setattr(J, "junctional_probability", lambda sig, rp: 0.999)
    out = {}
    for on in (False, True):
        monkeypatch.setattr(P, "JUNCTION_NET", on)
        out[on] = P.run_pipeline(_record(st_uv=st_uv), mode="B")
    off, on = out[False], out[True]
    assert CODE in on.findings.codes()
    assert bool(off.safety.alerts) == bool(st_uv)                            # there is an alert to lose
    assert on.report.mode != "B"                                             # a doctor reads it
    assert [f.model_dump() for f in on.findings.findings if f.code != CODE] == [f.model_dump() for f in off.findings.findings]
    assert on.safety.alerts == off.safety.alerts and on.causal_graph.critical_flags == off.causal_graph.critical_flags
    assert on.report.confidence_value <= max(off.report.confidence_value, 0.5)


def test_a_ventricular_fibrillation_found_later_takes_the_line_away(monkeypatch):
    monkeypatch.setattr(J, "junctional_probability", lambda sig, rp: 0.99)
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (True, []))
    monkeypatch.setattr(P, "vf_is_harmonic", lambda *a, **k: False)
    codes = P.run_pipeline(_record(), mode="A").findings.codes()
    assert "ventricular_fibrillation" in codes and CODE not in codes


def test_the_advice_does_not_contradict_the_line():
    from cardiolens.clinical_context import advise

    lab = {CODE: "Возможен узловой ритм"}
    beats = advise(["palpitations"], None, {CODE, "sinus_rhythm"}, lab)
    assert len(beats) == 1 and "аритмии нет" not in beats[0].ru and "узловой" in beats[0].ru and "tugun" in beats[0].uz
    faint = advise(["syncope"], None, {CODE}, lab)
    assert len(faint) == 1 and faint[0].urgent and lab[CODE] in faint[0].ru


def test_a_broken_or_missing_model_changes_nothing(monkeypatch, tmp_path):
    class Bad:
        def run(self, *a):
            raise RuntimeError("no such operator")
    with monkeypatch.context() as mp:
        mp.setattr(J, "_session", lambda: Bad())
        assert J.junctional_probability(_record(), EVEN) is None
    J._session.cache_clear()
    monkeypatch.setattr(J, "MODEL", tmp_path / "none.onnx")
    try:
        assert J.junctional_probability(_record(), EVEN) is None
    finally:
        J._session.cache_clear()


def test_the_network_input_masks_the_leads_and_enlarges_the_p():
    x, mask = np.full((12, 230), 500.0, np.float32), np.ones(12, np.float32)
    x[:, :20] += 30.0                                                         # its own median is the zero
    mask[3] = 0
    v = J.network_input(x, mask, 1.0, 0.1)
    assert v.shape == (1, 38, 230) and v.dtype == np.float32
    assert v[0, 0, 0] == pytest.approx(0.06) and v[0, 12, 0] == pytest.approx(0.5) and not v[0, [3, 15, 27]].any()
    assert v[0, 36, 0] == pytest.approx(-2 / 3) and v[0, 37, 0] == pytest.approx(0.5)


def _score():
    spec = importlib.util.spec_from_file_location("jscore", SRC.parents[1] / "tools" / "junction_check" / "score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.score


def test_the_acceptance_is_scored_by_the_written_rules():
    score = _score()

    def part(db, c, n, new, **more):
        return [{"name": f"{db}{c}{i}", "db": db, "c": c, "long": False, "new": i < new, "differs": False, "compared": True, **more}
                for i in range(n)]
    good = (part("chap", "target", 10, 4) + part("geo", "target", 10, 3) + part("chap", "unsure", 9, 9)
            + part("geo", "sinus", 1000, 2) + part("geo", "other", 1000, 4) + part("sph", "sinus", 1000, 2)
            + part("sph", "target", 3, 0) + part("sph", "other", 1000, 0) + part("chap", "sinus", 1000, 0) + part("chap", "other", 1000, 5))
    out = score(good)
    assert out["accepted"] and out["chap"]["target"] == (4, 10) and len(out["geo"]["false"]) == 6
    extra = {"db": "geo", "long": False, "differs": False, "compared": True}
    seventh = [*good, {"name": "x", "c": "other", "new": True, **extra}]                 # 3 right of 10 lines in Georgia
    assert not score(seventh)["conditions"]["d: a third right in Georgia"] and not score(seventh)["accepted"]
    failed = [*good, {"name": "y", "c": "target", "error": "x", **extra}]                # an error on a target is a miss
    assert score(failed)["geo"]["target"] == (3, 11) and not score(failed)["accepted"]
    assert not score([*good, {"name": "z", "c": "other", "new": False, **extra, "differs": True}])["accepted"]
    crash = score([*good, {"name": "w", "c": "other", "error": "x", **extra}])            # a crash is a false line
    assert len(crash["geo"]["false"]) == 7 and not crash["accepted"] and crash["errors"][0][2] == "w"
    assert not score([{**r, "compared": False} for r in good])["accepted"]
    assert not score([r for r in good if r["db"] != "sph"])["accepted"]
    silent = [{**r, "new": False} for r in good]
    assert not score(silent)["conditions"]["d: a third right in Georgia"]


def test_the_model_in_the_repository_tells_a_drawn_sinus_rhythm_from_one_without_p():
    pytest.importorskip("onnxruntime")
    assert J.MODEL.exists() and J.MODEL.stat().st_size <= 2_000_000
    sinus, none = (J.junctional_probability(_record(p_uv=h), EVEN) for h in (0.12, 0.0))
    assert 0.0 <= sinus < P.JUNCTION_NET_MIN_P and sinus < none


def test_too_few_beats_or_leads_give_no_answer():
    pytest.importorskip("onnxruntime")
    sig = _record()
    assert J.junctional_probability(sig, EVEN[:3]) is None and J.junctional_probability(sig, None) is None
    limb = SignalRepresentation(signal=sig.signal[:6], sampling_rate_hz=500.0, lead_names=LEADS[:6], duration_s=10.0,
                                source="wfdb")
    assert J.junctional_probability(limb, EVEN) is None
