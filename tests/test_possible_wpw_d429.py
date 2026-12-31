"""D429: "possible WPW, check" is a line of its own; no rule, alert or ST context reads it."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import cardiolens.ml.wpw_check as W
import cardiolens.pipeline as P
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.contracts.signal import SignalRepresentation

SRC = Path(P.__file__).parent
SHIPPED = P.WPW_NET
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500.0
PEAKS = [400 + 400 * i for i in range(11)]


@pytest.fixture(autouse=True)
def _switched_on(monkeypatch):
    monkeypatch.setattr(P, "WPW_NET", True)


def test_the_line_is_on_by_the_owners_decision():
    assert SHIPPED is True


# Amplitudes lead by lead, uV: P, delta, R, S, T of a drawn normal beat and of a drawn beat with a delta wave (R tall in V1).
P_WAVE = [60, 110, 60, -85, 20, 85, 40, 45, 40, 40, 40, 40]
NORMAL = ([500, 900, 400, -700, 100, 650, 200, 400, 800, 1400, 1300, 1000],
          [-80, -120, -60, 90, -40, -90, -900, -1400, -900, -500, -200, -80],
          [150, 250, 100, -200, 40, 170, -60, 350, 400, 350, 280, 200])
DELTA = [250, 450, 200, -350, 50, 320, 350, 600, 700, 700, 600, 450]
WPW = ([600, 900, 300, -750, 150, 600, 900, 1300, 1500, 1500, 1300, 1000],
       [-16, -24, -12, 18, -8, -18, -180, -280, -180, -100, -40, -16],
       [-80, -150, -60, 110, -20, -100, -150, -250, -150, 100, 120, 80])


def _record(delta: bool, leads=LEADS, windows=None, st_uv=0.0):
    t = np.arange(5000)

    def bump(at, width):
        return np.exp(-0.5 * ((t - at) / width) ** 2)
    v = np.zeros((len(leads), 5000))
    qrs, s_wave, t_wave = WPW if delta else NORMAL
    for p in PEAKS:
        for row, name in enumerate(leads):
            j = LEADS.index(name)
            v[row] += P_WAVE[j] * bump(p - (68 if delta else 80), 12) + qrs[j] * bump(p, 13 if delta else 8)
            v[row] += s_wave[j] * bump(p + (28 if delta else 16), 9) + t_wave[j] * bump(p + 135, 28)
            if delta:
                v[row] += DELTA[j] * bump(p - 24, 11)
            if st_uv and name in ("II", "III", "aVF"):
                v[row] += st_uv / (1 + np.exp(-(t - p - 24) / 3)) / (1 + np.exp((t - p - 150) / 12))
    sig = SignalRepresentation(signal=v, sampling_rate_hz=FS, lead_names=list(leads), duration_s=10.0, source="wfdb")
    sig.patient.age_years = 50
    if windows:
        sig.provenance.lead_windows = windows
    return sig


def _run(monkeypatch, p, codes=(), norms=None):
    monkeypatch.setattr(W, "wpw_probability", lambda sig, r: p)
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    audit: list[str] = []
    P._possible_wpw(None, Measurements(), norms or {}, fs, audit)
    return fs, audit


def test_the_line_is_added_and_nothing_is_taken_away(monkeypatch):
    fs, audit = _run(monkeypatch, 0.91, ("rbbb", "st_elevation", "sinus_rhythm"))
    assert [f.code for f in fs.findings] == ["rbbb", "st_elevation", "sinus_rhythm", "possible_wpw"]
    f = fs.by_code("possible_wpw")
    assert f.label_ru.startswith("Возможна преэкзитация (WPW)") and "ehtimoli" in f.label_uz
    assert f.confidence == 0.5 and [(e.feature, e.value) for e in f.evidence] == [("wpw_net_p", "0.91")]
    assert "D429" in audit[0]


@pytest.mark.parametrize("p", [None, float("nan"), 0.0, 0.69])
def test_silent_below_the_threshold_without_a_model_and_on_nan(monkeypatch, p):
    fs, audit = _run(monkeypatch, p)
    assert not fs.findings and not audit


@pytest.mark.parametrize("code", ["wpw_preexcitation", "paced_rhythm", "ventricular_tachycardia", "wide_complex_tachycardia",
                                  "wide_qrs_tachycardia"])
def test_silent_beside_a_named_wpw_a_pacemaker_and_a_ventricular_tachycardia(monkeypatch, code):
    assert _run(monkeypatch, 0.99, (code,))[0].codes() == {code}


def test_silent_for_a_child_and_when_switched_off(monkeypatch):
    assert not _run(monkeypatch, 0.99, norms={"age_group": "pediatric"})[0].findings
    monkeypatch.setattr(P, "WPW_NET", False)
    assert not _run(monkeypatch, 0.99)[0].findings


def test_no_finding_or_alert_rule_reads_the_code():
    """A rule that read it would let the network hide an infarction: only the advice on symptoms and the graph may."""
    users = {f.relative_to(SRC).as_posix() for f in SRC.rglob("*.py")
             if re.search(r"possible_wpw\b|POSSIBLE_WPW\b", f.read_text(encoding="utf-8").replace("def _possible_wpw", "")
                          .replace("_possible_wpw(", ""))}
    # feedback/learning.py (D430) only notes beside a doctor's answer that the line was shown; it decides nothing.
    assert users == {"pipeline.py", "layer5_causal/engine.py", "clinical_context.py", "feedback/learning.py"}


@pytest.mark.parametrize(("st_uv", "alert"), [(350.0, "st_elevation"), (0.0, None)])
def test_on_a_whole_record_only_the_line_the_confidence_and_mode_b_change(monkeypatch, st_uv, alert):
    monkeypatch.setattr(W, "wpw_probability", lambda sig, r: 0.95)
    out = {}
    for on in (False, True):
        monkeypatch.setattr(P, "WPW_NET", on)
        out[on] = P.run_pipeline(_record(False, st_uv=st_uv), mode="B")
    off, on = out[False], out[True]
    if alert:
        assert alert in off.findings.codes() and off.safety.alerts          # there is something to lose
    assert [f.model_dump() for f in on.findings.findings if f.code != "possible_wpw"] == [
        f.model_dump() for f in off.findings.findings]
    assert "possible_wpw" in on.findings.codes()
    assert on.safety.alerts == off.safety.alerts
    assert on.causal_graph.critical_flags == off.causal_graph.critical_flags
    assert on.causal_graph.implausible_flags == off.causal_graph.implausible_flags
    assert on.report.confidence_value <= max(off.report.confidence_value, 0.5)   # never surer
    assert on.report.mode != "B"                                             # a doctor reads it


def test_a_ventricular_fibrillation_found_later_takes_the_line_away(monkeypatch):
    monkeypatch.setattr(W, "wpw_probability", lambda sig, r: 0.95)
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (True, []))
    monkeypatch.setattr(P, "vf_is_harmonic", lambda *a, **k: False)
    codes = P.run_pipeline(_record(False), mode="A").findings.codes()
    assert "ventricular_fibrillation" in codes and "possible_wpw" not in codes


def test_beside_an_af_the_pr_is_not_asked_for(monkeypatch):
    f = _run(monkeypatch, 0.9, ("atrial_fibrillation",))[0].by_code("possible_wpw")
    assert "PR" not in f.label_ru and "PR" not in f.label_uz and "дельта-волну" in f.label_ru
    assert "PR" in _run(monkeypatch, 0.9)[0].by_code("possible_wpw").label_ru


def test_the_advice_on_a_faint_and_palpitations_does_not_contradict_the_line():
    from cardiolens.clinical_context import advise

    lab = {"possible_wpw": "Возможна преэкзитация (WPW)"}
    beats = advise(["palpitations"], None, {"possible_wpw"}, lab)
    assert len(beats) == 1 and "WPW" in beats[0].ru and "WPW" in beats[0].uz and "аритмии нет" not in beats[0].ru
    assert "холтер" in beats[0].ru and "xolter" in beats[0].uz                    # the advice to record an attack stays
    assert not advise(["palpitations"], None, {"possible_wpw", "atrial_fibrillation"}, lab)
    faint = advise(["syncope"], None, {"possible_wpw"}, lab)
    assert len(faint) == 1 and faint[0].urgent and lab["possible_wpw"] in faint[0].ru


def test_the_line_does_not_read_as_an_artefact():
    from cardiolens.layer5_causal.engine import _standalone_codes

    assert "possible_wpw" in _standalone_codes()


def test_the_beat_is_cut_from_what_the_page_prints():
    x, k = W.median_beats(_record(False), PEAKS)
    assert x.shape == (12, W.N) and k.sum() == 12
    assert abs(int(np.argmax(x[0])) - 80) <= 1                              # R 320 ms after the start, at 250 Hz
    windows = {n: (0.0, 2.5) if i < 6 else (2.5, 5.0) for i, n in enumerate(LEADS)}
    windows["V6"] = (9.7, 10.0)                                            # no whole beat in 0.3 s
    x, k = W.median_beats(_record(False, windows=windows), PEAKS)
    assert k.sum() == 11 and k[11] == 0 and not x[11].any()


def test_too_few_leads_or_beats_give_no_answer():
    assert W.wpw_probability(_record(True, leads=LEADS[:5]), PEAKS) is None
    assert W.wpw_probability(_record(True, leads=LEADS[:8]), PEAKS) is None      # the limb leads and two chest leads
    assert W.wpw_probability(_record(True), PEAKS[:1]) is None
    assert W.wpw_probability(_record(True), None) is None


def test_a_broken_model_changes_nothing(monkeypatch):
    class Bad:
        def run(self, *a):
            raise RuntimeError("no such operator")
    monkeypatch.setattr(W, "_session", lambda: Bad())
    assert W.wpw_probability(_record(True), PEAKS) is None


def test_the_model_in_the_repository_answers(monkeypatch):
    """The (synthetic) sinus rhythm of data/samples: an answer, below the threshold, no line."""
    pytest.importorskip("onnxruntime")
    from cardiolens.layer1_ingestion import load_wfdb

    assert W.MODEL.exists()
    seen: list[float | None] = []
    real = W.wpw_probability
    monkeypatch.setattr(W, "wpw_probability", lambda sig, r: seen.append(real(sig, r)) or seen[-1])
    r = P.run_pipeline(load_wfdb(str(SRC.parents[1] / "data" / "samples" / "sample_ecg")), mode="A")
    assert len(seen) == 1 and seen[0] is not None and 0.0 <= seen[0] < P.WPW_NET_MIN_P
    assert "possible_wpw" not in r.findings.codes()


def test_the_model_tells_a_delta_wave_from_a_normal_beat():
    """A model that always says no (or yes) fails here."""
    pytest.importorskip("onnxruntime")
    assert W.wpw_probability(_record(True), PEAKS) > 0.9
    assert W.wpw_probability(_record(False), PEAKS) < 0.3


def test_without_the_model_file_nothing_is_added(monkeypatch, tmp_path):
    W._session.cache_clear()
    monkeypatch.setattr(W, "MODEL", tmp_path / "none.onnx")
    try:
        assert W.wpw_probability(_record(True), PEAKS) is None
    finally:
        W._session.cache_clear()
