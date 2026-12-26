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
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500.0
PEAKS = [400 + 400 * i for i in range(11)]


def _record(delta: bool, leads=LEADS, windows=None):
    t = np.arange(5000)
    v = np.zeros(5000)
    for p in PEAKS:
        v += 1000 * np.exp(-0.5 * ((t - p) / 10) ** 2) + 200 * np.exp(-0.5 * ((t - p - 130) / 25) ** 2)
        if delta:                                            # a slurred start right after the P wave
            v += 350 * np.exp(-0.5 * ((t - p + 28) / 11) ** 2) + 90 * np.exp(-0.5 * ((t - p + 62) / 12) ** 2)
        else:
            v += 90 * np.exp(-0.5 * ((t - p + 85) / 12) ** 2)
    sig = SignalRepresentation(signal=np.tile(v, (len(leads), 1)), sampling_rate_hz=FS, lead_names=list(leads),
                               duration_s=10.0, source="wfdb")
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


def test_no_other_rule_reads_the_code():
    """An alert, an ST context or a bundle-branch rule that read it would let the network hide an infarction."""
    users = {f.relative_to(SRC).as_posix() for f in SRC.rglob("*.py") if re.search(r"""["']possible_wpw["']""", f.read_text(encoding="utf-8"))}
    assert users == {"pipeline.py", "layer5_causal/engine.py"}
    assert (SRC / "pipeline.py").read_text(encoding="utf-8").count('"possible_wpw"') == 1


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
