"""D414: a found pacemaker rhythm is not "does not fit the picture, maybe an artefact"; mode B still asks for a doctor."""
from types import SimpleNamespace

import pytest

from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer5_causal import analyze
from cardiolens.layer6_interpret.policy import decide_mode
from cardiolens.pipeline import load_rule_base, run_pipeline


def _paced(mode):
    from cardiolens.layer1_ingestion import generate_synthetic_ecg

    sig = generate_synthetic_ecg(bbb="lbbb", heart_rate_bpm=70, seed=0)
    sig.context.pacemaker = True                     # a wide QRS + the doctor's word: the paced rules
    return run_pipeline(sig, mode=mode)


def test_the_conclusion_has_no_artefact_line_for_a_paced_rhythm():
    from cardiolens.outputs.conclusion import _implausible_labels

    r = _paced("A")
    assert "paced_rhythm" in r.findings.codes()
    assert "paced_rhythm" not in r.causal_graph.implausible_flags
    for ru in (True, False):
        assert not any("стимулятор" in x or "stimulyator" in x for x in _implausible_labels(r, ru))


def test_another_unexplained_finding_keeps_the_line():
    odd = [Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.8) for c in ("paced_rhythm", "made_up_code")]
    assert analyze(FindingSet(findings=odd), load_rule_base()).implausible_flags == ["made_up_code"]


@pytest.mark.parametrize("kw,critical,mode,word", [
    ({"paced": True}, False, "escalate", "электрокардиостимулятора"),
    ({"paced": True}, True, "escalate", "критическая"),
    ({"paced": True, "digitized": True}, False, "escalate", "по фото"),
    ({}, False, "B", None),
])
def test_mode_b_sends_a_paced_record_to_a_doctor_with_the_right_reason(kw, critical, mode, word):
    graph = SimpleNamespace(critical_flags=[], implausible_flags=[], confidence=0.99)
    d = decide_mode("B", graph, SimpleNamespace(has_critical=critical), min_overall=0.5, quality_ok=True, **kw)
    assert d.mode == mode and (word is None or word in d.reason)


def test_mode_b_on_the_whole_pipeline():
    r = _paced("B")
    assert "paced_rhythm" in r.findings.codes()
    # the reason itself: a low confidence alone would escalate too and hide a lost wiring in interpret()
    assert r.report.mode == "escalate" and "электрокардиостимулятора" in (r.report.escalation_reason or "")


def test_the_uzbek_page_has_the_new_reason():
    from pathlib import Path

    page = (Path(__file__).resolve().parents[1] / "src/cardiolens/api/static/index.html").read_text(encoding="utf-8")
    assert f"'{_paced('B').report.escalation_reason}':" in page
