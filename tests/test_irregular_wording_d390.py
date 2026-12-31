"""D390: pr_borderline goes under a pacemaker like first_degree_av_block; "Irregular rhythm (rule out AF)" drops the
"(rule out AF)" only when AF / possible AF / flutter is already named (ectopy does not rule AF out)."""

import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet


def _f(code, ru="x", uz="x"):
    return Finding(code=code, group="rhythm", label_ru=ru, label_uz=uz, confidence=0.6)


def _irr():
    return _f("irregular_rhythm", "Нерегулярный ритм (исключить ФП)", "Notekis ritm (BF ni istisno qilish)")


def test_pr_borderline_is_withheld_under_a_pacemaker():
    assert "pr_borderline" in P._PACED_EXCLUDES and "first_degree_av_block" in P._PACED_EXCLUDES


@pytest.mark.parametrize("cause", ["atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter",
                                   "rr_pause_af"])
def test_named_cause_drops_rule_out_af(cause):
    fs, audit = FindingSet(findings=[_irr(), _f(cause)]), []
    P._irregular_wording(fs, audit)
    f = fs.by_code("irregular_rhythm")
    assert (f.label_ru, f.label_uz) == ("Нерегулярный ритм", "Notekis ritm") and "D390" in audit[-1]
    assert fs.codes() == {"irregular_rhythm", cause}


@pytest.mark.parametrize("other", ["sinus_rhythm", "ventricular_ectopy", "supraventricular_ectopy", "ventricular_bigeminy",
                                   "sinus_arrhythmia", "sinus_pause", "complete_av_block"])
def test_ectopy_or_no_cause_keeps_the_hint(other):
    """Ectopy, sinus arrhythmia, a pause or an AV block can come with a missed AF — the hint stays."""
    fs, audit = FindingSet(findings=[_irr(), _f(other)]), []
    P._irregular_wording(fs, audit)
    assert fs.by_code("irregular_rhythm").label_ru == "Нерегулярный ритм (исключить ФП)" and not audit


def test_the_d358_text_is_not_touched():
    d358 = "Нерегулярный ритм; перед большинством комплексов — одинаковый зубец P с постоянным PR: ФП не подтверждается"
    fs, audit = FindingSet(findings=[_f("irregular_rhythm", d358), _f("supraventricular_ectopy")]), []
    P._irregular_wording(fs, audit)
    assert fs.by_code("irregular_rhythm").label_ru == d358 and not audit
