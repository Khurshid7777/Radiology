"""SD-177: the labels-against-layout agreement (measurement only, not in the scan) and the decision rule of its tool."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from ecgscan.layout.labels import Label, layout_agreement

spec = importlib.util.spec_from_file_location("lc", Path(__file__).parents[2] / "tools" / "scanner" / "label_layout_check.py")
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)

PPM, PITCH = 12.0, 300.0


def panels():
    """A 3x4 sheet: four columns, three rows, each window starting at x0 = column * 1000."""
    names = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
    return [SimpleNamespace(lead=names[r][c], x0=100 + c * 1000, baseline=200 + r * PITCH)
            for r in range(3) for c in range(4)]


def label(lead, col, row, dx=30.0, dy=-40.0):
    return Label(lead, 100 + col * 1000 + dx, 200 + row * PITCH + dy, 0.9)


def test_labels_at_the_windows_starts_agree_with_the_layout():
    ls = [label("I", 0, 0), label("aVR", 1, 0), label("V2", 2, 1), label("V6", 3, 2), label("aVF", 1, 2)]
    got = layout_agreement(ls, panels(), px_per_mm=PPM, pitch_px=PITCH)
    assert got["matched"] == 5 and got["agreement"] == 1.0 and got["disagree"] == []


def test_a_wrong_layout_is_given_away_and_little_evidence_says_nothing():
    swapped = [label("I", 0, 0), label("II", 0, 1), label("III", 0, 2), label("aVR", 1, 0)]
    wrong = [SimpleNamespace(lead=p.lead, x0=p.x0, baseline=p.baseline) for p in panels()]
    for p in wrong:                                           # the same windows named in another order
        p.lead = {"I": "II", "II": "I"}.get(p.lead, p.lead)
    got = layout_agreement(swapped, wrong, px_per_mm=PPM, pitch_px=PITCH)
    assert got["agreement"] == 0.5 and "I!=II" in got["disagree"]
    few = layout_agreement([label("I", 0, 0), label("aVR", 1, 0)], panels(), px_per_mm=PPM, pitch_px=PITCH)
    assert few["matched"] == 2 and few["agreement"] is None


def test_labels_elsewhere_are_ignored():
    stray = [Label("II", 5000.0, 200.0, 0.9), label("V1", 2, 0, dy=-500.0), label("I", 0, 0), label("aVR", 1, 0),
             label("V1", 2, 0), label("V4", 3, 0)]
    got = layout_agreement(stray, panels(), px_per_mm=PPM, pitch_px=PITCH)
    assert got["matched"] == 4 and got["agreement"] == 1.0


def test_the_decision_rule_of_the_tool():
    def row(r, w, s=1.0):
        return {"right": {"agreement": r}, "wrong": {"agreement": w}, "ocr_s": s}

    good = [row(1.0, 0.2) for _ in range(10)] + [{"ocr_s": 1.0} for _ in range(5)]
    assert lc.verdict(good)["pass"]
    assert not lc.verdict([row(1.0, 0.2, 9.0) for _ in range(10)])["pass"]                 # too slow
    assert not lc.verdict([row(0.7, 0.2) for _ in range(10)])["pass"]                      # a right layout under 0.8
    assert not lc.verdict([row(1.0, 0.9) for _ in range(10)])["pass"]                      # a wrong layout not given away
    assert not lc.verdict([row(None, 0.2) for _ in range(10)])["pass"]                     # too few evaluated
    assert lc.row_pitch(panels()) == PITCH
