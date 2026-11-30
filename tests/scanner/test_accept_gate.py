"""SD-174: the rules of the acceptance gate, one violation each; an improvement never fails it."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("accept_gate", Path(__file__).parents[2] / "tools" / "scanner" / "accept_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def sheet(sl="photo_clean", status="ok", r=0.98, rr=1.0, qrs=3.0, qt=3.0, bad=False, seconds=8.0, reasons=()):
    return {"slice": sl, "status": status, "reasons": list(reasons), "r": r, "err": {"rr_ms": rr, "qrs_ms": qrs, "qt_ms": qt},
            "bad": bad, "seconds": seconds}


def base():
    return {f"photo_clean-00{i}": sheet() for i in range(3)} | {"scan_degraded-000": sheet("scan_degraded", "needs_confirmation", 0.9, qrs=44.0)}


def test_the_same_run_passes_and_an_improvement_is_a_note_not_a_failure():
    b = base()
    assert gate.compare(b, dict(b)) == ([], [])
    better = dict(b) | {"scan_degraded-000": sheet("scan_degraded", "ok", 0.97, qrs=4.0)}
    fails, notes = gate.compare(b, better)
    assert fails == [] and any("better" in n for n in notes)


def test_each_rule_catches_its_own_violation():
    b = base()
    worse = dict(b) | {"photo_clean-000": sheet(status="needs_confirmation")}
    assert any("status ok -> needs_confirmation" in f for f in gate.compare(b, worse)[0])
    worse = dict(b) | {"photo_clean-001": sheet(status="rejected", r=None)}
    assert any("-> rejected" in f for f in gate.compare(b, worse)[0])
    worse = dict(b) | {"photo_clean-002": sheet(bad=True)}
    assert any("'ok' with an interval off" in f for f in gate.compare(b, worse)[0])
    worse = dict(b) | {"photo_clean-000": sheet(status="needs_confirmation", qt=55.0)}
    assert any("qt_ms newly bad" in f for f in gate.compare(b, worse)[0])
    worse = {c: sheet(r=0.96) for c in b if c.startswith("photo_clean")} | {"scan_degraded-000": b["scan_degraded-000"]}
    assert any("photo_clean: median r" in f for f in gate.compare(b, worse)[0])
    worse = {c: sheet(qrs=5.5) for c in b if c.startswith("photo_clean")} | {"scan_degraded-000": b["scan_degraded-000"]}
    assert any("photo_clean: qrs_ms MAE" in f for f in gate.compare(b, worse)[0])
    fewer = {c: r for c, r in b.items() if c != "scan_degraded-000"}
    assert any("set of sheets differs" in f for f in gate.compare(b, fewer)[0])


def test_a_sheet_that_was_already_bad_is_not_newly_bad_and_a_refusal_is_not_bad():
    b = base()
    assert gate.is_bad(b["scan_degraded-000"], "qrs_ms") and not gate.is_bad(sheet(status="rejected", qrs=None), "qrs_ms")
    assert gate.is_bad(sheet(qrs=None), "qrs_ms")                       # read but not measured
    assert gate.compare(b, dict(b) | {"scan_degraded-000": sheet("scan_degraded", "needs_confirmation", 0.9, qrs=60.0)})[0] == []


def test_only_the_run_slices_are_compared_and_slow_runs_only_warn():
    b = base()
    only = {c: r for c, r in b.items() if c.startswith("photo_clean")}
    assert gate.compare(b, only, slices=["photo_clean"]) == ([], [])
    slow = {c: sheet(seconds=20.0) for c in b} | {"scan_degraded-000": b["scan_degraded-000"]}
    fails, notes = gate.compare(b, slow)
    assert fails == [] and any("median time" in n for n in notes)


def test_the_baseline_holds_numbers_only_and_the_report_says_the_result():
    row = {"case_id": "photo_clean-000", "slice": "photo_clean", "status": "ok", "reject_reasons": [], "r_median": 0.98,
           "interval_err_ms": {"rr_ms": 1.0, "qrs_ms": 2.0, "qt_ms": 3.0, "pr_ms": 4.0}, "bad": False, "elapsed_s": 8.1,
           "traces": [{"lead": "I"}], "error": None, "digitizer": "ecgscan"}
    s = gate.slim(row)
    assert set(s) == {"slice", "status", "reasons", "r", "err", "bad", "seconds"} and set(s["err"]) == {"rr_ms", "qrs_ms", "qt_ms"}
    assert "passed" in gate.report([], [], 114) and "FAILED" in gate.report(["x"], [], 114)


def test_the_stored_baseline_is_the_whole_standard_suite():
    import json

    data = json.loads(gate.BASELINE.read_text(encoding="utf-8"))
    assert len(data["sheets"]) == 114 and data["reason"]
    assert {r["slice"] for r in data["sheets"].values()} >= {"photo_clean", "scan_degraded", "layout_strip"}
