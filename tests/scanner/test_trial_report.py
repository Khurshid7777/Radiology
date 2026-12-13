"""SD-201: the scanner's report on a de-identified clinic-trial folder, on a synthetic folder built from a stand sheet."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
import cv2

from ecgscan.bench.cases import generate_suite

TOOL = Path(__file__).resolve().parents[2] / "tools/scanner/trial_scanner_report.py"


def _tool():
    spec = importlib.util.spec_from_file_location("trial_scanner_report", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["trial_scanner_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_find_offset_finds_where_the_printed_sheet_starts():
    tool = _tool()
    rng = np.random.default_rng(0)
    x = np.zeros(7500)
    t = 0.4
    while t < 14.6:                               # irregular beats (a perfectly regular train matches at every beat)
        i = int(t * 500)
        x[i - 3:i + 3] += 1.0
        t += rng.uniform(0.6, 1.0)
    x += rng.normal(0, 0.01, x.size)
    start = 1.3                                   # the sheet begins 1.3 s into the record
    out = x[int(start * 500): int(start * 500) + 3000]
    got = tool.find_offset(x, 500.0, out, 0.0)
    assert abs(got - start) < 0.02
    got2 = tool.find_offset(x, 500.0, out[500:1250], 1.0)       # a panel that starts 1 s into the sheet
    assert abs(got2 - start) < 0.02


def test_a_trial_folder_gives_a_report_with_the_st_error_and_no_names(tmp_path):
    tool = _tool()
    cases, _ = generate_suite("smoke", tmp_path / "cases", cases_per_slice=1, slices=["clean_scan"])
    case = cases[0]
    out = tmp_path / "trial"
    (out / "7").mkdir(parents=True)
    img = cv2.imread(str(case.image_path))
    cv2.imwrite(str(out / "7" / "photo_1.png"), img)
    leads = sorted({t.lead for t in case.truth.traces if t.kind == "panel"} | {t.lead for t in case.truth.traces})
    sig = {}
    for t in case.truth.traces:
        n = int(round(case.truth.fs * 10))
        base = sig.setdefault(t.lead, np.zeros(n))
        i0 = int(round(t.start_s * case.truth.fs))
        base[i0: i0 + len(t.samples_mv)] = t.samples_mv
    names = [ld for ld in leads if ld in sig]
    np.savez_compressed(out / "7" / "orig.npz", signal=np.array([sig[n] * 1000.0 for n in names]), fs=case.truth.fs, leads=np.array(names))
    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "split", "device", "phone", "ref", "photos", "original"])
        w.writeheader()
        w.writerow({"id": "7", "split": "check", "device": "Edan", "phone": "Redmi", "ref": "SR", "photos": "photo_1.png",
                    "original": "orig.npz"})
        w.writerow({"id": "8", "split": "tune", "device": "", "phone": "", "ref": "", "photos": "a.png;b.png", "original": ""})
    import sys as _sys
    argv = _sys.argv
    _sys.argv = ["x", str(out)]
    try:
        tool.main()
    finally:
        _sys.argv = argv
    rows = [json.loads(line) for line in (out / "_report" / "scanner_rows.jsonl").read_text().splitlines()]
    assert rows[0]["id"] == "7" and rows[0]["status"] in ("ok", "needs_confirmation") and rows[0]["r_median"] > 0.9
    assert abs(rows[0]["st_abs_median_uv"]) < 50 and abs(rows[0]["offset_s"]) < 0.1
    assert rows[1]["skipped"] == "several photos"
    text = (out / "_report" / "scanner_report.md").read_text(encoding="utf-8")
    assert "## check" in text and "ошибка уровня ST" in text and "Edan" not in text.split("## check")[0]
    assert "photo_1.png" not in text
