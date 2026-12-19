"""SD-177: do the printed lead labels agree with the layout a sheet was read by, and do they give a wrong layout away?

    .venv/bin/python tools/scanner/label_layout_check.py run <cases dir> <bench cases.jsonl> --shard k/n > out.jsonl
    .venv/bin/python tools/scanner/label_layout_check.py report out1.jsonl out2.jsonl ...

Stand cases only (development data). Per sheet: the labels are read once on the rectified image; the agreement is computed
for the layout the scanner chose and for a deliberately wrong one (given as a hint). Only counts are printed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time
from pathlib import Path

WRONG = {"3x4+rhythm": "6x2", "3x4": "6x2", "6x2": "3x4", "6x2+rhythm": "3x4", "12x1": "3x4", "3x4 strip": "3x4",
         "3x4+3rhythm": "6x2"}
OK_MIN_SHARE = 0.40          # of the sheets, evaluated for the right layout
RIGHT_MIN = 0.8              # no evaluated right layout may fall under this
WRONG_MAX = 0.5              # a wrong layout is given away when its agreement is under this
WRONG_SHARE = 0.60           # ... for at least this share of the evaluated wrong layouts
TIME_MAX_S = 2.0


def row_pitch(panels) -> float:
    ys = sorted({round(p.baseline) for p in panels})
    gaps = [b - a for a, b in itertools.pairwise(ys) if b - a > 5]
    return float(statistics.median(gaps)) if gaps else 0.0


def verdict(rows: list[dict]) -> dict:
    """The decision rule of SD-177 over the measured rows."""
    right = [r["right"]["agreement"] for r in rows if r.get("right") and r["right"]["agreement"] is not None]
    wrong = [r["wrong"]["agreement"] for r in rows if r.get("wrong") and r["wrong"]["agreement"] is not None]
    secs = [r["ocr_s"] for r in rows if "ocr_s" in r]
    out = {"sheets": len(rows), "right_evaluated": len(right), "right_min": min(right) if right else None,
           "wrong_evaluated": len(wrong), "wrong_given_away": sum(1 for a in wrong if a < WRONG_MAX),
           "ocr_s_median": round(statistics.median(secs), 2) if secs else None}
    out["pass"] = bool(rows and len(right) >= OK_MIN_SHARE * len(rows) and min(right) >= RIGHT_MIN
                       and wrong and out["wrong_given_away"] >= WRONG_SHARE * len(wrong)
                       and out["ocr_s_median"] is not None and out["ocr_s_median"] <= TIME_MAX_S)
    return out


def run(cases: Path, bench: Path, shard: tuple[int, int]) -> None:
    from ecgscan.bench.cases import load_case
    from ecgscan.layout.labels import layout_agreement, read_lead_labels
    from ecgscan.pipeline import ScanDebug, ScanHints, scan

    rows = [json.loads(line) for line in bench.read_text().splitlines() if line.strip()]
    for i, row in enumerate(rows):
        if i % shard[1] != shard[0] or row["status"] == "rejected":
            continue
        case = load_case(cases / row["slice"] / row["case_id"])
        truth = case.truth.layout
        dbg = ScanDebug()
        res = scan(str(case.image_path), debug=dbg)
        if res.status == "rejected" or not dbg.readings or dbg.rectified is None:
            continue
        rect = dbg.rectified
        ppm = rect.px_per_mm
        t = time.perf_counter()
        labels = read_lead_labels(rect.bgr)
        ocr_s = time.perf_counter() - t
        panels = [r.panel for r in dbg.readings]
        out = {"case": row["case_id"], "slice": row["slice"], "truth": truth, "auto": res.layout.name, "labels": len(labels),
               "ocr_s": round(ocr_s, 2)}
        if res.layout.name == truth:
            out["right"] = layout_agreement(labels, panels, px_per_mm=ppm, pitch_px=row_pitch(panels))
        bad = WRONG.get(truth)
        if bad:
            dbg2 = ScanDebug()
            res2 = scan(str(case.image_path), debug=dbg2, hints=ScanHints(layout=bad))
            if dbg2.readings:
                p2 = [r.panel for r in dbg2.readings]
                out["wrong_layout"] = bad
                out["wrong"] = layout_agreement(labels, p2, px_per_mm=ppm, pitch_px=row_pitch(p2))
            del res2
        for k in ("right", "wrong"):
            if k in out:
                out[k].pop("disagree", None) if k == "right" else None
        print(json.dumps(out, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("cases", type=Path)
    r.add_argument("bench", type=Path)
    r.add_argument("--shard", default="0/1")
    g = sub.add_parser("report")
    g.add_argument("files", nargs="+", type=Path)
    a = ap.parse_args()
    if a.cmd == "run":
        k, n = (int(x) for x in a.shard.split("/"))
        run(a.cases, a.bench, (k, n))
    else:
        rows = [json.loads(line) for f in a.files for line in f.read_text().splitlines() if line.startswith("{")]
        print(json.dumps(verdict(rows), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
