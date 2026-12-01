"""SD-188: how well does "our heart rate against the recorder's printed one" give away a wrong paper speed?

    .venv/bin/python tools/scanner/speed_hr_check.py run <cases dir> <bench cases.jsonl> --shard k/n > out.jsonl
    .venv/bin/python tools/scanner/speed_hr_check.py report out1.jsonl out2.jsonl ...

Stand cases only (development data), one scan per sheet at the right speed. A wrong speed multiplies or divides the ratio by exactly 2
(the time axis stretches), so the strength of the check is read off the same run: a wrong speed would be given away when the ratio at the
right speed lies in [0.9, 1.1]. Only numbers are printed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

BANDS = ((0.45, 0.55), (1.8, 2.2))
EVAL_MIN_SHARE = 0.40        # of the sheets, with a printed heart rate and >= 5 beats
FALSE_MAX = 0.02             # right speed flagged
CAUGHT_MIN = 0.80            # wrong speed given away
TIME_MAX_S = 0.05
CATCH = (0.9, 1.1)


def verdict(rows: list[dict]) -> dict:
    ev = [r for r in rows if r.get("ratio") is not None]
    false = [r for r in ev if any(lo <= r["ratio"] <= hi for lo, hi in BANDS)]
    caught = [r for r in ev if CATCH[0] <= r["ratio"] <= CATCH[1]]
    secs = [r["calc_s"] for r in ev]
    out = {"sheets": len(rows), "evaluated": len(ev), "false_alarms": len(false), "caught": len(caught),
           "calc_s_median": round(statistics.median(secs), 4) if secs else None,
           "ratio_off_band": sorted(round(r["ratio"], 2) for r in ev if not CATCH[0] <= r["ratio"] <= CATCH[1])[:20]}
    out["pass"] = bool(rows and ev and len(ev) >= EVAL_MIN_SHARE * len(rows) and len(false) <= FALSE_MAX * len(ev)
                       and len(caught) >= CAUGHT_MIN * len(ev) and out["calc_s_median"] <= TIME_MAX_S)
    return out


def run(cases: Path, bench: Path, shard: tuple[int, int]) -> None:
    from ecgscan.bench.cases import load_case
    from ecgscan.pipeline import ScanDebug, scan
    from ecgscan.validate.speed_hr import our_hr

    rows = [json.loads(line) for line in bench.read_text().splitlines() if line.strip()]
    for i, row in enumerate(rows):
        if i % shard[1] != shard[0] or row["status"] == "rejected":
            continue
        case = load_case(cases / row["slice"] / row["case_id"])
        dbg = ScanDebug()
        res = scan(str(case.image_path), debug=dbg)
        out = {"case": row["case_id"], "slice": row["slice"], "status": res.status, "ratio": None}
        dm = res.header_ocr.device_measurements if res.header_ocr else None
        if res.status != "rejected" and dm and dm.hr_bpm and dbg.readings:
            traces = [r.trace for r in dbg.readings]
            t = time.perf_counter()
            ours = our_hr(traces, 500.0)
            out["calc_s"] = round(time.perf_counter() - t, 4)
            if ours:
                out.update(ours=round(ours, 1), device=dm.hr_bpm, ratio=round(ours / dm.hr_bpm, 3))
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
