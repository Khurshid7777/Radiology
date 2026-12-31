"""D379: non-sustained VT on NEW Holter data — SDDB (audited .atr beat files only) and MIT-BIH Long-Term (ltdb), 10-s
windows classed as in tools/vt_bench (vt_full / vt_run / af / control), 2 leads resampled to 500 Hz.

    python tools/vt_bench/holter.py rows --out <rows.json> --split even|odd [--shard i/n]
    python tools/vt_bench/holter.py score <rows.json> [...]

Split by record number: even = tuning, odd = acceptance (D379). Rows keep codes, alerts, HR and QRS only (no signal).
Data: data/sddb, data/ltdb (git-ignored, PhysioNet ODC-By); only records whose audited annotations hold a run >= 4 V.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "vt_bench"))
import run as vb  # noqa: E402

DBS = {"sddb": "data/sddb", "ltdb": "data/ltdb"}


def rows_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    from cardiolens.pipeline import run_pipeline

    k, nsh = (int(v) for v in a.shard.split("/"))
    want = 0 if a.split == "even" else 1
    paths = sorted((db, str(p)[:-4]) for db, d in DBS.items() for p in (ROOT / d).glob("*.dat")
                   if int(re.sub(r"\D", "", p.stem)) % 2 == want)
    rows = []
    for db, path in paths[k::nsh]:
        try:
            wins, fs = vb.windows(path)
        except Exception as ex:
            print(f"skip {path}: {ex}", file=sys.stderr)
            continue
        for kind, s0, tr in wins:
            row = {"db": db, "rec": Path(path).name, "s0": s0, "kind": kind, **tr}
            try:
                res = run_pipeline(vb.load(path, s0, int(vb.WIN_S * fs)), mode="A")
                m = res.measurements
                row.update(codes=sorted(res.findings.codes()), alerts=[x.code for x in res.safety.alerts],
                           hr=m.heart_rate_bpm, qrs=m.intervals.qrs_ms, n_r=len(m.r_peaks_samples or []))
            except Exception as ex:
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            rows.append(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows))


def score_cmd(files: list[str]) -> None:
    rows = [r for f in files for r in json.loads(Path(f).read_text()) if "codes" in r]
    af = {"atrial_fibrillation", "possible_atrial_fibrillation"}
    crit = {"ventricular_tachycardia", "wide_complex_tachycardia", "ventricular_fibrillation"}
    sel = {"NSVT>=4 >=100": vb.nsvt,
           "run>=4 any rate": lambda r: r["kind"] == "vt_run" and r.get("run", 0) >= 4,
           "run3": lambda r: r["kind"] == "vt_run" and r.get("run") == 3,
           "vt_full": lambda r: r["kind"] == "vt_full", "af": lambda r: r["kind"] == "af",
           "control": lambda r: r["kind"] == "control"}
    for name, f in sel.items():
        rs = [r for r in rows if f(r)]
        if not rs:
            continue
        vt = sum(bool(set(r["codes"]) & vb.VT_CODES) for r in rs)
        afo = sum(bool(set(r["codes"]) & af) and not set(r["codes"]) & vb.VT_CODES for r in rs)
        al = sum(bool(set(r["alerts"]) & crit) for r in rs)
        recs = len({(r["db"], r["rec"]) for r in rs})
        print(f"{name:16s} n={len(rs):4d} ({recs:2d} зап.) семья ЖТ {vt:4d} ({vt / len(rs):.2f})  "
              f"ФП без ЖТ {afo:4d} ({afo / len(rs):.2f})  тревоги {al}")
    print("errors:", sum("error" in r for f in files for r in json.loads(Path(f).read_text())))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--split", choices=("even", "odd"), required=True)
    r.add_argument("--shard", default="0/1")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    a = ap.parse_args()
    rows_cmd(a) if a.cmd == "rows" else score_cmd(a.files)


if __name__ == "__main__":
    main()
