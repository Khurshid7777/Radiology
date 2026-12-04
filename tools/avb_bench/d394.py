"""D394: Mobitz I (Wenckebach) — measurement of the core and of the D366 raw P detections, then the rule.

    python tools/avb_bench/d394.py dump SET --out <file.jsonl> [--shard k/n]
    SET: mimic (D381 sets, EVEN subject_id; avb2 split by the machine statement into wenck / avb2),
         chapman_even / chapman_odd (data/avb_bench by JS number parity: 2AVB1, 2AVB, 3AVB, SB, SR)
    python tools/avb_bench/d394.py study <dump.jsonl> [...]

dump: the same row as tools/at_bench/d393.py dump (codes, HR, R peaks at 500 Hz, raw D366 P detections per lead).
Positions and numbers only; signals stay under data/ (git-ignored). MIMIC labels are the machine's: tuning only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "avb_bench"))
sys.path.insert(0, str(ROOT / "tools" / "at_bench"))

WENCK = re.compile(r"wenck|mobitz i\b|mobitz type i\b|mobitz 1\b")
MOBITZ2 = re.compile(r"mobitz (type )?(ii|2)\b")


def num(s) -> int:
    return int("".join(c for c in str(s) if c.isdigit()))


def mimic_wenck(studies: set[str]) -> set[str]:
    out = set()
    with (ROOT / "data/mimic-iv-ecg/machine_measurements.csv").open() as f:
        r = csv.reader(f)
        h = next(r)
        ri = [i for i, x in enumerate(h) if x.startswith("report_")]
        st = h.index("study_id")
        for row in r:
            if row[st] in studies:
                t = " ".join(row[i] for i in ri).lower()
                if WENCK.search(t) and not MOBITZ2.search(t):
                    out.add(row[st])
    return out


def items(name: str):
    from d391 import _aged

    from cardiolens.layer1_ingestion import load_wfdb
    if name == "mimic":
        base = ROOT / "data/mimic-iv-ecg/d381"
        recs = json.loads((base / "manifest.json").read_text())["records"]
        wk = mimic_wenck({r["id"].split("_")[1] for r in recs if r["set"] == "avb2"})
        for r in recs:
            lab = r["set"]
            if lab == "avb2" and r["id"].split("_")[1] in wk:
                lab = "wenck"
            yield r["id"], [lab], lambda p=str(base / r["path"]): load_wfdb(p)
        return
    if name.startswith("chapman_"):
        want = 0 if name.endswith("even") else 1
        d = ROOT / "data/avb_bench"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            if num(r["name"]) % 2 == want:
                def load(r=r):
                    s = _aged(load_wfdb(str(d / r["folder"] / r["name"])), r.get("age"))
                    s.patient.sex = {"Male": "male", "Female": "female"}.get(r.get("sex") or "")
                    return s
                yield r["name"], r["labels"], load
        return
    raise SystemExit(f"unknown set {name}")


def dump_cmd(a) -> None:
    from d393 import dump_one
    warnings.filterwarnings("ignore")
    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for j, (rid, lab, load) in enumerate(items(a.set)):
            if j % n != k:
                continue
            row = {"set": a.set, "id": rid, "labels": lab}
            try:
                row.update(dump_one(load()))
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump"])
    ap.add_argument("set")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    dump_cmd(a)


if __name__ == "__main__":
    main()
