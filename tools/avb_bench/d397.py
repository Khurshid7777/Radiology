"""D397: blocked (non-conducted) PAC — measurement of the core and of the raw D366 P detections.

    python tools/avb_bench/d397.py dump SET --out <file.jsonl> [--shard k/n]
    SET: chapman_even / chapman_odd (data/bpac_d397, SNOMED 251170000, by JS number parity), challenge (data/bpac_d397),
         sph (AHA 31, local records only), mit_tune (MIT-BIH 219, 201), mit_acc (MIT-BIH 108, 118, 231)

MIT-BIH: 10 s windows with a non-conducted P ("x"), not AF / flutter (as D285); the "x" positions are kept at 500 Hz.
Same row as tools/at_bench/d393.py dump. Positions and numbers only; signals stay under data/ (git-ignored).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "avb_bench"))
sys.path.insert(0, str(ROOT / "tools" / "at_bench"))
MIT = {"mit_tune": ("219", "201"), "mit_acc": ("108", "118", "231")}


def num(s) -> int:
    return int("".join(c for c in str(s) if c.isdigit()))


def items(name: str):
    from cardiolens.layer1_ingestion import load_wfdb
    if name in ("chapman_even", "chapman_odd", "challenge"):
        from d391 import _aged
        d = ROOT / "data/bpac_d397"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            if name == "challenge":
                if r["src"] != "challenge":
                    continue
            elif r["src"] != "chapman" or num(r["name"]) % 2 != (0 if name.endswith("even") else 1):
                continue

            def load(r=r):
                s = _aged(load_wfdb(str(d / r["path"])), r.get("age"))
                if r.get("sex"):
                    s.patient.sex = {"Male": "male", "Female": "female"}.get(r["sex"])
                return s
            yield r["name"], r["dx"], load, None
        return
    if name == "sph":
        sys.path.insert(0, str(ROOT / "tools" / "sph"))
        from sph_load import load_sph
        for r in csv.DictReader((ROOT / "data/sph/metadata.csv").open()):
            f = ROOT / "data/sph/records" / f"{r['ECG_ID']}.h5"
            if "31" in r["AHA_Code"].replace("+", ";").split(";") and f.exists():
                yield r["ECG_ID"], [r["AHA_Code"]], lambda f=f: load_sph(f), None
        return
    if name in MIT:
        import wfdb
        from vt_bench.run import load, rhythm_spans
        for rec in MIT[name]:
            p = str(ROOT / "data/mitdb" / rec)
            a, hdr = wfdb.rdann(p, "atr"), wfdb.rdheader(p)
            w = int(10 * hdr.fs)
            spans = rhythm_spans(a, hdr.sig_len)
            for s0 in range(0, hdr.sig_len - w, w):
                xs = [int(s) for s, y in zip(a.sample, a.symbol) if y == "x" and s0 <= s < s0 + w]
                rh = next((r for x0, x1, r in spans if x0 <= s0 < x1), "?")
                if not xs or rh.startswith(("AF", "AFL")):
                    continue
                x500 = [round((s - s0) * 500 / hdr.fs) for s in xs]
                yield f"{rec}_{s0}", ["x"], lambda p=p, s0=s0, w=w: load(p, s0, w), x500
        return
    raise SystemExit(f"unknown set {name}")


def dump_cmd(a) -> None:
    from d393 import dump_one
    warnings.filterwarnings("ignore")
    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for j, (rid, lab, load, x500) in enumerate(items(a.set)):
            if j % n != k:
                continue
            row = {"set": a.set, "id": rid, "labels": lab}
            if x500 is not None:
                row["x500"] = x500
            try:
                row.update(dump_one(load()))
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("set")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    {"dump": dump_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
