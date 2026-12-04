"""D394: Mobitz I (Wenckebach) — measurement of the core and of the D366 raw P detections, then the rule.

    python tools/avb_bench/d394.py dump SET --out <file.jsonl> [--shard k/n]
    SET: mimic (D381 sets, EVEN subject_id; avb2 split by the machine statement into wenck / avb2),
         chapman_even / chapman_odd (data/avb_bench by JS number parity: 2AVB1, 2AVB, 3AVB, SB, SR)
    python tools/avb_bench/d394.py accept SET --out <file.jsonl> [--shard k/n]
    SET (acceptance, never tuned on): chapman_odd; sph (83-88, SB only, norm only, AF, flutter); af_odd, af2_odd,
         svt_odd (D393 sets); new_ptb (data/ptbxl_d392 PTB-XL NORM)
    python tools/avb_bench/d394.py score <accept.jsonl> [...]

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
    if name == "sph":
        from sph_load import load_sph
        have = {p.stem for p in (ROOT / "data/sph/records").glob("*.h5")}
        for r in csv.DictReader((ROOT / "data/sph/metadata.csv").open()):
            c = set(r["AHA_Code"].replace("+", ";").split(";"))
            if r["ECG_ID"] in have and (c & {"83", "84", "85", "86", "87", "88", "50", "51"} or c in ({"22"}, {"1"})):
                yield r["ECG_ID"], sorted(c), lambda rid=r["ECG_ID"]: load_sph(ROOT / "data/sph/records" / f"{rid}.h5")
        return
    if name in ("af_odd", "af2_odd", "svt_odd"):
        from d393 import items as at_items
        yield from at_items(name)
        return
    if name == "new_d395":                # D395: Challenge 2021 (tools/avb_bench/fetch_d395.py)
        d = ROOT / "data/avb_d395"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            yield r["path"], r["labels"], lambda r=r: _aged(load_wfdb(str(d / r["path"])), r.get("age"))
        return
    if name == "new_ptb":
        from d392 import items as d392_items
        yield from d392_items(name)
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


def accept_one(sig_load) -> dict:
    """The core with D394 on; when it fired, once more with it off for the codes it replaced."""
    import cardiolens.pipeline as P
    from cardiolens.config import norms_for_patient
    P.MOBITZ1_P = True
    sig = sig_load()
    res = P.run_pipeline(sig, mode="A")
    codes = sorted(res.findings.codes())
    out = {"codes": codes, "alerts": sorted({a.code for a in res.safety.alerts}), "hr": res.measurements.heart_rate_bpm,
           "ped": norms_for_patient(sig.patient.age_years, sig.patient.age_days).get("age_group") == "pediatric",
           "fired": "second_degree_av_block_mobitz1" in codes}
    if out["fired"]:
        P.MOBITZ1_P = False
        off = P.run_pipeline(sig_load(), mode="A")
        P.MOBITZ1_P = True
        out["codes_off"] = sorted(off.findings.codes())
        out["alerts_off"] = sorted({a.code for a in off.safety.alerts})
    return out


def accept_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(ROOT / "tools" / "sph"))
    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for j, (rid, lab, load) in enumerate(items(a.set)):
            if j % n != k:
                continue
            row = {"set": a.set, "id": rid, "labels": lab}
            try:
                row.update(accept_one(load))
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


MOBITZ1_DOC = ("2AVB1", "83")
AF_CODES = {"atrial_fibrillation", "possible_atrial_fibrillation"}


def kind(r: dict) -> str:
    lab, s = set(r["labels"]), r["set"]
    if s == "new_d395":
        return {"AVB2": "mobitz1?avb2", "AVB": "avb_unspec", "AFIB": "af"}.get(r["labels"][0], "ctrl " + r["labels"][0])
    if lab & set(MOBITZ1_DOC):
        return "mobitz1"
    if lab & {"2AVB", "84", "85", "86", "87"}:
        return "avb2_other"
    if lab & {"3AVB", "88"}:
        return "avb3"
    if (s == "sph" and lab in ({"22"}, {"1"})) or s == "new_ptb" or (s == "chapman_odd" and lab & {"SB", "SR"}):
        return "norm_sb_sr"
    if (s == "sph" and "50" in lab) or (s in ("af_odd", "af2_odd") and "AFIB" in lab):
        return "af"
    return "other_ctrl"


def score_cmd(a) -> None:
    rows = [json.loads(x) for f in a.files for x in Path(f).read_text().splitlines()]
    err = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r and not r.get("ped")]
    print(f"rows {len(rows)}, errors {len(err)}, pediatric skipped {len(rows) - len(err) - len(ok)}")
    by: dict = {}
    for r in ok:
        by.setdefault(kind(r), []).append(r)
    for k, g in sorted(by.items()):
        fired = [r for r in g if r["fired"]]
        af_w = [r for r in fired if AF_CODES & set(r.get("codes_off", []))]
        alerts = [r for r in fired if r["alerts"] != r.get("alerts_off")]
        cab = sum("complete_av_block" in r["codes"] for r in g)
        print(f"{k:12s} n={len(g):5d} Mobitz I {len(fired):3d}  AF withdrawn {len(af_w):3d}  alerts changed "
              f"{len(alerts):3d}  complete block named {cab:3d}")
        if not k.startswith("mobitz1"):
            for r in fired:
                print(f"    {r['set']} {r['id']} {r['labels']} hr {r['hr']} off {r.get('codes_off')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("dump", "accept"):
        d = sub.add_parser(c)
        d.add_argument("set")
        d.add_argument("--out", type=Path, required=True)
        d.add_argument("--shard", default="0/1")
    sc = sub.add_parser("score")
    sc.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"dump": dump_cmd, "accept": accept_cmd, "score": score_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
