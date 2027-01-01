"""D445: the site with the doubt about an SVT named by the rate, and without it.

    python tools/svt_check/doubt.py run   <list.json> <out.jsonl> [k/n]
    python tools/svt_check/doubt.py score <list.json> <out.jsonl> ...

The list: [{"name", "path", "db", "label", "age"}], and "patient" (Leipzig), "fs" and "uv" (microvolts in a unit, for .npy of 12 leads in
the usual order). Labels: svt, svt_mixed (a flutter, AF or sinus code beside it: listed, not counted), st, af (AF or flutter).

A record the rule touched is read again with the rule off, and all but that line, its confidence and the words of the reason for a
doctor must be the same. ``path`` is a WFDB record, or a photo of a page (.jpg / .png).
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

SVT = "supraventricular_tachycardia"
DOUBT = "svt_net_p"
SURE = "Суправентрикулярная тахикардия (ЧСС"


def _load(q: dict):
    if q["path"].endswith((".jpg", ".png")):
        from cardiolens.telegram.analyze import digitize_photo

        sig = digitize_photo(q["path"], **q.get("scale", {}))
    elif q["path"].endswith(".npy"):
        import numpy as np

        from cardiolens.contracts.signal import SignalRepresentation

        x = np.load(q["path"]).astype(np.float32) * q["uv"]
        sig = SignalRepresentation(source="wfdb", signal=x, sampling_rate_hz=q["fs"], duration_s=x.shape[1] / q["fs"],
                                   lead_names=["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"])
    else:
        from cardiolens.layer1_ingestion import load_wfdb

        sig = load_wfdb(q["path"])
    if q.get("age") is not None:
        sig.patient.age_years = float(q["age"])
    return sig


def _rest(a) -> dict:
    """Everything the doctor gets but the SVT line: compared with the rule on and off."""
    return {"codes": sorted(a.findings.codes()), "m": a.measurements.model_dump_json(),
            "lines": [(f.code, f.label_ru, f.label_uz, f.confidence) for f in a.findings.findings if f.code != SVT],
            "alerts": [(x.code, x.label_ru) for x in a.safety.alerts], "mode": a.report.mode, "implausible": a.causal_graph.implausible_flags}


def run(src: str, out: str, part: str = "0/1") -> None:
    import cardiolens.pipeline as P

    k, n = map(int, part.split("/"))
    done = {json.loads(x)["name"] for x in Path(out).read_text().splitlines()} if Path(out).exists() else set()
    with open(out, "a") as o:
        for q in json.loads(Path(src).read_text())[k::n]:
            if q["name"] in done:
                continue
            r, t = {**q}, time.time()
            try:
                a = P.run_pipeline(_load(q), mode="B")
                f = a.findings.by_code(SVT)
                r.update(hr=a.measurements.heart_rate_bpm, codes=sorted(a.findings.codes()), svt=f is not None, line=f.label_ru if f else None)
                p = f.evidence_map().get(DOUBT) if f else None
                if p is not None:
                    P.SVT_DOUBT = False
                    try:
                        b = P.run_pipeline(_load(q), mode="B")
                    finally:
                        P.SVT_DOUBT = True
                    r.update(p=float(p), same=_rest(a) == _rest(b), was=b.findings.by_code(SVT).label_ru)
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {str(e)[:100]}"
            r["s"] = round(time.time() - t, 1)
            o.write(json.dumps(r, ensure_ascii=False) + "\n")
            o.flush()


def score(src: str, files: list[str]) -> dict:
    """The conditions as written in DECISIONS before the run (D445, after the review). None: too few records, not verified."""
    want = {q["name"] for q in json.loads(Path(src).read_text())}
    rows = {r["name"]: r for f in files for r in map(json.loads, Path(f).read_text().splitlines())}
    named = [r for r in rows.values() if r.get("line") and ("p" in r or r["line"].startswith(SURE))]
    out: dict = {"records": len(rows), "missing": sorted(want - set(rows)), "errors": [(r["name"], r["error"]) for r in rows.values() if "error" in r]}
    table = collections.defaultdict(lambda: [0, 0])
    for r in named:
        table[f"{r['db']} {r['label']}"][0] += 1
        table[f"{r['db']} {r['label']}"][1] += "p" in r
    out["named SVT, of them worded as rather sinus"] = dict(sorted(table.items()))
    out["doubted though not sinus"] = [(r["name"], r["db"], r["label"], r["hr"], r.get("age"), r["p"]) for r in named if "p" in r and r["label"] != "st"]

    def n(label, *dbs, doubted=False):
        return [r for r in named if r["label"] == label and (not dbs or r["db"] in dbs) and (not doubted or "p" in r)]

    page = [r for r in named if r["db"].endswith("-page")]
    plain = [r for r in named if not r["db"].endswith("-page")]
    c: dict = {}
    a = n("svt", "ptbxl")
    c["1a PTB-XL SVT: at most 1, of 8 or more"] = None if len(a) < 8 else sum("p" in r for r in a) <= 1
    per = collections.defaultdict(list)
    for r in n("svt", "leipzig"):
        per[r["patient"]].append("p" in r)
    total = sum(map(len, per.values()))
    c["1b Leipzig: at most 5 % of the pieces, no patient over a third, 5 patients or more"] = None if len(per) < 5 else (
        sum(map(sum, per.values())) <= 0.05 * total and all(sum(v) <= len(v) / 3 for v in per.values()))
    st = [r for r in plain if r["label"] == "st"]
    by = collections.defaultdict(list)
    for r in st:
        by[r["db"]].append("p" in r)
    c["2 sinus: half in all (20 or more), 40 % in each base of 10 or more"] = None if len(st) < 20 else (
        sum("p" in r for r in st) >= 0.5 * len(st) and all(sum(v) >= 0.4 * len(v) for v in by.values() if len(v) >= 10))
    plain_rows = [r for r in rows.values() if not r["db"].endswith("-page")]
    c["3 the rest the same, errors at most 1 %, none missing"] = (
        all(r.get("same", True) for r in rows.values()) and sum("error" in r for r in plain_rows) <= 0.01 * len(plain_rows) and not out["missing"])
    sheets = collections.defaultdict(list)
    for r in page:
        if r["label"] == "svt":
            sheets[r["record"]].append("p" in r)
    c["4 pages: at most 1 SVT record, of 8 records and 15 pages or more"] = None if len(sheets) < 8 or sum(map(len, sheets.values())) < 15 else (
        sum(any(v) for v in sheets.values()) <= 1)
    af = [r for r in plain if r["label"] == "af"]
    c["6 AF / flutter: at most 10 %, of 15 or more"] = None if len(af) < 15 else sum("p" in r for r in af) <= 0.1 * len(af)
    out["Leipzig by patient"] = {k: [len(v), sum(v)] for k, v in sorted(per.items())}
    out["pages by record"] = {k: [len(v), sum(v)] for k, v in sorted(sheets.items())}
    out["conditions"] = c
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:5])
    else:
        print(json.dumps(score(sys.argv[2], sys.argv[3:]), ensure_ascii=False, indent=1))
