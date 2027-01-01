"""D445: the site with the doubt about an SVT named by the rate, and without it.

    python tools/svt_check/doubt.py run   <list.json> <out.jsonl> [k/n]     list: [{"name", "path", "db", "label": "svt"|"st"|..., "age"}]
    python tools/svt_check/doubt.py score <out.jsonl> ...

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
DOUBT = "svt_doubt_p"


def _load(q: dict):
    if q["path"].endswith((".jpg", ".png")):
        from cardiolens.telegram.analyze import digitize_photo

        sig = digitize_photo(q["path"], **q.get("scale", {}))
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
            "alerts": [(x.code, x.label_ru) for x in a.safety.alerts], "mode": a.report.mode}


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


def score(files: list[str]) -> dict:
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    out: dict = {"records": len(rows), "errors": [(r["name"], r["error"]) for r in rows if "error" in r],
                 "not the same but the line": [r["name"] for r in rows if r.get("same") is False]}
    groups = collections.defaultdict(list)
    for r in rows:
        if r.get("svt"):
            groups[f"{r['db']} {r['label']}"].append(r)
    for k, v in sorted(groups.items()):
        d = [r for r in v if "p" in r]
        out[k] = {"named SVT": len(v), "worded as rather sinus": len(d),
                  **({"which": [(r["name"], r["hr"], r.get("age"), r["p"]) for r in d]} if k.endswith("svt") else {})}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:5])
    else:
        print(json.dumps(score(sys.argv[2:]), ensure_ascii=False, indent=1))
