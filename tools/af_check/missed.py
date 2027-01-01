"""D446: the site with the hint at a missed AF / flutter, and without it.

    python tools/af_check/missed.py run   <list.json> <out.jsonl> [k/n]
    python tools/af_check/missed.py score <list.json> <ptbxl negatives in all> <out.jsonl> ...

The list: [{"name", "path", "db", "label": "af"|"flutter"|"none", "age"}], and "fs", "uv" (microvolts in a unit) for .npy of 12 leads in the
usual order; a photo of a page (.jpg) has "record". Every record is read with the hint off as well when the hint came.
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

HINT = "Возможно трепетание или фибрилляция предсердий"
AF = {"atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter"}
# what the hint may take back or reword (D393's "rather not AF"); every other line must stay word for word
MAY = {"possible_af_flutter", "sinus_rhythm", "sinus_arrhythmia", "irregular_rhythm_p_before_qrs"}
BESIDE = ("first_degree_av_block", "pr_borderline", "sinus_pause", "sinus_bradycardia", "supraventricular_ectopy")


def _load(q: dict):
    if q["path"].endswith((".jpg", ".png")):
        from cardiolens.telegram.analyze import digitize_photo

        sig = digitize_photo(q["path"])
    elif q["path"].endswith(".npy"):
        import numpy as np

        from cardiolens.contracts.signal import SignalRepresentation

        x = np.load(q["path"]).astype(np.float32) * q["uv"]
        sig = SignalRepresentation(source="wfdb", signal=x, sampling_rate_hz=q["fs"], duration_s=x.shape[1] / q["fs"],
                                   lead_names=["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"])
    else:
        from cardiolens.layer1_ingestion import load_wfdb

        sig = load_wfdb(q["path"])
    sig.patient.age_years = float(q["age"])
    return sig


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
                sig = _load(q)
                a = P.run_pipeline(sig.model_copy(deep=True), mode="B")
                hint = next((f for f in a.findings.findings if f.label_ru.startswith(HINT)), None)
                r.update(hr=a.measurements.heart_rate_bpm, codes=sorted(a.findings.codes()), hint=hint is not None)
                if hint is not None:
                    P.AF_MISSED = False
                    try:
                        b = P.run_pipeline(sig, mode="B")
                    finally:
                        P.AF_MISSED = True
                    plain = {P.SAME_P_RU: P.IRREGULAR_PLAIN_RU}      # D361's "AF is not confirmed": the one other line it may reword
                    lines = [{(f.code, plain.get(f.label_ru, f.label_ru)) for f in x.findings.findings if f.code not in MAY} for x in (a, b)]
                    alerts = [sorted((z.code, z.label_ru) for z in x.safety.alerts) for x in (a, b)]
                    r.update(p=float(hint.evidence_map()["af_net_p"]), was=sorted(b.findings.codes()), same=lines[0] == lines[1],
                             alerts=alerts[0] == alerts[1], measured=a.measurements == b.measurements)
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {str(e)[:100]}"
            r["s"] = round(time.time() - t, 1)
            o.write(json.dumps(r, ensure_ascii=False) + "\n")
            o.flush()


def score(src: str, negatives: str, files: list[str]) -> dict:
    """The conditions as written in DECISIONS before the run. None: too few records, not verified (= not accepted)."""
    want = {q["name"] for q in json.loads(Path(src).read_text())}
    rows = {r["name"]: r for f in files for r in map(json.loads, Path(f).read_text().splitlines())}
    good = [r for r in rows.values() if "error" not in r]
    page = (".jpg", ".png")
    sheet = [r for r in good if r["path"].endswith(page)]
    rec = [r for r in good if not r["path"].endswith(page)]
    # missed: labelled AF or flutter, and nothing of the kind named without the hint
    missed = [r for r in rec if r["label"] != "none" and (r["hint"] or not AF & set(r["codes"]))]
    none = [r for r in rec if r["label"] == "none"]
    hits = [r for r in good if r["hint"]]

    def share(v):
        return [sum(r["hint"] for r in v), len(v)]

    by = collections.defaultdict(list)
    for r in missed + none:
        by[r["db"], r["label"] if r["label"] == "none" else "missed " + r["label"]].append(r)
    out = {"records": len(rows), "missing": sorted(want - set(rows)), "errors": [(r["name"], r["error"]) for r in rows.values() if "error" in r][:20],
           "hint of": {" ".join(k): share(v) for k, v in sorted(by.items())},
           "false": [(r["name"], r["hr"], r["age"], r["p"], r["was"]) for r in none if r["hint"]],
           "changed more than it may": [(r["name"], r["same"], r["alerts"], r["measured"]) for r in hits if not (r["same"] and r["alerts"] and r["measured"])]}
    c: dict = {}
    a, n = share(missed)
    bases = collections.defaultdict(list)
    for r in missed:
        bases[r["db"]].append(r)
    c["1 found: 30 % of the missed (40 or more), 20 % in each base of 15 or more"] = None if n < 40 else (
        a >= 0.3 * n and all(share(v)[0] >= 0.2 * len(v) for v in bases.values() if len(v) >= 15))
    nb = collections.defaultdict(list)
    for r in none:
        nb[r["db"]].append(r)
    c["2 false: at most 0.5 % in each base of 1000 or more, two bases"] = None if sum(len(v) >= 1000 for v in nb.values()) < 2 else all(
        share(v)[0] <= 0.005 * len(v) for v in nb.values() if len(v) >= 1000)
    if nb.get("ptbxl") and bases.get("ptbxl"):
        right, wrong = share(bases["ptbxl"])[0], share(nb["ptbxl"])[0] / len(nb["ptbxl"]) * int(negatives)
        out["PTB-XL odd as it is: right, false"] = [right, round(wrong, 1)]
        c["3 a third of the hints right at PTB-XL's own shares"] = None if right + wrong == 0 else right >= (right + wrong) / 3
    else:
        c["3 a third of the hints right at PTB-XL's own shares"] = None
    out["beside the hint: right, false"] = {k: [sum(k in r["codes"] for r in v) for v in ([r for r in hits if r["label"] != "none"],
                                                                                       [r for r in hits if r["label"] == "none"])] for k in BESIDE}
    c["4 alerts, measurements and the other lines the same, errors at most 1 %, none missing"] = (
        not out["changed more than it may"] and len(rec) >= 0.99 * sum(not r["path"].endswith(page) for r in rows.values()) and not out["missing"])
    pages = "5 pages: at most 1 % false of 100 or more, 40 % of the missed found, 10 or more"
    c[pages] = None
    if sheet:
        read = [r for r in sheet if "photo_unreliable" not in r["codes"]]
        pos, neg = [r for r in read if r["label"] != "none"], [r for r in read if r["label"] == "none"]
        out["pages read: found, false; refused or failed"] = [share(pos), share(neg), sum(r["path"].endswith(page) for r in rows.values()) - len(read)]
        c[pages] = None if len(neg) < 100 or len(pos) < 10 else share(neg)[0] <= 0.01 * len(neg) and share(pos)[0] >= 0.4 * len(pos)
    out["conditions"] = c
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:5])
    else:
        print(json.dumps(score(sys.argv[2], sys.argv[3], sys.argv[4:]), ensure_ascii=False, indent=1))
