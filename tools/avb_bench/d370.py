"""D370: the D368 rule, a "P without QRS" counted only if it resembles the record's conducted P.

    python tools/avb_bench/d370.py tune <dump dir>                 # even ids: grid over k, r
    python tools/avb_bench/d370.py accept <dump dir> --k K --r R   # one run: odd Chapman / af_bench, new PTB-XL
"""
import argparse
import glob
import json

import numpy as np

FS = 500
SKIP = {"atrial_fibrillation", "atrial_flutter", "paced_rhythm", "possible_atrial_fibrillation"}


def load(d, w):
    return [json.loads(line) for f in sorted(glob.glob(f"{d}/f_{w}_*.jsonl")) for line in open(f) if "error" not in line]


def num(i):
    return int("".join(c for c in str(i) if c.isdigit()))


def feats(r, k, rr):
    rp = np.array(r.get("rp") or [], int)
    best = None
    for ln in ("II", "V1", "III", "aVF"):
        if ln in r and (best is None or len(r[ln]["grid"]) > len(r[best]["grid"])):
            best = ln
    if best is None or len(r[best]["grid"]) < 4 or len(rp) < 3:
        return None
    L = r[best]
    p = np.array(L["grid"], int)
    shape = L.get("shape") or [None] * len(p)
    amps = [s[0] for s in shape if s]
    ref = L.get("cond_amp") or (float(np.median(amps)) if amps else None)
    ratio = float(np.median(np.diff(rp)) / np.median(np.diff(p)))
    prs = [(q - p[(p < q - 0.08 * FS) & (p > q - 0.45 * FS)].max()) / FS
           for q in rp if ((p < q - 0.08 * FS) & (p > q - 0.45 * FS)).any()]

    def looks_like_p(i):
        s = shape[i]
        if k is None:
            return True
        if not s or ref is None or s[0] < k * ref:
            return False
        return rr is None or s[1] is None or s[1] >= rr

    blocked = sum(1 for i, t in enumerate(p) if t < rp.max()
                  and (not (rp > t).any() or (rp[rp > t][0] - t) / FS > 0.45) and looks_like_p(i))
    return dict(ratio=ratio, pr_share=len(prs) / len(rp), blocked=blocked,
                pr_iqr=float(np.subtract(*np.percentile(prs, [75, 25]))) if len(prs) >= 3 else None)


def rule(r, k, rr):
    codes = set(r["codes"])
    if codes & SKIP:
        if codes & {"paced_rhythm", "atrial_flutter", "possible_atrial_fibrillation"}:
            return None
        if not (r.get("hr") and r["hr"] < 50):
            return None
    f = feats(r, k, rr)
    if not f or f["blocked"] < 2 or f["ratio"] < 1.1:
        return None
    return "complete" if (f["pr_iqr"] is None or f["pr_iqr"] > 0.08 or f["pr_share"] < 0.5) else "second"


def cls(lab):
    s = set(lab)
    return "3AVB" if "3AVB" in s else ("2AVB" if s & {"2AVB", "2AVB1"} else "ctrl")


def pct(g, f):
    return round(100 * sum(map(f, g)) / max(1, len(g)), 2)


def chapman(avb, k, rr):
    g3 = [r for r in avb if cls(r["labels"]) == "3AVB"]
    g2 = [r for r in avb if cls(r["labels"]) == "2AVB"]
    gc = [r for r in avb if cls(r["labels"]) == "ctrl"]
    core3 = pct(g3, lambda r: "complete_av_block" in r["codes"])
    return {"3AVB_n": len(g3), "3AVB_core": core3,
            "3AVB_new": pct(g3, lambda r: rule(r, k, rr) == "complete" or "complete_av_block" in r["codes"]),
            "2AVB_n": len(g2),
            "2AVB_new": pct(g2, lambda r: rule(r, k, rr) is not None
                            or bool({"complete_av_block", "probable_av_block_2to1"} & set(r["codes"]))),
            "ctrl_n": len(gc), "ctrl_complete": pct(gc, lambda r: rule(r, k, rr) == "complete"),
            "ctrl_second": pct(gc, lambda r: rule(r, k, rr) == "second")}


def af(rows, k, rr):
    return {lab: pct([r for r in rows if r["labels"] == [lab]], lambda r: rule(r, k, rr) is not None)
            for lab in ("AFIB", "AFL", "PAC", "PVC", "SARRH")}


def ptb(rows, k, rr, labs=("SBRAD", "NORM", "1AVB", "AFIB", "2AVB", "3AVB")):
    out = {lab: {"n": len(g), "block": pct(g, lambda r: rule(r, k, rr) is not None),
                 "complete": pct(g, lambda r: rule(r, k, rr) == "complete")}
           for lab in labs for g in [[r for r in rows if lab in r["labels"]]]}
    norm = [r for r in rows if "NORM" in r["labels"]]
    out["NORM_alert_pp"] = round(pct(norm, lambda r: bool(r["alerts"]) or rule(r, k, rr) == "complete")
                                 - pct(norm, lambda r: bool(r["alerts"])), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "accept"])
    ap.add_argument("dir")
    ap.add_argument("--k", type=float)
    ap.add_argument("--r", type=float)
    a = ap.parse_args()
    if a.mode == "tune":
        avb = [r for r in load(a.dir, "avb") if num(r["id"]) % 2 == 0]
        afe = load(a.dir, "af")
        pt = [r for r in load(a.dir, "ptb") if int(r["id"]) % 2 == 0]
        for k, rr in [(None, None)] + [(k, rr) for k in (0.4, 0.5, 0.6) for rr in (None, 0.5, 0.7)]:
            print(json.dumps({"k": k, "r": rr, "chapman": chapman(avb, k, rr), "af": af(afe, k, rr),
                              "ptb": ptb(pt, k, rr, ("SBRAD", "NORM", "1AVB", "AFIB"))}))
        return
    avb = [r for r in load(a.dir, "avb") if num(r["id"]) % 2 == 1]
    pt_odd = [r for r in load(a.dir, "ptb") if int(r["id"]) % 2 == 1]
    print(json.dumps({"k": a.k, "r": a.r, "chapman_odd": chapman(avb, a.k, a.r), "af_odd": af(load(a.dir, "afodd"), a.k, a.r),
                      "ptb_new": ptb(load(a.dir, "ptbnew"), a.k, a.r, ("SBRAD", "NORM")),
                      "ptb_rhythm_odd_descr": ptb(pt_odd, a.k, a.r, ("2AVB", "3AVB"))}, indent=1))


if __name__ == "__main__":
    main()
