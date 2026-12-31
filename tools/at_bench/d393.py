"""D393: atrial tachycardia that the core names AF — the P train of the D366 detector (measurement, then the rule).

    python tools/at_bench/d393.py dump SET --out <file.jsonl> [--shard k/n]
    SET: svt_even / svt_odd (data/svt_bench, Chapman: AT, SVT, AFL, STACH, SR by JS number parity),
         af_even / af_odd, af2_even / af2_odd (data/af_bench, data/af_bench2: AFIB, AFL, PAC, PVC, SARRH)
    python tools/at_bench/d393.py study <dump.jsonl> [...]
    python tools/at_bench/d393.py accept SET --out <file.jsonl> [--shard k/n]     # SET: *_odd, new_at (Challenge 2021)
    python tools/at_bench/d393.py score <accept.jsonl> [...]

dump: the core as on the site -> codes, HR, QRS, R peaks at 500 Hz, and per lead (II, V1, III, aVF, I, V2) the raw
P detections of the D366 two-channel model (no grid gate: atrial rates above 150/min are out of its P-P range) with
each region's peak probability. Positions and numbers only; signals stay under data/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "avb_bench"))
LEADS = ("II", "V1", "III", "aVF", "I", "V2")


def num(s) -> int:
    return int("".join(c for c in str(s) if c.isdigit()))


def items(name: str):
    from d391 import _aged

    from cardiolens.layer1_ingestion import load_wfdb
    if name == "new_at":                  # Challenge 2021 (tools/at_bench/fetch_d393.py)
        d = ROOT / "data/at_d393"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            yield r["path"], r["labels"], lambda r=r: load_wfdb(str(d / r["path"]))
        return
    base, par = name.rsplit("_", 1)
    want = 0 if par == "even" else 1
    d = ROOT / "data" / {"svt": "svt_bench", "af": "af_bench", "af2": "af_bench2"}[base]
    for r in json.loads((d / "manifest.json").read_text())["records"]:
        if num(r["name"]) % 2 == want:
            def load(r=r):
                s = _aged(load_wfdb(str(d / r["folder"] / r["name"])), r.get("age"))
                s.patient.sex = {"Male": "male", "Female": "female"}.get(r.get("sex") or "")
                return s
            yield r["name"], r["labels"], load


def raw_p(x, fs, rp500):
    """Raw D366 detections: (centre at 500 Hz, peak probability) per region of >= 15 samples."""
    import numpy as np

    from cardiolens.layer3_measure import p_resid as R
    sess = R._session()
    if sess is None or len(x) < int(2 * fs) or not np.isfinite(x).all():
        return None
    y = R._prep(x, fs)
    two = np.stack([y, R._residual(y, np.asarray(rp500, int))])
    p = 1.0 / (1.0 + np.exp(-sess.run(None, {"x": two[None].astype(np.float32)})[0][0, 0]))
    on = p >= R.THRESHOLD
    e = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(int), [0]))))
    return [[int((a + b) // 2), round(float(p[a:b].max()), 3)] for a, b in zip(e[::2], e[1::2]) if b - a >= R.MIN_REGION]


def dump_one(sig) -> dict:
    import numpy as np

    from cardiolens.config import norms_for_patient
    from cardiolens.layer3_measure import p_resid
    from cardiolens.pipeline import run_pipeline
    res = run_pipeline(sig, mode="A")
    m, s = res.measurements, res.signal
    fs = float(s.sampling_rate_hz)
    rp500 = (np.asarray(m.r_peaks_samples or [], int) * (p_resid.FS / fs)).astype(int)
    p = {}
    if len(rp500) >= 3:
        for ln in LEADS:
            if ln in s.lead_names:
                p[ln] = raw_p(np.asarray(s.lead(ln), float), fs, rp500)
    norms = norms_for_patient(s.patient.age_years, s.patient.age_days)
    return {"codes": sorted(res.findings.codes()), "alerts": sorted({a.code for a in res.safety.alerts}),
            "hr": m.heart_rate_bpm, "qrs": m.intervals.qrs_ms, "ped": norms.get("age_group") == "pediatric",
            "n500": int(len(s.lead(s.lead_names[0])) * p_resid.FS / fs), "rp": rp500.tolist(), "p": p}


def dump_cmd(a) -> None:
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
    """The core with D393 on; when it fired, once more with it off for the codes it replaced."""
    import cardiolens.pipeline as P
    from cardiolens.config import norms_for_patient
    P.AF_P_BEFORE_QRS = True
    sig = sig_load()
    res = P.run_pipeline(sig, mode="A")
    codes = sorted(res.findings.codes())
    out = {"codes": codes, "alerts": sorted({a.code for a in res.safety.alerts}), "hr": res.measurements.heart_rate_bpm,
           "ped": norms_for_patient(sig.patient.age_years, sig.patient.age_days).get("age_group") == "pediatric",
           "fired": "irregular_rhythm_p_before_qrs" in codes}
    if out["fired"]:
        P.AF_P_BEFORE_QRS = False
        off = P.run_pipeline(sig_load(), mode="A")
        P.AF_P_BEFORE_QRS = True
        out["codes_off"] = sorted(off.findings.codes())
        out["alerts_off"] = sorted({a.code for a in off.safety.alerts})
    return out


def accept_cmd(a) -> None:
    warnings.filterwarnings("ignore")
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


def score_cmd(files) -> None:
    """The D393 acceptance table: per set and true label, AF named before / withdrawn."""
    import collections
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    err = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    print(f"rows {len(rows) + len(err)}, errors {len(err)}")
    af = {"atrial_fibrillation", "possible_atrial_fibrillation"}
    tab = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        before = set(r.get("codes_off", r["codes"]))
        tru = "AT" if "AT" in r["labels"] else "SVT" if "SVT" in r["labels"] else "AFIB" if "AFIB" in r["labels"] \
            else "AFL" if "AFL" in r["labels"] else "/".join(sorted(r["labels"]))
        t = tab[(r["set"], tru)]
        t[0] += 1
        t[1] += bool(before & af)
        t[2] += r["fired"]
    print(f"{'set':10s} {'label':12s} {'n':>5s} {'AF named':>9s} {'withdrawn':>9s}")
    for (s_, t_), v in sorted(tab.items()):
        print(f"{s_:10s} {t_:12s} {v[0]:5d} {v[1]:9d} {v[2]:9d}")
    print("\nfired:")
    for r in rows:
        if r["fired"]:
            ch = sorted(set(r["alerts"]) ^ set(r["alerts_off"]))
            print(f"  {r['set']:8s} {r['id']:28s} {'/'.join(r['labels']):10s} hr {r['hr'] and round(r['hr'])} "
                  f"dropped {sorted(set(r['codes_off']) - set(r['codes']))} alerts changed {ch}")


# --- the atrial train, offline ----------------------------------------------------------------------------------
def best_grid(d, n500, pp_lo=0.17, pp_hi=1.0, tol_frac=0.12, fs=500):
    """The best regular grid through the detections ``d`` (centres, 500 Hz): P-P in [pp_lo, pp_hi] s, tolerance
    ``tol_frac`` of the P-P (at most 60 ms). Returns pp (s), hits, cover (grid points hit between the first and last
    hit), span share of the record, CV of hit-to-hit intervals / k, or None."""
    import numpy as np
    d = np.sort(np.asarray(d, int))
    if d.size < 4:
        return None
    best = None
    for pp in np.arange(pp_lo, pp_hi, 0.005) * fs:
        tol = min(tol_frac * pp, 0.06 * fs)
        for a in d[: max(1, len(d) // 2)]:
            k = np.round((d - a) / pp)
            hit = np.abs(d - (a + k * pp)) <= tol
            if hit.sum() < 4:
                continue
            ks, idx = np.unique(k[hit], return_index=True)
            c = len(ks) / (ks.max() - ks.min() + 1)
            score = len(ks) * c * c
            if best is None or score > best[0]:
                best = (score, pp, d[hit][idx], ks, c)
    if best is None:
        return None
    _, pp, pts, ks, c = best
    step = np.diff(pts) / np.diff(ks)
    return {"pp": pp / fs, "hits": len(ks), "cover": c, "span": (pts[-1] - pts[0]) / n500,
            "cv": float(np.std(step) / np.mean(step)) if len(step) > 1 else 1.0}


def rec_feats(r, leads=("II", "V1", "III", "aVF", "I", "V2"), pmin=0.5):
    out = {}
    for ln in leads:
        p = (r.get("p") or {}).get(ln)
        if p:
            g = best_grid([c for c, pr in p if pr >= pmin], r["n500"])
            if g:
                out[ln] = g
    return out


def pre_p(r, ln, pmin=0.5, lo=0.08, hi=0.35):
    """Share of QRS (after the first) with a detection lo..hi s before it, and the IQR of those PR (ms)."""
    import numpy as np
    p = (r.get("p") or {}).get(ln)
    if not p or len(r["rp"]) < 4:
        return None
    d = np.array([c for c, pr in p if pr >= pmin])
    prs = []
    for q in r["rp"][1:]:
        w = d[(d >= q - hi * 500) & (d <= q - lo * 500)]
        if w.size:
            prs.append((q - w.max()) * 2.0)
    share = len(prs) / (len(r["rp"]) - 1)
    iqr = float(np.subtract(*np.percentile(prs, [75, 25]))) if len(prs) >= 3 else 999.0
    return share, iqr


def group(r):
    lab, c = set(r["labels"]), set(r["codes"])
    named = "AF" if "atrial_fibrillation" in c else "pAF" if "possible_atrial_fibrillation" in c else \
        "AFL" if "atrial_flutter" in c else "other"
    tru = "AT" if "AT" in lab else "SVT" if "SVT" in lab else "AFIB" if "AFIB" in lab else "AFL" if "AFL" in lab else \
        "/".join(sorted(lab))
    return tru, named


def study_cmd(files):
    import collections

    import numpy as np
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    rows = [r for r in rows if "error" not in r and not r["ped"]]
    tab = collections.Counter(group(r) for r in rows)
    print("true label x named:")
    for k, v in sorted(tab.items()):
        print(f"  {k[0]:12s} {k[1]:6s} {v}")
    print("\nnamed AF / possible AF: best lead grid (median [p10, p90])")
    sel = collections.defaultdict(list)
    for r in rows:
        tru, named = group(r)
        if named in ("AF", "pAF"):
            f = rec_feats(r)
            if f:
                b = max(f.values(), key=lambda g: g["hits"] * g["cover"] ** 2)
                nq = len(r["rp"])
                sel[tru].append((b["pp"], b["hits"], b["cover"], b["span"], b["cv"], b["hits"] / max(nq, 1),
                                 sum(g["cover"] >= 0.8 and g["span"] >= 0.6 for g in f.values())))
            else:
                sel[tru].append(None)
    print("\npre-P per QRS (best of II / V1 by share): share, PR IQR ms — median [p10, p90]; share>=.8 & IQR<=40")
    for tru in sorted(sel, key=lambda t: -len(sel[t])):
        v = []
        for r in rows:
            if group(r)[0] == tru and group(r)[1] in ("AF", "pAF"):
                f = [x for x in (pre_p(r, ln) for ln in ("II", "V1")) if x]
                if f:
                    v.append(max(f, key=lambda x: (x[0], -x[1])))
        if len(v) >= 3:
            a = np.array(v)
            q = np.percentile(a, [10, 50, 90], axis=0)
            ok = sum(1 for s_, i_ in v if s_ >= 0.8 and i_ <= 40)
            print(f"{tru:12s} n={len(v):4d} share {q[1,0]:.2f} [{q[0,0]:.2f},{q[2,0]:.2f}] IQR {q[1,1]:.0f} "
                  f"[{q[0,1]:.0f},{q[2,1]:.0f}]  pass {ok}")
    names = ("pp", "hits", "cover", "span", "cv", "P/QRS", "leads ok")
    for tru, v in sorted(sel.items(), key=lambda kv: -len(kv[1])):
        ok = np.array([x for x in v if x is not None])
        if len(ok) < 3:
            continue
        q = np.percentile(ok, [10, 50, 90], axis=0)
        print(f"{tru:12s} n={len(v):4d} " + "  ".join(f"{n} {q[1, i]:.2f} [{q[0, i]:.2f},{q[2, i]:.2f}]"
                                                  for i, n in enumerate(names)))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("set")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--shard", default="0/1")
    c = sub.add_parser("accept")
    c.add_argument("set")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--shard", default="0/1")
    sc = sub.add_parser("score")
    sc.add_argument("files", nargs="+")
    t = sub.add_parser("study")
    t.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"dump": dump_cmd, "accept": accept_cmd, "score": lambda a: score_cmd(a.files),
     "study": lambda a: study_cmd(a.files)}[a.cmd](a)


if __name__ == "__main__":
    main()
