"""D367 / D370 / D381: current-core codes + D366 P positions (model C, with and without the P-P grid) per record; numbers and codes only.

    python tools/avb_bench/resid_feats.py avb|af|ptb|ptbnew|mimic --model <c.onnx> --out <file.jsonl> [--shard k/n]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools/p_detector"))
LEADS = ("II", "V1", "III", "aVF")
HW = 30            # ±60 ms at 500 Hz


def p_shape(x, res, p, rp, fs=500):
    """D370: per P of the row — size in the residual channel (lead minus median beat) and shape correlation with the
    record's mean conducted P (PR 0.08–0.45 s, raw lead); plus the conducted P's median size in the raw lead."""
    n = len(x)
    ok = [t for t in p if HW <= t < n - HW]
    cond = [t for t in ok if ((rp > t + 0.08 * fs) & (rp < t + 0.45 * fs)).any()]
    ptp = lambda v, t: float(np.ptp(v[t - HW:t + HW]))
    tmpl = np.mean([x[t - HW:t + HW] for t in cond], 0) if len(cond) >= 3 else None
    out = []
    for t in p:
        if not (HW <= t < n - HW):
            out.append(None)
            continue
        seg = res[t - HW:t + HW]
        c = float(np.corrcoef(seg, tmpl)[0, 1]) if tmpl is not None and np.std(seg) > 0 else None
        out.append([round(ptp(res, t), 3), None if c is None or np.isnan(c) else round(c, 3)])
    return out, (round(float(np.median([ptp(x, t) for t in cond])), 3) if len(cond) >= 3 else None)


def main():
    warnings.filterwarnings("ignore")
    import onnxruntime as ort

    import cnn_resid as C
    from cardiolens.layer1_ingestion import load_wfdb
    from cardiolens.pipeline import run_pipeline
    from cnn import prep_signal
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["avb", "af", "ptb", "ptbnew", "mimic"])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--parity", default="even", choices=["even", "odd"])   # af only: even = tuning (D367), odd = acceptance (D368)
    a = ap.parse_args()
    k, n = (int(v) for v in a.shard.split("/"))
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(a.model), o, providers=["CPUExecutionProvider"])
    if a.which in ("avb", "af"):
        base = ROOT / ("data/avb_bench" if a.which == "avb" else "data/af_bench")
        recs = json.loads((base / "manifest.json").read_text())["records"]
        if a.which == "af":
            want = 0 if a.parity == "even" else 1
            recs = [r for r in recs if int("".join(c for c in r["name"] if c.isdigit())) % 2 == want]
        items = [(str(base / r["folder"] / r["name"]), r["name"], r["labels"], r.get("age")) for r in recs]
    elif a.which == "mimic":       # D381: even subject_id only, machine labels (tuning)
        base = ROOT / "data/mimic-iv-ecg/d381"
        recs = json.loads((base / "manifest.json").read_text())["records"]
        items = [(str(base / r["path"]), r["id"], [r["set"]], None) for r in recs]
    else:
        base = ROOT / ("data/ptbxl_rhythm" if a.which == "ptb" else "data/ptbxl_d370")
        recs = json.loads((base / "manifest.json").read_text())["records"]
        items = [(str(base / r["filename_hr"]), r["ecg_id"], r["labels"], r.get("age")) for r in recs]
    with a.out.open("w") as fh:
        for path, ident, labels, age in items[k::n]:
            row = {"id": ident, "labels": labels}
            try:
                sig = load_wfdb(path)
                try:
                    sig.patient.age_years = float(age) if age not in (None, "") else None
                except (TypeError, ValueError):
                    pass
                res = run_pipeline(sig, mode="A")
                m, s = res.measurements, res.signal
                fs = float(s.sampling_rate_hz)
                rp = np.asarray(m.r_peaks_samples or [], int)
                sc = C.FS / fs
                rp5 = (rp * sc).astype(int)
                row.update(codes=sorted(res.findings.codes()), alerts=sorted({x.code for x in res.safety.alerts}),
                           hr=m.heart_rate_bpm, qrs=m.intervals.qrs_ms, pr=m.intervals.pr_ms, qt=m.intervals.qt_ms, rp=rp5.tolist())
                for ln in LEADS:
                    if ln not in s.lead_names:
                        continue
                    x = prep_signal(np.asarray(s.lead(ln), float), fs)
                    xx = C.two(x, rp5)
                    raw = C.peaks_from_prob(C.predict(sess, xx), x, 0.5)
                    grid = C.grid_gate(raw, 0.7) if len(raw) >= 3 else raw
                    shape, cond_amp = p_shape(x, xx[1], np.asarray(grid, int), rp5)
                    row[ln] = {"p": raw.tolist(), "grid": np.asarray(grid).tolist(), "shape": shape, "cond_amp": cond_amp}
            except Exception as ex:
                row["error"] = str(ex)[:80]
            fh.write(json.dumps(row) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
