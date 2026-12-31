"""D376 measurement: beats the 12-lead PVC rule calls PVC, against the cardiologists' beat labels (V vs S) — the rule's
own shape correlation and candidate features that could tell a PAC from a PVC.

    python tools/bigeminy_bench/d376.py k n OUT_DIR [--split even|odd]

Windows: every D373 window class (INCART / MIT-BIH / SVDB). For each premature beat that the PVC rule calls PVC, or that
is labelled V or S, a row: truth label, called PVC or not, and features — corr_rule (+-100 ms, the rule's), corr_qrs
(+-50 ms), width ratio (QRS energy width vs the template's), p_corr (the 300-100 ms before R against the template's),
pre / post RR ratios. Numbers only; rows stay in the scratchpad. The core is not changed.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "bigeminy_bench"))
sys.path.insert(0, str(ROOT / "tools" / "vt_bench"))
from run import BEATS, load  # noqa: E402  (vt_bench)

DBS = {"incartdb": "data/incartdb", "mitdb": "data/mitdb", "svdb": "data/svdb"}


def width(x: np.ndarray, fs: float) -> float:
    """QRS width proxy: the span holding the central 80 % of the derivative's energy within +-100 ms."""
    d = np.diff(x) ** 2
    c = np.cumsum(d) / (d.sum() + 1e-12)
    return float((np.searchsorted(c, 0.9) - np.searchsorted(c, 0.1)) / fs)


def corr(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0


def features(sig, rp: np.ndarray, fs: float, ref: float):
    from cardiolens.arrhythmia.beats import _PVC_HALF_S, _PVC_LEADS

    leads = [n for n in _PVC_LEADS if n in sig.lead_names] or list(sig.lead_names[:3])
    h, q, p0, p1 = int(_PVC_HALF_S * fs), int(0.05 * fs), int(0.30 * fs), int(0.10 * fs)
    n_s = sig.signal.shape[1]
    ok = [i for i, r in enumerate(rp) if r - p0 >= 0 and r + h < n_s]
    rr = np.diff(rp).astype(float)
    late = [i for i in ok if i > 0 and rr[i - 1] >= 0.92 * ref] or ok
    tm = {n: np.median([sig.lead(n)[rp[i] - p0:rp[i] + h] for i in late], axis=0) for n in leads}
    out = {}
    for i in ok:
        if i == 0 or i >= len(rp) - 1:
            continue
        seg = {n: sig.lead(n)[rp[i] - p0:rp[i] + h].astype(float) for n in leads}
        c0 = p0                      # R inside the segment
        out[i] = {
            "corr_rule": np.mean([corr(seg[n][c0 - h:c0 + h], tm[n][c0 - h:c0 + h]) for n in leads]),
            "corr_qrs": np.mean([corr(seg[n][c0 - q:c0 + q], tm[n][c0 - q:c0 + q]) for n in leads]),
            "width_ratio": np.median([width(seg[n][c0 - h:c0 + h], fs) / max(width(tm[n][c0 - h:c0 + h], fs), 1e-3)
                                      for n in leads]),
            "p_corr": np.mean([corr(seg[n][:c0 - p1], tm[n][:c0 - p1]) for n in leads]),
            "pre": float(rr[i - 1] / ref), "post": float(rr[i] / np.median(rr)),
        }
    return out


def main() -> None:
    warnings.filterwarnings("ignore")
    import wfdb

    import cardiolens.pipeline as P

    ap = argparse.ArgumentParser()
    ap.add_argument("k", type=int)
    ap.add_argument("n", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", choices=("even", "odd"), default="even")
    a = ap.parse_args()
    import importlib.util

    spec = importlib.util.spec_from_file_location("bb", ROOT / "tools/bigeminy_bench/run.py")
    bb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bb)
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"d376_{a.split}_{a.k}of{a.n}.jsonl"
    seen: dict = {}
    real = P.detect_pvc_beats

    def spy(sig, rp, fs, *rest):
        seen["sig"], seen["rp"], seen["pvc"] = sig, list(rp), real(sig, rp, fs, *rest)
        return seen["pvc"]
    P.detect_pvc_beats = spy
    parity = 0 if a.split == "even" else 1
    paths = [(db, str(p)[:-4]) for db, d in DBS.items() for p in sorted((ROOT / d).glob("*.hea"))
             if bb.rec_no(p.stem) % 2 == parity]
    with out.open("w") as fh:
        for db, path in paths[a.k::a.n]:
            wins, fs0 = bb.windows(path)
            ann = wfdb.rdann(path, "atr")
            beats = [(int(s), y) for s, y in zip(ann.sample, ann.symbol, strict=True) if y in BEATS]
            for kind, s0, _ in wins:
                w = int(bb.WIN_S * fs0)
                try:
                    seen.clear()
                    res = P.run_pipeline(load(path, s0, w), mode="A")
                    if "rp" not in seen:
                        continue
                    sig, rp = seen["sig"], np.asarray(seen["rp"])
                    fs = sig.sampling_rate_hz
                    rr = np.diff(rp).astype(float)
                    ref = float(np.percentile(rr, 75)) if rr.size else 1.0
                    feats = features(sig, rp, fs, ref)
                    truth = {}
                    for s, y in beats:
                        if s0 <= s < s0 + w:
                            t = (s - s0) * fs / fs0
                            j = int(np.argmin(np.abs(rp - t))) if rp.size else -1
                            if j >= 0 and abs(rp[j] - t) <= 0.075 * fs:
                                truth[j] = y
                    codes = sorted(res.findings.codes())
                    for i, f in feats.items():
                        y = truth.get(i, "?")
                        called = i in seen["pvc"]
                        if called or y in ("V", "S", "A", "a", "J"):
                            fh.write(json.dumps({"db": db, "rec": Path(path).name, "s0": s0, "kind": kind, "beat": i,
                                                 "truth": y, "called": called, "codes": codes,
                                                 **{k: round(float(v), 4) for k, v in f.items()}}) + "\n")
                except Exception as ex:  # a window that fails is counted, not fatal
                    fh.write(json.dumps({"db": db, "rec": Path(path).name, "s0": s0, "error": str(ex)[:80]}) + "\n")
                fh.flush()


if __name__ == "__main__":
    main()
