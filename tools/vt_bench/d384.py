"""D384 measurement: where the R detector loses beats in windows with ventricular runs — per annotated beat (V or N),
whether it is in the detector's list (A: neurokit + edge beats), after the non-QRS gate (B), after the multi-lead recovery
(C, and whether recovery had it as a candidate but refused the whole set because the R-R grew less regular), and finally.

    python tools/vt_bench/d384.py rows --out <file.jsonl> [--shard k/n]
    python tools/vt_bench/d384.py score <rows.jsonl> [...]

Tuning windows only: Holter even records (SDDB / ltdb, D379) and the D264 tuning part (MIT-BIH, even INCART);
classes vt_run / vt_full / control. Numbers and codes only; rows stay in the scratchpad.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "vt_bench"))
import run as vb

TOL_S = 0.10


def records():
    for db, d in (("sddb", "data/sddb"), ("ltdb", "data/ltdb")):
        for p in sorted((ROOT / d).glob("*.dat")):
            if int(re.sub(r"\D", "", p.stem)) % 2 == 0:
                yield db, str(p)[:-4]
    for p in sorted((ROOT / "data/mitdb").glob("*.hea")):
        yield "mitdb", str(p)[:-4]
    for p in sorted((ROOT / "data/incartdb").glob("*.hea")):
        if int(re.sub(r"\D", "", p.stem)) % 2 == 0:
            yield "incartdb", str(p)[:-4]


def rows_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    import importlib

    import wfdb

    M = importlib.import_module("cardiolens.layer3_measure.measure")
    from cardiolens.pipeline import run_pipeline

    seen: dict = {}
    real_edge, real_rej, real_rec = M._edge_beats, M._reject_non_qrs_detections, M._recover_missed_qrs

    def edge(*x, **k):
        seen["A"] = np.asarray(real_edge(*x, **k))
        return seen["A"]

    def rej(*x, **k):
        seen["B"] = np.asarray(real_rej(*x, **k))
        return seen["B"]

    def rec(signal, rpeaks, fs, notes=None):
        out = real_rec(signal, rpeaks, fs, notes)
        seen["C"] = np.asarray(out[0])
        # candidates the recovery saw (same test as the core), kept even when it refused them
        from scipy.signal import find_peaks
        env = M.spatial_velocity(signal, fs)
        w = int(M.RECOVER_REF_HALF_S * fs)
        if len(rpeaks) >= 2:
            ref = float(np.median([env[max(0, int(r) - w):int(r) + w].max() for r in rpeaks]))
            cand, _ = find_peaks(env, height=M.RECOVER_ENV_FRACTION * ref, distance=max(1, int(0.25 * fs)))
            seen["cand"] = np.asarray([c for c in cand if np.min(np.abs(rpeaks - c)) > M.RECOVER_MIN_GAP_S * fs])
            seen["floor"] = float(M.envelope_floor(env, rpeaks) / ref) if ref > 0 else None
        return out
    M._edge_beats, M._reject_non_qrs_detections, M._recover_missed_qrs = edge, rej, rec
    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for j, (db, path) in enumerate(records()):
            if j % n != k:
                continue
            try:
                wins, fs0 = vb.windows(path)
                ann = wfdb.rdann(path, "atr")
            except Exception as ex:
                print(f"skip {path}: {ex}", file=sys.stderr)
                continue
            beats = [(int(s), y) for s, y in zip(ann.sample, ann.symbol, strict=True) if y in vb.BEATS]
            for kind, s0, tr in wins:
                if kind not in ("vt_run", "vt_full", "control"):
                    continue
                row = {"db": db, "rec": Path(path).name, "s0": s0, "kind": kind, **tr}
                try:
                    seen.clear()
                    w = int(vb.WIN_S * fs0)
                    res = run_pipeline(vb.load(path, s0, w), mode="A")
                    fs = float(res.signal.sampling_rate_hz)
                    fin = np.asarray(res.measurements.r_peaks_samples or [], float)
                    stages = {s: np.asarray(seen.get(s, []), float) for s in ("A", "B", "C")}
                    stages["F"] = fin
                    cand = np.asarray(seen.get("cand", []), float)
                    tol = TOL_S * fs
                    per = []
                    for s, y in beats:
                        if not (s0 <= s < s0 + w):
                            continue
                        t = (s - s0) * fs / fs0
                        if t < 0.15 * fs or t > (vb.WIN_S - 0.15) * fs:
                            continue                     # edge beats: not judged
                        hit = {st: bool(v.size and np.min(np.abs(v - t)) <= tol) for st, v in stages.items()}
                        hit["cand"] = bool(cand.size and np.min(np.abs(cand - t)) <= tol)
                        per.append([y, *[int(hit[x]) for x in ("A", "B", "C", "F", "cand")]])
                    row.update(codes=sorted(res.findings.codes()), hr=res.measurements.heart_rate_bpm,
                               qrs=res.measurements.intervals.qrs_ms, floor=seen.get("floor"),
                               n_extra=int(sum(1 for r in fin if not any(abs(r - (s - s0) * fs / fs0) <= tol
                                                                          for s, _ in beats))),
                               beats=per)
                except Exception as ex:  # a window that fails is counted, not fatal
                    row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
                fh.write(json.dumps(row) + "\n")
                fh.flush()


def score_cmd(files: list[str]) -> None:
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    print(f"windows {len(rows)}, errors {len(rows) - len(ok)}")
    for kind in ("vt_run", "vt_full", "control"):
        g = [r for r in ok if r["kind"] == kind]
        for y in ("V", "N"):
            b = [x for r in g for x in r["beats"] if (x[0] == "V") == (y == "V")]
            if not b:
                continue
            a = np.array([x[1:] for x in b])
            miss = a[:, 3] == 0
            print(f"{kind:8s} {y}: n={len(b):5d}  found A {a[:, 0].mean():.3f}  B {a[:, 1].mean():.3f}  C {a[:, 2].mean():.3f}"
                  f"  final {a[:, 3].mean():.3f};  of missed {miss.sum()}: dropped by gate B {int(((a[:, 0] == 1) & (a[:, 1] == 0))[miss].sum())},"
                  f" never detected {int((a[:, 0] == 0)[miss].sum())}, recovery candidate refused {int((a[:, 4] == 1)[miss].sum())}")
        print(f"{kind:8s} extra (not annotated) R per window: {np.mean([r['n_extra'] for r in g]):.2f}" if g else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--shard", default="0/1")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    a = ap.parse_args()
    rows_cmd(a) if a.cmd == "rows" else score_cmd(a.files)


if __name__ == "__main__":
    main()
