"""D375 measurement: why AF stays named beside sparse PVCs (D373 class pvc_other) — the numbers the existing withdrawals
look at (D106 RR CV without the PVC intervals, D361 conducted-P share / PR IQR / shape, f-wave index, atrial rate).

    python tools/bigeminy_bench/d375.py k n OUT_DIR [--split even|odd]

Windows: D373's beat-label windows (INCART / MIT-BIH / SVDB) of classes pvc_other, sinus and af. Numbers and codes only;
rows stay in the scratchpad. The core is not changed.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "bigeminy_bench"))
from d374 import items  # noqa: E402

AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}


def main() -> None:
    warnings.filterwarnings("ignore")
    import cardiolens.layer3_measure.atrial_map as A
    import cardiolens.pipeline as P

    ap = argparse.ArgumentParser()
    ap.add_argument("set", nargs="?", default="windows", help="windows | ptb | fresh | fresh2 | af_bench | af_bench2")
    ap.add_argument("k", type=int)
    ap.add_argument("n", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", choices=("even", "odd"), default="even")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"d375_{a.set}_{a.split}_{a.k}of{a.n}.jsonl"
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    seen: dict = {}
    real_cv, real_cp, real_pvc = P._rr_cv_without, A.conducted_p, P.detect_pvc_beats

    def cv(*x, **k):
        seen["cv_left"] = real_cv(*x, **k)
        return seen["cv_left"]

    def cp(*x, **k):
        seen["p"] = real_cp(*x, **k)
        return seen["p"]

    def pvc(*x, **k):
        seen["pvc"] = real_pvc(*x, **k)
        return seen["pvc"]
    P._rr_cv_without, A.conducted_p, P.detect_pvc_beats = cv, cp, pvc
    with out.open("a") as fh:
        for i, (rid, labels, load) in enumerate(items(a.set, 0 if a.split == "even" else 1)):
            if i % a.n != a.k or rid in done or (a.set == "windows" and labels[0] not in ("pvc_other", "sinus", "af")):
                continue
            row = {"id": rid, "kind": labels[0] if a.set == "windows" else a.set, "labels": labels}
            try:
                seen.clear()
                res = P.run_pipeline(load(), mode="A")
                m = res.measurements
                p = seen.get("p") or {}
                row.update(codes=sorted(res.findings.codes()), n_beats=len(m.r_peaks_samples or []),
                           n_pvc=len(seen.get("pvc") or []), cv_left=seen.get("cv_left"),
                           rr_cv=m.rr_cv, rr_mad_cv=m.rr_mad_cv, fwave=m.fwave_index,
                           atrial_rate=m.atrial_rate_bpm,
                           p_share=p.get("share"), pr_iqr=p.get("pr_iqr_s"), shape_ii=p.get("shape_ii"),
                           shape_v1=p.get("shape_v1"),
                           withdrawn=[t for t in ("D106", "D358", "D374") if any(t in x and "withdrawn" in x
                                                                                  for x in res.audit_log)])
            except Exception as ex:  # a window that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
