"""D386: the current core on SPH records with premature beats (codes 30 / 60), EVEN ECG ids only (odd = acceptance).

    python tools/sph/d386.py rows --out <file.jsonl> [--shard k/n] [--parity even|odd]
    python tools/sph/d386.py score <rows.jsonl> [...]

Per record: the doctor's codes, the core's codes, HR, the beats the PVC rule called PVC and their D376 features
(QRS width against the main beat, QRS correlation, P-segment likeness, prematurity). Numbers and codes only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "sph"))
sys.path.insert(0, str(ROOT / "tools" / "bigeminy_bench"))
sys.path.insert(0, str(ROOT / "tools" / "vt_bench"))
AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}


def group(codes: list[str]) -> str:
    s = set(codes)
    base = {c.split("+")[0] for c in s}
    if base & {"50", "51"}:
        return "af_flutter"
    if "30+341" in s:
        return "atrial_bigeminy"
    if "60+341" in s:
        return "ventricular_bigeminy"
    if "60+342" in s:
        return "ventricular_trigeminy"
    if "30" in base and "60" not in base:
        return "apc"
    if "60" in base and "30" not in base:
        return "pvc"
    return "both"


def rows_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    from d376 import features
    from sph_load import load_sph

    import cardiolens.arrhythmia.beats as B
    import cardiolens.pipeline as P
    B.PVC_NARROW_SKIP = not a.narrow_off
    meta = {r["ECG_ID"]: r["AHA_Code"].split(";") for r in csv.DictReader((ROOT / "data/sph/metadata.csv").open())}
    want = 0 if a.parity == "even" else 1
    ids = sorted(i for i, c in meta.items() if {x.split("+")[0] for x in c} & {"30", "60"}
                 and int(i[1:]) % 2 == want and (ROOT / "data/sph/npy" / f"{i}.npy").exists())
    seen: dict = {}
    real = P.detect_pvc_beats

    def spy(sig, rp, fs, *rest):
        seen["sig"], seen["rp"], seen["pvc"] = sig, list(rp), real(sig, rp, fs, *rest)
        return seen["pvc"]
    P.detect_pvc_beats = spy
    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for i in ids[k::n]:
            row = {"id": i, "labels": meta[i], "group": group(meta[i])}
            try:
                seen.clear()
                res = P.run_pipeline(load_sph(ROOT / "data/sph/npy" / f"{i}.npy"), mode="A")
                row.update(codes=sorted(res.findings.codes()), alerts=sorted({x.code for x in res.safety.alerts}),
                           hr=res.measurements.heart_rate_bpm, n_r=len(res.measurements.r_peaks_samples or []))
                if seen.get("pvc"):
                    sig, rp = seen["sig"], np.asarray(seen["rp"])
                    rr = np.diff(rp).astype(float)
                    ref = float(np.percentile(rr, 75)) if rr.size else 1.0
                    f = features(sig, rp, sig.sampling_rate_hz, ref)
                    row["pvc_beats"] = [{k2: round(float(v), 3) for k2, v in f[j].items()} for j in seen["pvc"] if j in f]
                row["n_pvc"] = len(seen.get("pvc") or [])
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def score_cmd(files: list[str]) -> None:
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    print(f"records {len(rows)}, errors {len(rows) - len(ok)}")
    names = {"atrial_bigeminy": "atrial_bigeminy", "ventricular_bigeminy": "ventricular_bigeminy",
             "atrial_trigeminy": "atrial_trigeminy", "ventricular_trigeminy": "ventricular_trigeminy",
             "SVE": "supraventricular_ectopy", "VE": "ventricular_ectopy"}
    for g in ("atrial_bigeminy", "ventricular_bigeminy", "ventricular_trigeminy", "apc", "pvc", "both", "af_flutter"):
        gr = [r for r in ok if r["group"] == g]
        if not gr:
            continue
        parts = "  ".join(f"{k} {sum(v in r['codes'] for r in gr) / len(gr):.2f}" for k, v in names.items())
        af = sum(bool(AF & set(r["codes"])) for r in gr) / len(gr)
        print(f"{g:22s} n={len(gr):4d}  {parts}  AF {af:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--parity", choices=("even", "odd"), default="even")
    r.add_argument("--narrow-off", action="store_true", help="D387 off (the core before D387)")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    a = ap.parse_args()
    rows_cmd(a) if a.cmd == "rows" else score_cmd(a.files)


if __name__ == "__main__":
    main()
