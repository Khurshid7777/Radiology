"""D382 measurement: AF named over an AV block II — the numbers the D361 withdrawal looks at, and the R-R / P pattern.

    python tools/avb_bench/d382.py rows SET --out <file.jsonl> [--shard k/n]
    SET: mimic (D381 sets, even subject_id: avb2 / af / sb / norm), chapman (data/avb_bench 2AVB / 2AVB1 / 3AVB,
    EVEN numbers), sph (data/sph/records, all — acceptance only, run once with the frozen rule).

Per record: codes, alerts, HR, D361 features (share, PR IQR, shapes), f-wave index, atrial rate, R-R list (s), in-place P
times (s, from the D295 detector the core uses). Numbers and codes only; rows stay in the scratchpad.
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


def items(name: str):
    from cardiolens.layer1_ingestion import load_wfdb

    if name == "mimic":
        base = ROOT / "data/mimic-iv-ecg/d381"
        for r in json.loads((base / "manifest.json").read_text())["records"]:
            yield r["id"], [r["set"]], lambda p=str(base / r["path"]): load_wfdb(p)
    elif name == "chapman":
        base = ROOT / "data/avb_bench"
        for r in json.loads((base / "manifest.json").read_text())["records"]:
            if int("".join(c for c in r["name"] if c.isdigit())) % 2 == 0:
                yield r["name"], r["labels"], lambda p=str(base / r["folder"] / r["name"]): load_wfdb(p)
    elif name == "sph":
        from sph_load import load_sph
        codes = {r["ECG_ID"]: r["AHA_Code"] for r in csv.DictReader((ROOT / "data/sph/metadata.csv").open())}
        for f in sorted((ROOT / "data/sph/records").glob("*.h5")):
            yield f.stem, codes[f.stem].replace("+", ";").split(";"), lambda p=f: load_sph(p)
    else:
        raise SystemExit(f"unknown set {name}")


def main() -> None:
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(ROOT / "tools/sph"))
    import cardiolens.layer3_measure.atrial_map as A
    import cardiolens.pipeline as P

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rows"])
    ap.add_argument("set")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    k, n = (int(v) for v in a.shard.split("/"))
    seen: dict = {}
    real_cp, real_ip = A.conducted_p, A._in_place_p

    def cp(*x, **kw):
        seen["cp"] = real_cp(*x, **kw)
        return seen["cp"]

    def ip(*x, **kw):
        seen["p"] = real_ip(*x, **kw)
        return seen["p"]
    A.conducted_p, A._in_place_p = cp, ip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for i, (rid, labels, load) in enumerate(items(a.set)):
            if i % n != k:
                continue
            row = {"id": rid, "labels": labels}
            try:
                seen.clear()
                sig = load()
                res = P.run_pipeline(sig, mode="A")
                m, fs = res.measurements, float(res.signal.sampling_rate_hz)
                rp = np.asarray(m.r_peaks_samples or [], float)
                if "p" not in seen:          # D361 ran only when AF was named; the P times are wanted for every record
                    leads = {ln: res.signal.lead(ln) for ln in A.LEADS if ln in res.signal.lead_names}
                    seen["p"] = real_ip(leads, fs)
                row.update(codes=sorted(res.findings.codes()), alerts=sorted({x.code for x in res.safety.alerts}),
                           hr=m.heart_rate_bpm, qrs=m.intervals.qrs_ms, fwave=m.fwave_index, atrial_rate=m.atrial_rate_bpm,
                           d361=seen.get("cp"), rr=np.round(np.diff(rp) / fs, 3).tolist(),
                           r=np.round(rp / fs, 3).tolist(), p=np.round(np.asarray(seen["p"]) / fs, 3).tolist(),
                           withdrawn=[t for t in ("D106", "D358", "D374") if any(t in x and "withdrawn" in x
                                                                                  for x in res.audit_log)])
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
