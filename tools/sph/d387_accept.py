"""D387 acceptance: each item run with the narrow-PVC skip off and on (one run, nothing tuned).

    python tools/sph/d387_accept.py rows SET --out <file.jsonl> [--shard k/n]
    SET: sph_odd / sph_even (SPH ECG ids with codes 30 / 60), ptb (PTB-XL rhythm bench), ptb388 (D388 fresh PVC), vt (tools/vt_bench windows,
    all bases), big (D373 bigeminy windows, INCART / MIT-BIH / SVDB, all ids)
    python tools/sph/d387_accept.py score <rows.jsonl> [...]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "sph"))
sys.path.insert(0, str(ROOT / "tools" / "vt_bench"))
V = {"ventricular_ectopy", "ventricular_bigeminy", "ventricular_trigeminy"}


def _mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def items(name: str):
    from cardiolens.layer1_ingestion import load_wfdb

    if name in ("sph_odd", "sph_even"):
        from d386 import group
        from sph_load import load_sph
        meta = {r["ECG_ID"]: r["AHA_Code"].split(";") for r in csv.DictReader((ROOT / "data/sph/metadata.csv").open())}
        for i in sorted(meta):
            if {x.split("+")[0] for x in meta[i]} & {"30", "60"} and int(i[1:]) % 2 == (1 if name == "sph_odd" else 0):
                f = ROOT / "data/sph/npy" / f"{i}.npy"
                if f.exists():
                    yield i, {"labels": meta[i], "group": group(meta[i])}, lambda f=f: load_sph(f)
    elif name in ("ptb", "ptb388"):
        d = ROOT / ("data/ptbxl_rhythm" if name == "ptb" else "data/ptbxl_d388")
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            yield str(r["ecg_id"]), {"labels": r["labels"]}, lambda p=d / r["filename_hr"]: load_wfdb(str(p))
    elif name in ("vt", "big"):
        mod = _mod("vb_run", "tools/vt_bench/run.py") if name == "vt" else _mod("bb_run", "tools/bigeminy_bench/run.py")
        for db, d in mod.DBS.items():
            for p in sorted((ROOT / d).glob("*.hea")):
                path = str(p)[:-4]
                try:
                    wins, fs = mod.windows(path)
                except Exception as ex:
                    print(f"skip {path}: {ex}", file=sys.stderr)
                    continue
                for kind, s0, tr in wins:
                    yield (f"{db}/{p.stem}/{s0}", {"kind": kind, **(tr if isinstance(tr, dict) else {})},
                           lambda path=path, s0=s0, fs=fs, m=mod: m.load(path, s0, int(m.WIN_S * fs)))
    else:
        raise SystemExit(f"unknown set {name}")


def rows_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    import cardiolens.arrhythmia.beats as B
    from cardiolens.pipeline import run_pipeline

    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for j, (rid, info, load) in enumerate(items(a.set)):
            if j % n != k:
                continue
            row = {"id": rid, **info}
            try:
                sig = load()
                out = {}
                for flag in (False, True):
                    B.PVC_NARROW_SKIP = flag
                    res = run_pipeline(sig, mode="A")
                    out[flag] = (sorted(res.findings.codes()), sorted({x.code for x in res.safety.alerts}))
                row.update(codes_off=out[False][0], codes_on=out[True][0], alerts_off=out[False][1], alerts_on=out[True][1])
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def score_cmd(files: list[str]) -> None:
    vb = _mod("vb_run", "tools/vt_bench/run.py")
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    print(f"rows {len(rows)}, errors {len(rows) - len(ok)}; codes changed {sum(r['codes_on'] != r['codes_off'] for r in ok)}, "
          f"alerts changed {sum(r['alerts_on'] != r['alerts_off'] for r in ok)}")

    def cnt(g, key, s):
        return sum(bool(s & set(r[key])) for r in g)
    groups = {}
    for r in ok:
        if "group" in r:
            groups.setdefault("SPH " + r["group"], []).append(r)
        elif "kind" in r:
            groups.setdefault("win " + r["kind"], []).append(r)
            if r["kind"] in ("vt_run", "vt_full") and vb.nsvt(r):
                groups.setdefault("win NSVT>=4 >=100", []).append(r)
        else:
            for lab in ("PVC", "NORM", "BIGU", "TRIGU", "PAC", "SVARR", "AFIB"):
                if lab in r["labels"]:
                    groups.setdefault("PTB " + lab, []).append(r)
    for name, g in sorted(groups.items()):
        print(f"{name:26s} n={len(g):5d}  ventricular {cnt(g, 'codes_off', V):4d} -> {cnt(g, 'codes_on', V):4d}  "
              f"VT family {cnt(g, 'codes_off', vb.VT_CODES):3d} -> {cnt(g, 'codes_on', vb.VT_CODES):3d}  "
              f"v-bigeminy {cnt(g, 'codes_off', {'ventricular_bigeminy'}):3d} -> {cnt(g, 'codes_on', {'ventricular_bigeminy'}):3d}  "
              f"alerts {sum(bool(r['alerts_off']) for r in g):3d} -> {sum(bool(r['alerts_on']) for r in g):3d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("set")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--shard", default="0/1")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    a = ap.parse_args()
    rows_cmd(a) if a.cmd == "rows" else score_cmd(a.files)


if __name__ == "__main__":
    main()
