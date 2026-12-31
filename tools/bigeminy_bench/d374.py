"""D374: AF withdrawn beside a regular ventricular bigeminy — tuning (even) and acceptance (odd) runs.

    python tools/bigeminy_bench/d374.py SET k n OUT_DIR [--split even|odd] [--cyc C --cpl C]

SET: windows (D373 beat-label windows of INCART / MIT-BIH / SVDB), ptb (PTB-XL rhythm bench BIGU / TRIGU / AFIB+PVC),
fresh, fresh2 (PTB-XL, AFIB-labelled), af_bench, af_bench2 (Chapman, all groups). Each row: codes with the rule off,
the bigeminy cycles (pairs, cycle CV, coupling CV) and — when the rule could act (bigeminy and AF named) — codes with it
on at the given thresholds. Codes and numbers only; rows stay in the scratchpad.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "bigeminy_bench"))
AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}


def num(s: str) -> int:
    return int(re.sub(r"\D", "", str(s)) or 0)


def items(name: str, parity: int):
    if name == "windows":
        import importlib.util

        spec = importlib.util.spec_from_file_location("bb", ROOT / "tools/bigeminy_bench/run.py")
        bb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bb)
        for db, d in bb.DBS.items():
            for p in sorted((ROOT / d).glob("*.hea")):
                if bb.rec_no(p.stem) % 2 != parity:
                    continue
                wins, fs = bb.windows(str(p)[:-4])
                for kind, s0, _ in wins:
                    yield (f"{db}/{p.stem}/{s0}", [kind],
                           lambda path=str(p)[:-4], s0=s0, fs=fs: bb.load(path, s0, int(bb.WIN_S * fs)))
        return
    from cardiolens.layer1_ingestion import load_wfdb

    def ld(path, age):
        def f():
            sig = load_wfdb(str(path))
            try:
                sig.patient.age_years = float(age) if age not in (None, "") else None
            except (TypeError, ValueError):
                pass
            return sig
        return f
    if name in ("ptb", "fresh", "fresh2"):
        d = {"ptb": "ptbxl_rhythm", "fresh": "ptbxl_fresh", "fresh2": "ptbxl_fresh2"}[name]
        for r in json.loads((ROOT / "data" / d / "manifest.json").read_text())["records"]:
            lab = set(r["labels"])
            keep = (lab & {"BIGU", "TRIGU"} or {"AFIB", "PVC"} <= lab) if name == "ptb" else "AFIB" in lab
            if keep and int(r["ecg_id"]) % 2 == parity:
                yield str(r["ecg_id"]), r["labels"], ld(ROOT / "data" / d / r["filename_hr"], r.get("age"))
    elif name in ("af_bench", "af_bench2"):
        for r in json.loads((ROOT / "data" / name / "manifest.json").read_text())["records"]:
            if num(r["name"]) % 2 == parity:
                yield r["name"], r["labels"], ld(ROOT / "data" / name / r["folder"] / r["name"], r.get("age"))
    else:
        raise SystemExit(f"unknown set {name}")


def main() -> None:
    warnings.filterwarnings("ignore")
    import cardiolens.pipeline as P

    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("k", type=int)
    ap.add_argument("n", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", choices=("even", "odd"), default="even")
    ap.add_argument("--cyc", type=float)
    ap.add_argument("--cpl", type=float)
    ap.add_argument("--only", type=Path, help="earlier rows dir: run only ids where bigeminy and AF were named")
    ap.add_argument("--offer", action="store_true", help="the AF second path may offer a withdrawn AF back")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"{a.set}_{a.split}_{a.k}of{a.n}.jsonl"
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    seen: dict = {}
    real = P.bigeminy_cycles

    def spy(*x, **kw):
        seen["c"] = real(*x, **kw)
        return seen["c"]
    P.bigeminy_cycles = spy
    P.AF_BIG_BLOCK_SECOND = not a.offer
    only = None
    if a.only:
        only = {json.loads(line)["id"] for f in a.only.glob(f"{a.set}_{a.split}_*.jsonl") for line in f.open()
                if "ventricular_bigeminy" in json.loads(line).get("codes_off", [])
                and AF & set(json.loads(line).get("codes_off", []))}
    with out.open("a") as fh:
        for i, (rid, labels, load) in enumerate(items(a.set, 0 if a.split == "even" else 1)):
            if i % a.n != a.k or rid in done or (only is not None and rid not in only):
                continue
            row = {"id": rid, "labels": labels}
            try:
                sig = load()
                seen.clear()
                P.AF_BIGEMINY_WITHDRAW = False
                off = P.run_pipeline(sig, mode="A")
                row.update(codes_off=sorted(off.findings.codes()), cycles=seen.get("c"))
                if a.cyc is not None and "ventricular_bigeminy" in row["codes_off"] and AF & set(row["codes_off"]):
                    P.AF_BIGEMINY_WITHDRAW, P.AF_BIG_CYCLE_CV, P.AF_BIG_COUPL_CV = True, a.cyc, a.cpl
                    on = P.run_pipeline(sig, mode="A")
                    row.update(codes_on=sorted(on.findings.codes()), d374=any("D374" in x for x in on.audit_log))
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
