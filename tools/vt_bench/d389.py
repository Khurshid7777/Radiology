"""D389: "rule out VT" at a borderline QRS (110-119 ms) — the current core, numbers per record / window.

    python tools/vt_bench/d389.py rows SET --out <file.jsonl> [--shard k/n]
    SET: vt_tune / vt_accept (D264 split of tools/vt_bench windows), holter_even / holter_odd (SDDB + ltdb, D379),
         ptb_even / ptb_odd (PTB-XL rhythm bench by ecg_id), fresh (ptbxl_fresh + fresh2, all), slowvt (Chapman, D312)
    python tools/vt_bench/d389.py score <rows.jsonl> [...]
    python tools/vt_bench/d389.py accept SET --out <file.jsonl> [--shard k/n]   (flag AF_BORDERLINE_NOTE off / on)
    python tools/vt_bench/d389.py ascore <rows.jsonl> [...]

Per row: truth, codes, alerts, HR, QRS, rhythm_regular, the D252 P gates (conducted P, P in diastole). No signal.
The score counts where a borderline-QRS note WOULD appear (variants A: AF / possible AF, B: tachycardia with no sinus P,
C: regular "SVT" >= 140) — the core is not changed here.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "vt_bench"))
AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}
VT = {"ventricular_tachycardia", "wide_complex_tachycardia", "wide_qrs_tachycardia", "ventricular_fibrillation"}
BBB = {"CLBBB", "CRBBB", "IVCD", "ILBBB", "IRBBB", "WPW"}


def _mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def items(name: str):
    from cardiolens.layer1_ingestion import load_wfdb

    if name in ("vt_tune", "vt_accept"):
        vb = _mod("vb_run", "tools/vt_bench/run.py")
        for db, d in vb.DBS.items():
            for p in sorted((ROOT / d).glob("*.hea")):
                path = str(p)[:-4]
                if vb.split({"db": db, "rec": p.stem}) != name[3:]:
                    continue
                wins, fs = vb.windows(path)
                for kind, s0, tr in wins:
                    yield (f"{db}/{p.stem}/{s0}", {"kind": kind, **tr},
                           lambda path=path, s0=s0, fs=fs: vb.load(path, s0, int(vb.WIN_S * fs)))
    elif name in ("holter_even", "holter_odd"):
        vb = _mod("vb_run", "tools/vt_bench/run.py")
        want = 0 if name.endswith("even") else 1
        for db, d in {"sddb": "data/sddb", "ltdb": "data/ltdb"}.items():
            for p in sorted((ROOT / d).glob("*.dat")):
                if int(re.sub(r"\D", "", p.stem)) % 2 != want:
                    continue
                path = str(p)[:-4]
                try:
                    wins, fs = vb.windows(path)
                except Exception as ex:
                    print(f"skip {path}: {ex}", file=sys.stderr)
                    continue
                for kind, s0, tr in wins:
                    yield (f"{db}/{p.stem}/{s0}", {"kind": kind, **tr},
                           lambda path=path, s0=s0, fs=fs: vb.load(path, s0, int(vb.WIN_S * fs)))
    elif name in ("ptb_even", "ptb_odd", "fresh"):
        dirs = ["data/ptbxl_fresh", "data/ptbxl_fresh2"] if name == "fresh" else ["data/ptbxl_rhythm"]
        for d in dirs:
            for r in json.loads((ROOT / d / "manifest.json").read_text())["records"]:
                if name != "fresh" and r["ecg_id"] % 2 != (0 if name == "ptb_even" else 1):
                    continue
                yield str(r["ecg_id"]), {"labels": r["labels"]}, lambda p=ROOT / d / r["filename_hr"]: load_wfdb(str(p))
    elif name == "slowvt":
        for r in json.loads((ROOT / "data/slowvt_bench/manifest.json").read_text())["records"]:
            def load(r=r):
                sig = load_wfdb(str(ROOT / "data/slowvt_bench" / r["folder"] / r["name"]))
                sig.patient.age_years = r.get("age")
                return sig
            yield r["name"], {"labels": r["labels"]}, load
    else:
        raise SystemExit(f"unknown set {name}")


def rows_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    from cardiolens.config import norms_for_patient
    from cardiolens.layer4_findings.rules import _conducted_p, _p_in_diastole
    from cardiolens.pipeline import run_pipeline

    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for j, (rid, info, load) in enumerate(items(a.set)):
            if j % n != k:
                continue
            row = {"set": a.set, "id": rid, **info}
            try:
                sig = load()
                res = run_pipeline(sig, mode="A")
                m, s = res.measurements, res.signal
                norms = norms_for_patient(s.patient.age_years, s.patient.age_days)
                row.update(codes=sorted(res.findings.codes()), alerts=sorted({x.code for x in res.safety.alerts}),
                           hr=m.heart_rate_bpm, qrs=m.intervals.qrs_ms, regular=m.rhythm_regular,
                           ped=norms.get("age_group") == "pediatric", cp=_conducted_p(m, norms),
                           pd=_p_in_diastole(s, m))
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def variant(r: dict) -> str | None:
    """Which candidate note would fire (None = none)."""
    c, hr, q = set(r["codes"]), r.get("hr"), r.get("qrs")
    if r.get("ped") or hr is None or q is None or hr < 100 or not 110 <= q < 120 or c & VT:
        return None
    if c & AF:
        return "A"
    if "sinus_tachycardia" in c and not r["cp"] and not r["pd"]:
        return "B"
    if "supraventricular_tachycardia" in c:
        return "C"
    return None


def group(r: dict) -> str:
    if "kind" in r:
        g = "win " + r["kind"]
        if r["kind"] == "vt_run" and r.get("run", 0) >= 4 and (r.get("run_rate") or 0) >= 100:
            g = "win NSVT>=4 >=100"
        return g
    lab = set(r["labels"])
    if "AIVR" in lab or "ST_BBB" in lab or "SR_BBB" in lab:
        return "slowvt " + next(iter(lab))
    if lab & {"AFIB", "AFLT"}:
        return "PTB AF" + (" +BBB" if lab & BBB else "")
    if "STACH" in lab:
        return "PTB STACH" + (" +BBB" if lab & BBB else "")
    if "NORM" in lab:
        return "PTB NORM"
    return "PTB other"


def score_cmd(files: list[str]) -> None:
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    print(f"rows {len(rows)}, errors {len(rows) - len(ok)}")
    gs: dict = {}
    for r in ok:
        gs.setdefault(group(r), []).append(r)
    for name, g in sorted(gs.items()):
        vt = sum(bool(set(r["codes"]) & VT) for r in g)
        band = sum(1 for r in g if (r.get("hr") or 0) >= 100 and r.get("qrs") is not None and 110 <= r["qrs"] < 120)
        v = [variant(r) for r in g]
        print(f"{name:24s} n={len(g):5d}  VT family {vt:4d}  HR>=100 & QRS 110-119 {band:4d}  "
              f"note A {v.count('A'):3d}  B {v.count('B'):3d}  C {v.count('C'):3d}")
    for r in ok:
        if variant(r) and "kind" in r and r["kind"] != "control":
            print("  ", r["set"], r["id"], r["kind"], variant(r), r.get("hr"), r.get("qrs"), r["codes"])


def accept_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    import cardiolens.pipeline as P

    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for j, (rid, info, load) in enumerate(items(a.set)):
            if j % n != k:
                continue
            row = {"set": a.set, "id": rid, **info}
            try:
                sig = load()
                for flag in (False, True):
                    P.AF_BORDERLINE_NOTE = flag
                    res = P.run_pipeline(sig, mode="A")
                    row["codes_on" if flag else "codes_off"] = sorted(res.findings.codes())
                    row["alerts_on" if flag else "alerts_off"] = sorted({x.code for x in res.safety.alerts})
                row.update(hr=res.measurements.heart_rate_bpm, qrs=res.measurements.intervals.qrs_ms)
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def ascore_cmd(files: list[str]) -> None:
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    print(f"rows {len(rows)}, errors {len(rows) - len(ok)}; codes changed "
          f"{sum(r['codes_on'] != r['codes_off'] for r in ok)}, alerts changed "
          f"{sum(r['alerts_on'] != r['alerts_off'] for r in ok)}")
    gs: dict = {}
    for r in ok:
        gs.setdefault(group(r), []).append(r)
    for name, g in sorted(gs.items()):
        def c(key, s, g=g):
            return sum(bool(set(r[key]) & s) for r in g)
        af_only = [sum(bool(set(r[k]) & AF) and not set(r[k]) & VT for r in g) for k in ("codes_off", "codes_on")]
        new = sum("wide_qrs_tachycardia" in r["codes_on"] and "wide_qrs_tachycardia" not in r["codes_off"] for r in g)
        print(f"{name:24s} n={len(g):5d}  VT family {c('codes_off', VT):4d} -> {c('codes_on', VT):4d}  "
              f"AF w/o VT {af_only[0]:4d} -> {af_only[1]:4d}  named AF {c('codes_off', AF):4d}  new notes {new:3d}")
    for r in ok:
        if r["codes_on"] != r["codes_off"] and "kind" in r:
            print("  ", r["set"], r["id"], r["kind"], r.get("hr"), r.get("qrs"))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("set")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--shard", default="0/1")
    r2 = sub.add_parser("accept")
    r2.add_argument("set")
    r2.add_argument("--out", type=Path, required=True)
    r2.add_argument("--shard", default="0/1")
    for nm in ("score", "ascore"):
        s = sub.add_parser(nm)
        s.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"rows": rows_cmd, "accept": accept_cmd}[a.cmd](a) if a.cmd in ("rows", "accept") else \
        (score_cmd if a.cmd == "score" else ascore_cmd)(a.files)


if __name__ == "__main__":
    main()
