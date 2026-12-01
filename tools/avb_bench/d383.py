"""D383 acceptance: every record run with the slow-AF note off and on (one run, nothing tuned).

    python tools/avb_bench/d383.py rows sph|chapman_odd --out <file.jsonl> [--shard k/n]
    python tools/avb_bench/d383.py score <rows.jsonl> [...]

Rows: labels, codes / alerts with D383 off and on, whether the final AF text carries the D305 note (off / on), HR.
The note is read from the final text, so D305's own notes count too (review of D383). Numbers and codes only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools/sph"))
AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}


def items(name: str):
    from cardiolens.layer1_ingestion import load_wfdb

    if name == "sph":
        from sph_load import load_sph
        codes = {r["ECG_ID"]: r["AHA_Code"] for r in csv.DictReader((ROOT / "data/sph/metadata.csv").open())}
        for f in sorted((ROOT / "data/sph/npy").glob("*.npy")):
            yield f.stem, codes[f.stem].replace("+", ";").split(";"), lambda p=f: load_sph(p)
    elif name == "chapman_odd":
        base = ROOT / "data/avb_bench"
        for r in json.loads((base / "manifest.json").read_text())["records"]:
            if int("".join(c for c in r["name"] if c.isdigit())) % 2 == 1 and set(r["labels"]) & {"2AVB", "2AVB1", "2AVB2"}:
                yield r["name"], r["labels"], lambda p=str(base / r["folder"] / r["name"]): load_wfdb(p)
    else:
        raise SystemExit(f"unknown set {name}")


def rows_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    import cardiolens.pipeline as P
    from cardiolens.layer4_findings.rules import _AF_SLOW_RU

    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for i, (rid, labels, load) in enumerate(items(a.set)):
            if i % n != k:
                continue
            row = {"id": rid, "labels": labels}
            try:
                sig = load()
                P.AF_SLOW_NOTE = False
                off = P.run_pipeline(sig, mode="A")
                P.AF_SLOW_NOTE = True
                on = P.run_pipeline(sig, mode="A")
                def noted(res):
                    return any(_AF_SLOW_RU in f.label_ru for f in res.findings.findings if f.code in AF)
                row.update(codes_off=sorted(off.findings.codes()), codes_on=sorted(on.findings.codes()),
                           note_off=noted(off), note_on=noted(on),
                           alerts_off=sorted({x.code for x in off.safety.alerts}),
                           alerts_on=sorted({x.code for x in on.safety.alerts}),
                           hr=on.measurements.heart_rate_bpm)
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def score_cmd(files: list[str]) -> None:
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    print(f"rows {len(rows)}, errors {len(rows) - len(ok)}")
    print("codes changed:", sum(r["codes_on"] != r["codes_off"] for r in ok),
          " alerts changed:", sum(r["alerts_on"] != r["alerts_off"] for r in ok))
    groups = {"SPH AF (50)": lambda r: "50" in r["labels"], "SPH flutter (51)": lambda r: "51" in r["labels"],
              "SPH AV II (83/84/87)": lambda r: bool({"83", "84", "87"} & set(r["labels"])),
              "SPH complete (88)": lambda r: "88" in r["labels"], "SPH SB only": lambda r: r["labels"] == ["22"],
              "SPH normal": lambda r: r["labels"] == ["1"],
              "Chapman 2AVB odd": lambda r: bool({"2AVB", "2AVB1", "2AVB2"} & set(r["labels"]))}
    for name, f in groups.items():
        g = [r for r in ok if f(r)]
        if not g:
            continue
        af = [r for r in g if AF & set(r["codes_on"])]
        n_off, n_on = sum(r["note_off"] for r in af), sum(r["note_on"] for r in af)
        print(f"{name:22s} n={len(g):4d}  AF-named {len(af):4d}  note D305 only {n_off:3d}  with D383 {n_on:3d} "
              f"(+{n_on - n_off}, {(n_on - n_off) / max(1, len(af)):.3f} of AF-named; total {n_on / max(1, len(af)):.3f})")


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
