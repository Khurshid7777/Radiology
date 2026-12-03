"""D390 check: PTB-XL rhythm bench (all records), D390 off / on in one run; codes, alerts and the irregular_rhythm text.

    python tools/small/d390.py rows --out <file.jsonl> [--shard k/n]
    python tools/small/d390.py score <rows.jsonl> [...]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def rows_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    import cardiolens.pipeline as P
    from cardiolens.layer1_ingestion import load_wfdb

    on_ex, on_word = P._PACED_EXCLUDES, P._irregular_wording
    off_ex = tuple(c for c in on_ex if c != "pr_borderline")
    d = ROOT / "data/ptbxl_rhythm"
    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for r in json.loads((d / "manifest.json").read_text())["records"][k::n]:
            row = {"id": r["ecg_id"], "labels": r["labels"]}
            try:
                sig = load_wfdb(str(d / r["filename_hr"]))
                for on in (False, True):
                    P._PACED_EXCLUDES = on_ex if on else off_ex
                    P._irregular_wording = on_word if on else (lambda *_: None)
                    res = P.run_pipeline(sig, mode="A")
                    irr = res.findings.by_code("irregular_rhythm")
                    t = "on" if on else "off"
                    row.update({f"codes_{t}": sorted(res.findings.codes()),
                                f"alerts_{t}": sorted({x.code for x in res.safety.alerts}),
                                f"irr_{t}": irr.label_ru if irr else None})
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()


def score_cmd(files: list[str]) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from cardiolens.pipeline import _IRREGULARITY_EXPLAINED as EXPL

    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    print(f"rows {len(rows)}, errors {len(rows) - len(ok)}")
    ch = [r for r in ok if r["codes_on"] != r["codes_off"]]
    bad1 = [r for r in ch if "paced_rhythm" not in r["codes_on"]
            or set(r["codes_off"]) - set(r["codes_on"]) != {"pr_borderline"} or set(r["codes_on"]) - set(r["codes_off"])]
    print(f"(1) codes changed {len(ch)} (pr_borderline dropped under paced_rhythm); other changes {len(bad1)}; "
          f"alerts changed {sum(r['alerts_on'] != r['alerts_off'] for r in ok)}")
    tx = [r for r in ok if r["irr_on"] != r["irr_off"]]
    bad2 = [r for r in tx if not set(r["codes_on"]) & EXPL]
    kept = [r for r in ok if r["irr_on"] and r["irr_on"] == r["irr_off"] and "исключить ФП" in r["irr_on"]]
    kept_bad = [r for r in kept if set(r["codes_on"]) & EXPL]
    print(f"(2) irregular text changed {len(tx)}, of them without an explaining finding {len(bad2)}; "
          f"'(rule out AF)' kept {len(kept)}, of them with an explaining finding {len(kept_bad)}")
    from collections import Counter
    c = Counter(min(set(r["codes_on"]) & EXPL) for r in tx)
    print("   changed by first cause:", dict(c.most_common()))
    print("   AF-labelled among kept '(rule out AF)':", sum(bool({"AFIB", "AFLT"} & set(r["labels"])) for r in kept))
    miss = [r for r in ok if {"AFIB", "AFLT"} & set(r["labels"]) and r["irr_off"] and not set(r["codes_on"]) & EXPL]
    lost = [r for r in miss if r["irr_on"] != r["irr_off"]]
    print(f"(3) AF-labelled with irregular_rhythm and no AF named: {len(miss)}, lost the hint {len(lost)}")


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
