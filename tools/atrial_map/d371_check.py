"""D371 check: PTB-XL fresh sets — records where an AF was withdrawn, the PR names that came back, and the possible-AF
calls the D106 closure took away. Numbers and codes only.

    python tools/atrial_map/d371_check.py --out <file.jsonl> [--shard k/n]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main():
    warnings.filterwarnings("ignore")
    import cardiolens.pipeline as P
    from cardiolens.layer1_ingestion import load_wfdb
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    k, n = (int(v) for v in a.shard.split("/"))
    items = []
    for d in ("ptbxl_fresh", "ptbxl_fresh2"):
        base = ROOT / "data" / d
        items += [(str(base / r["filename_hr"]), r["ecg_id"], r["labels"], r.get("age"))
                  for r in json.loads((base / "manifest.json").read_text())["records"]]
    with a.out.open("w") as fh:
        for path, ident, labels, age in items[k::n]:
            row = {"id": ident, "labels": labels}
            try:
                sig = load_wfdb(path)
                try:
                    sig.patient.age_years = float(age) if age not in (None, "") else None
                except (TypeError, ValueError):
                    pass
                res = P.run_pipeline(sig, mode="A")
                log = res.audit_log
                row.update(codes=sorted(res.findings.codes()), pr=res.measurements.intervals.pr_ms,
                           withdrawn=[t for t in ("D106", "D358") if any("AF withdrawn" in x and t in x for x in log)],
                           d371=any("D371" in x for x in log))
                if "D106" in row["withdrawn"]:
                    P.AF_WITHDRAWN_STAYS = False
                    try:
                        row["codes_open"] = sorted(P.run_pipeline(sig, mode="A").findings.codes())
                    finally:
                        P.AF_WITHDRAWN_STAYS = True
            except Exception as ex:
                row["error"] = str(ex)[:80]
            fh.write(json.dumps(row) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
