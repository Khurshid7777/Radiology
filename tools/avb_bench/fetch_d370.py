"""D370 acceptance set: every PTB-XL SBRAD and 600 NORM (seed 370) never in any of our sets. Licensed data, git-ignored.

    python tools/avb_bench/fetch_d370.py --out data/ptbxl_d370
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools/p_morph"))
SETS = ("ptbxl", "ptbxl_rhythm", "ptbxl_fresh", "ptbxl_fresh2", "ptbxl_isch", "ptbxl_mi", "ptbxl_st")


def main() -> None:
    from cardiolens.validation.fetch_ptbxl import record_labels
    from fetch_fresh import BASE, get
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    used = set()
    for d in SETS:
        mf = ROOT / "data" / d / "manifest.json"
        if mf.exists():
            used |= {int(r["ecg_id"]) for r in json.loads(mf.read_text())["records"]}
    rows = [r for r in csv.DictReader((ROOT / "data/ptbxl/ptbxl_database.csv").open(newline="", encoding="utf-8"))
            if int(float(r["ecg_id"])) not in used]
    sb = [r for r in rows if "SBRAD" in record_labels(r)]
    norm = [r for r in rows if "NORM" in record_labels(r) and "SBRAD" not in record_labels(r)]
    pick = sb + random.Random(370).sample(norm, 600)
    recs = [{"ecg_id": int(float(r["ecg_id"])), "filename_hr": r["filename_hr"], "labels": sorted(record_labels(r)),
             "age": r.get("age"), "sex": r.get("sex")} for r in pick]

    def dl(rec: dict) -> None:
        dest = a.out / rec["filename_hr"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".hea", ".dat"):
            t = dest.with_suffix(ext)
            if not t.exists():
                t.write_bytes(get(BASE + rec["filename_hr"] + ext))

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(dl, recs))
    (a.out / "manifest.json").write_text(json.dumps({"source": BASE, "excludes": list(SETS), "records": recs}))
    print(f"[d370] {len(sb)} SBRAD + 600 NORM", file=sys.stderr)


if __name__ == "__main__":
    main()
