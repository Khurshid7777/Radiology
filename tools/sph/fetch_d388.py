"""D388 acceptance set: every PTB-XL record with a PVC label that is in none of our PTB-XL sets (licensed data, git-ignored).

    python tools/sph/fetch_d388.py --out data/ptbxl_d388
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools/p_morph"))


def main() -> None:
    from fetch_fresh import BASE, get

    from cardiolens.validation.fetch_ptbxl import record_labels
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    used = set()
    for d in (ROOT / "data").iterdir():
        mf = d / "manifest.json"
        if d.name.startswith("ptbxl") and d.name != a.out.name and mf.exists():
            used |= {int(r["ecg_id"]) for r in json.loads(mf.read_text())["records"]}
    rows = [r for r in csv.DictReader((ROOT / "data/ptbxl/ptbxl_database.csv").open(newline="", encoding="utf-8"))
            if int(float(r["ecg_id"])) not in used and "PVC" in ast.literal_eval(r["scp_codes"])]
    recs = [{"ecg_id": int(float(r["ecg_id"])), "filename_hr": r["filename_hr"], "labels": sorted(record_labels(r)),
             "age": r.get("age"), "sex": r.get("sex")} for r in rows]

    def dl(rec: dict) -> None:
        dest = a.out / rec["filename_hr"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".hea", ".dat"):
            t = dest.with_suffix(ext)
            if not t.exists():
                t.write_bytes(get(BASE + rec["filename_hr"] + ext))

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(dl, recs))
    (a.out / "manifest.json").write_text(json.dumps({"source": BASE, "records": recs}))
    print(f"[d388] {len(recs)} PVC records", file=sys.stderr)


if __name__ == "__main__":
    main()
