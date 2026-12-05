"""D397: blocked (non-conducted) PAC records — Chapman / Ningbo (ecg-arrhythmia 1.0.0) SNOMED 251170000 from the header
list data/svt_bench/headers.json, and the two Challenge 2021 records with it (data/avb_d392/headers.json).

    python tools/avb_bench/fetch_d397.py --out data/bpac_d397

Signals stay under data/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "avb_bench"))
sys.path.insert(0, str(ROOT / "tools" / "svt_bench"))
BPAC = "251170000"


def main() -> None:
    from fetch import BASE as CHAPMAN
    from fetch import get
    from fetch_d392 import BASE as CHALLENGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pick = []
    for r in json.loads((ROOT / "data/svt_bench/headers.json").read_text()):
        if BPAC in r["dx"]:
            pick.append({"src": "chapman", "path": r["folder"] + r["name"], "name": r["name"], "dx": r["dx"],
                         "age": r.get("age"), "sex": r.get("sex")})
    for r in json.loads((ROOT / "data/avb_d392/headers.json").read_text()):
        if BPAC in r["dx"]:
            pick.append({"src": "challenge", "path": r["path"], "name": r["path"].split("/")[-1], "dx": r["dx"],
                         "age": r.get("age")})

    def one(r):
        base = CHAPMAN if r["src"] == "chapman" else CHALLENGE
        for ext in (".hea", ".mat"):
            f = a.out / (r["path"] + ext)
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(get(base + r["path"] + ext))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, pick))
    (a.out / "manifest.json").write_text(json.dumps({"records": pick}, indent=0))
    print({s: sum(r["src"] == s for r in pick) for s in ("chapman", "challenge")})


if __name__ == "__main__":
    main()
