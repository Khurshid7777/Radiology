"""D395: new data for the Mobitz I (HR < 90) acceptance — PhysioNet Challenge 2021 (CC BY 4.0), Georgia / CPSC 2018 /
CPSC-Extra, from the header list of tools/avb_bench/fetch_d392.py (data/avb_d392/headers.json), leaving out every record
already in data/at_d393 or data/avb_d392.

    python tools/avb_bench/fetch_d395.py --out data/avb_d395

Picked: every second-degree AV block (195042002) and unspecified AV block (233917008); controls without either nor
complete block — AF 600, PAC / SVPB 400, PVC / VPB 400, sinus arrhythmia 300, sinus bradycardia 300, sinus rhythm 300,
first-degree AV block 300 (random, seed 395). Signals stay under data/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "avb_bench"))
AVB2, AVB, AVB3 = "195042002", "233917008", "27885002"
CONTROLS = (("AFIB", {"164889003"}, 600), ("PAC", {"284470004", "63593006"}, 400),
            ("PVC", {"427172004", "17338001"}, 400), ("SA", {"427393009"}, 300), ("SB", {"426177001"}, 300),
            ("SR", {"426783006"}, 300), ("1AVB", {"270492004"}, 300))


def main() -> None:
    from fetch_d392 import BASE, get
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    used = set()
    for d in ("data/at_d393", "data/avb_d392"):
        used |= {r["path"] for r in json.loads((ROOT / d / "manifest.json").read_text())["records"]}
    recs = [r for r in json.loads((ROOT / "data/avb_d392/headers.json").read_text()) if r["path"] not in used]
    pick, taken = [], set()
    for r in recs:
        dx = set(r["dx"])
        if AVB2 in dx or AVB in dx:
            pick.append(dict(r, labels=["AVB2"] if AVB2 in dx else ["AVB"]))
            taken.add(r["path"])
    rng = random.Random(395)
    for lab, codes, n in CONTROLS:
        pool = [r for r in recs if r["path"] not in taken and set(r["dx"]) & codes
                and not set(r["dx"]) & {AVB2, AVB, AVB3}]
        got = rng.sample(pool, min(n, len(pool)))
        taken |= {r["path"] for r in got}
        pick += [dict(r, labels=[lab]) for r in got]

    def one(r):
        for ext in (".hea", ".mat"):
            f = a.out / (r["path"] + ext)
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(get(BASE + r["path"] + ext))

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, pick))
    (a.out / "manifest.json").write_text(json.dumps({"source": BASE, "records": pick}, indent=0))
    labs = ["AVB2", "AVB"] + [c[0] for c in CONTROLS]
    print({lab: sum(r["labels"] == [lab] for r in pick) for lab in labs})


if __name__ == "__main__":
    main()
