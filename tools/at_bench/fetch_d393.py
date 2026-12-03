"""D393: new data for the atrial-tachycardia acceptance — PhysioNet Challenge 2021 (CC BY 4.0), Georgia / CPSC 2018 /
CPSC-Extra, from the header list of tools/avb_bench/fetch_d392.py (data/avb_d392/headers.json).

    python tools/at_bench/fetch_d393.py --out data/at_d393 [--af 500]

Picked: every record with atrial tachycardia (713422000) or SVT (426761007); every atrial flutter (164890007) without
AT / SVT; AF (164889003) without AT / SVT / flutter — random (seed 393). Signals stay under data/ (git-ignored).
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
AT, SVT, AFL, AF = "713422000", "426761007", "164890007", "164889003"


def main() -> None:
    from fetch_d392 import BASE, get
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--af", type=int, default=500)
    a = ap.parse_args()
    recs = json.loads((ROOT / "data/avb_d392/headers.json").read_text())
    pick = []
    for r in recs:
        dx = set(r["dx"])
        if AT in dx or SVT in dx:
            pick.append(dict(r, labels=["AT"] if AT in dx else ["SVT"]))
        elif AFL in dx:
            pick.append(dict(r, labels=["AFL"]))
    af = [r for r in recs if AF in r["dx"] and not {AT, SVT, AFL} & set(r["dx"])]
    pick += [dict(r, labels=["AFIB"]) for r in random.Random(393).sample(af, min(a.af, len(af)))]

    def one(r):
        for ext in (".hea", ".mat"):
            f = a.out / (r["path"] + ext)
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(get(BASE + r["path"] + ext))

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, pick))
    (a.out / "manifest.json").write_text(json.dumps({"source": BASE, "records": pick}, indent=0))
    print({lab: sum(r["labels"] == [lab] for r in pick) for lab in ("AT", "SVT", "AFL", "AFIB")})


if __name__ == "__main__":
    main()
