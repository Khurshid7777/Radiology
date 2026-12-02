"""SPH (Shandong Provincial Hospital, figshare, CC BY 4.0): stream records.tar.gz and keep only the wanted records
(plain tar despite the name; AF, flutter, sinus AV block II, sinus bradycardia only, 600 normal, seed 382). Git-ignored (data/sph/).

    python tools/sph/fetch.py [--ectopy]     # --ectopy (D386): every record with code 30 / 60 (premature beats)
"""
from __future__ import annotations

import csv
import random
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "https://ndownloader.figshare.com/files/32630684"


def wanted(ectopy: bool = False) -> set[str]:
    rows = list(csv.DictReader((ROOT / "data/sph/metadata.csv").open()))
    codes = {r["ECG_ID"]: set(r["AHA_Code"].replace("+", ";").split(";")) for r in rows}
    if ectopy:
        return {i for i, s in codes.items() if s & {"30", "60"}}
    keep = {i for i, s in codes.items() if s & {"50", "51", "83", "84", "87", "88"} or s == {"22"}}
    norm = sorted(i for i, s in codes.items() if s == {"1"})
    return keep | set(random.Random(382).sample(norm, 600))


def main() -> None:
    want = wanted("--ectopy" in sys.argv)
    out = ROOT / "data/sph/records"
    out.mkdir(parents=True, exist_ok=True)
    got = 0
    with urllib.request.urlopen(URL, timeout=120) as resp, tarfile.open(fileobj=resp, mode="r|*") as tar:
        for m in tar:
            name = Path(m.name).stem
            if m.isfile() and name in want and Path(m.name).suffix == ".h5" and not (out / f"{name}.h5").exists():
                f = tar.extractfile(m)
                (out / f"{name}.h5").write_bytes(f.read())
                got += 1
    print(f"[sph] wanted {len(want)}, saved {got}", file=sys.stderr)


if __name__ == "__main__":
    main()
