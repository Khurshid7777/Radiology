"""D392: new data for the complete-AV-block acceptance — PhysioNet Challenge 2021 (CC BY 4.0) sets not used before.

    python tools/avb_bench/fetch_d392.py scan --out data/avb_d392            # all headers -> headers.json
    python tools/avb_bench/fetch_d392.py get  --out data/avb_d392 [--controls 600]
    python tools/avb_bench/fetch_d392.py ptb  --out data/ptbxl_d392     # 600 PTB-XL NORM + any SBRAD in no set of ours

Sets: georgia, cpsc_2018, cpsc_2018_extra (Chapman / Ningbo / PTB-XL / INCART are already in our benches).
Picked: every record with 3AVB (SNOMED 27885002); controls — sinus bradycardia only (426177001) and sinus rhythm only
(426783006), random (seed 392). Signals stay under data/ (git-ignored); only numbers and labels go further.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/challenge-2021/1.0.3/training/"
SETS = ("georgia", "cpsc_2018", "cpsc_2018_extra")
AVB3, SB, SR = "27885002", "426177001", "426783006"


def get(url: str, tries: int = 6) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)        # the server refuses bursts (403) for a while
    return b""


def listing(url: str) -> list[str]:
    return [h for h in re.findall(r'href="([^"?]+)"', get(url).decode()) if not h.startswith(("..", "/"))]


def scan(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    heas = []
    for s in SETS:
        for g in [d for d in listing(BASE + s + "/") if d.endswith("/")]:
            heas += [f"{s}/{g}{f}" for f in listing(BASE + s + "/" + g) if f.endswith(".hea")]
    print(len(heas), "headers")

    def one(p):
        txt = get(BASE + p).decode(errors="replace")
        dx = re.search(r"#\s*Dx:\s*(.*)", txt)
        age = re.search(r"#\s*Age:\s*(.*)", txt)
        return {"path": p[:-4], "dx": dx.group(1).strip().split(",") if dx else [],
                "age": age.group(1).strip() if age else None}

    with ThreadPoolExecutor(4) as ex:
        recs = list(ex.map(one, heas))
    (out / "headers.json").write_text(json.dumps(recs))
    print(sum(AVB3 in r["dx"] for r in recs), "with 3AVB")


def fetch(out: Path, controls: int) -> None:
    recs = json.loads((out / "headers.json").read_text())
    rng = random.Random(392)
    pick = [dict(r, labels=["3AVB"]) for r in recs if AVB3 in r["dx"]]
    for code, lab in ((SB, "SB"), (SR, "SR")):
        only = [r for r in recs if r["dx"] == [code]]
        pick += [dict(r, labels=[lab]) for r in rng.sample(only, min(controls, len(only)))]

    def one(r):
        for ext in (".hea", ".mat"):
            f = out / (r["path"] + ext)
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(get(BASE + r["path"] + ext))

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, pick))
    (out / "manifest.json").write_text(json.dumps({"source": BASE, "records": pick}, indent=0))
    print({lab: sum(r["labels"] == [lab] for r in pick) for lab in ("3AVB", "SB", "SR")})


PTB_SETS = ("ptbxl", "ptbxl_rhythm", "ptbxl_fresh", "ptbxl_fresh2", "ptbxl_isch", "ptbxl_mi", "ptbxl_st", "ptbxl_d370",
            "ptbxl_d388")


def fetch_ptb(out: Path) -> None:
    import csv
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "tools/p_morph"))
    from fetch_fresh import BASE as PTB
    from fetch_fresh import get as pget

    from cardiolens.validation.fetch_ptbxl import record_labels
    used = set()
    for d in PTB_SETS:
        mf = root / "data" / d / "manifest.json"
        if mf.exists():
            used |= {int(r["ecg_id"]) for r in json.loads(mf.read_text())["records"]}
    rows = [r for r in csv.DictReader((root / "data/ptbxl/ptbxl_database.csv").open(newline="", encoding="utf-8"))
            if int(float(r["ecg_id"])) not in used]
    sb = [r for r in rows if "SBRAD" in record_labels(r)]
    norm = [r for r in rows if "NORM" in record_labels(r) and "SBRAD" not in record_labels(r)]
    pick = sb + random.Random(392).sample(norm, 600)
    recs = [{"ecg_id": int(float(r["ecg_id"])), "filename_hr": r["filename_hr"], "labels": sorted(record_labels(r)),
             "age": r.get("age"), "sex": r.get("sex")} for r in pick]

    def dl(rec: dict) -> None:
        dest = out / rec["filename_hr"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".hea", ".dat"):
            t = dest.with_suffix(ext)
            if not t.exists():
                t.write_bytes(pget(PTB + rec["filename_hr"] + ext))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(dl, recs))
    (out / "manifest.json").write_text(json.dumps({"source": PTB, "excludes": list(PTB_SETS), "records": recs}))
    print(f"{len(sb)} SBRAD + 600 NORM")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("scan", "get", "ptb"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--controls", type=int, default=600)
    a = ap.parse_args()
    {"scan": lambda: scan(a.out), "get": lambda: fetch(a.out, a.controls), "ptb": lambda: fetch_ptb(a.out)}[a.step]()


if __name__ == "__main__":
    main()
