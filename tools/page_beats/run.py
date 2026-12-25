"""D421: the rhythm findings of a record against those of the same record printed on a page and read without an error.

    python tools/page_beats/run.py <k/n> <out.jsonl> <ids file> [--strips] [--old beats_old.py] [--cache dir] [--pages a,b]
    python tools/page_beats/table.py <out.jsonl> ...

One line a record (with ``--strips`` one a constructed strip, see strips.py): the findings of the full record and of every page, by
the rules of this tree and, with ``--old``, by those of another ``beats.py`` (git show main:src/cardiolens/arrhythmia/beats.py).
No image is drawn or read: nothing here speaks of the quality of a reading."""
import argparse
import hashlib
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from strips import PATTERNS, shapes, strip

import cardiolens.pipeline as pl
from cardiolens.arrhythmia import beats
from cardiolens.contracts.signal import Provenance, SignalRepresentation
from cardiolens.layer1_ingestion.ptbxl import load_ptbxl_record

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
RULES = ("detect_pvc_beats", "detect_ventricular_runs", "detect_pac_beats")
ALL = (0.0, 10.0)
ONE = {n: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, n in enumerate(LEADS)}
TWO = {n: (5.0 * (i // 6), 5.0 * (i // 6) + 5.0) for i, n in enumerate(LEADS)}
PAGES = {"3x4+II": {**ONE, "II": ALL}, "6x2+II": {**TWO, "II": ALL}, "3x4": ONE, "6x2": TWO, "3x4+V1": {**ONE, "V1": ALL},
         "3x4+V1+II+V5": {**ONE, "V1": ALL, "II": ALL, "V5": ALL},
         "3x4+V5": {**ONE, "V5": ALL}, "12x1": dict.fromkeys(LEADS, ALL)}


def printed(rec: SignalRepresentation, windows: dict) -> SignalRepresentation:
    fs = rec.sampling_rate_hz
    sig = np.zeros((12, int(10 * fs)), np.float32)
    for i, n in enumerate(LEADS):
        x, (a, b) = np.asarray(rec.lead(n), float), windows[n]
        part = x[int(a * fs):int(b * fs)]
        sig[i, int(a * fs):int(a * fs) + len(part)] = part - np.median(x)
    return SignalRepresentation(signal=sig, sampling_rate_hz=float(fs), lead_names=list(LEADS), duration_s=10.0, source="image",
                                provenance=Provenance(digitized=True, lead_windows=windows, notes=[
                                    "calibration: speed=25 (user) gain=10 (user)"]))


def measured_once(cache: Path | None = None) -> None:
    """The beats and intervals of a page do not depend on the rules compared: measured for the first of them only, and with
    ``cache`` (a folder outside the repository) once for all runs of the same ``measure``."""
    was, kept = pl.measure, {}

    def measure(sig, **k):
        key = hashlib.sha1(sig.signal.tobytes() + repr((sig.provenance.lead_windows, sorted(k.items()))).encode()).hexdigest()
        if key not in kept:
            if len(kept) > 8:
                kept.clear()
            file = cache / f"{key}.pkl" if cache else None
            if file and file.exists():
                kept[key] = pickle.loads(file.read_bytes())
            else:
                kept[key] = was(sig, **k)
                if file:
                    file.write_bytes(pickle.dumps(kept[key]))
        return kept[key].model_copy(deep=True)

    pl.measure = measure


def findings(sig: SignalRepresentation, module) -> tuple[list[str], np.ndarray, list[int]]:
    """Codes by the beat rules of ``module``, the R marks and the beats its rule calls ventricular."""
    got = {"rp": np.zeros(0, int), "pvc": []}

    def pvc(s, rp, *a):
        got["rp"], got["pvc"] = np.asarray(rp, int), module.detect_pvc_beats(s, rp, *a)
        return got["pvc"]

    for name in RULES:
        setattr(pl, name, getattr(module, name))
    pl.detect_pvc_beats = pvc
    return sorted(pl.run_pipeline(sig, mode="A").findings.codes()), got["rp"], got["pvc"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("out", type=Path)
    ap.add_argument("ids", type=Path)
    ap.add_argument("--strips", action="store_true", help="patterns made of the records' own beats instead of the records")
    ap.add_argument("--old", type=Path)
    ap.add_argument("--pages", default="3x4+II,6x2+II")
    ap.add_argument("--cache", type=Path, help="folder for the measurements, outside the repository")
    a = ap.parse_args()
    if a.cache:
        a.cache.mkdir(parents=True, exist_ok=True)
    k, n = map(int, a.part.split("/"))
    measured_once(a.cache)
    ways = {"new": beats}
    if a.old:
        spec = importlib.util.spec_from_file_location("beats_old", a.old)
        ways["old"] = importlib.util.module_from_spec(spec)
        sys.modules["beats_old"] = ways["old"]
        spec.loader.exec_module(ways["old"])
    with a.out.open("w") as out:
        for path in a.ids.read_text().split()[k::n]:
            rec, name = load_ptbxl_record(path), Path(path).name
            todo = {None: rec}
            if a.strips:
                _, rp, pvc = findings(rec, beats)
                own = shapes(rec, rp, pvc)
                todo = {p: strip(rec, own, plan, int(name[:5])) for p, plan in PATTERNS.items()} if own else {}
            for pattern, sig in todo.items():
                row = {"id": name, "pattern": pattern}
                for way, module in ways.items():
                    row[f"{way} full"] = findings(sig, module)[0]
                    for page in a.pages.split(","):
                        row[f"{way} {page}"] = findings(printed(sig, PAGES[page]), module)[0]
                out.write(json.dumps(row) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
