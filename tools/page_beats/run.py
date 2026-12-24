"""D421: ventricular findings of a record against those of the same record printed on a page and read without an error.

    python tools/page_beats/run.py <k/n> <out.jsonl> <ids file> [--old beats_old.py]

One line a record: its labels' codes, the findings of the full record and of every page, by the rules of this tree and, with
``--old``, by those of another ``beats.py`` (git show main:src/cardiolens/arrhythmia/beats.py). No image is drawn or read."""
import argparse
import hashlib
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import cardiolens.pipeline as pl
from cardiolens.arrhythmia import beats
from cardiolens.contracts.signal import Provenance, SignalRepresentation
from cardiolens.layer1_ingestion.ptbxl import load_ptbxl_record

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
RULES = ("detect_pvc_beats", "detect_ventricular_runs", "detect_pac_beats")
ONE = {n: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, n in enumerate(LEADS)}
PAGES = {"3x4+II": {**ONE, "II": (0.0, 10.0)}, "3x4": ONE,
         "6x2+II": {**{n: (5.0 * (i // 6), 5.0 * (i // 6) + 5.0) for i, n in enumerate(LEADS)}, "II": (0.0, 10.0)}}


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


def rules(module, shapes=None) -> None:
    for name in RULES:
        setattr(pl, name, getattr(module, name))
    if shapes is not None:
        module._Shapes = shapes


class ThreeLeads(beats._Shapes):
    """II, V1 and V5 only, as on a record: the variant the owner's was measured against."""

    def __init__(self, sig, rp, ok, fs, leads=None):
        super().__init__(sig, rp, ok, fs, leads)
        if self.page:
            self.leads = [n for n in self.leads if n in ("II", "V1", "V5")]
            self.seen = {n: self.seen[n] for n in self.leads}

    def leads_at(self, k, tmpl):
        return [n for n in tmpl if self.seen[n][k]] if self.page else self.leads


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("out", type=Path)
    ap.add_argument("ids", type=Path)
    ap.add_argument("--old", type=Path)
    ap.add_argument("--three", action="store_true", help="also the variant with II, V1, V5 only")
    ap.add_argument("--cache", type=Path, help="folder for the measurements, outside the repository")
    a = ap.parse_args()
    if a.cache:
        a.cache.mkdir(parents=True, exist_ok=True)
    k, n = map(int, a.part.split("/"))
    measured_once(a.cache)
    ways = {"new": (beats, beats._Shapes)}
    if a.three:
        ways["three"] = (beats, ThreeLeads)
    if a.old:
        spec = importlib.util.spec_from_file_location("beats_old", a.old)
        old = importlib.util.module_from_spec(spec)
        sys.modules["beats_old"] = old
        spec.loader.exec_module(old)
        ways["old"] = (old, None)
    with a.out.open("w") as out:
        for path in a.ids.read_text().split()[k::n]:
            rec, row = load_ptbxl_record(path), {"id": Path(path).name}
            for way, (module, shapes) in ways.items():
                rules(module, shapes)
                if way != "three":
                    row[f"{way} full"] = sorted(pl.run_pipeline(rec, mode="A").findings.codes())
                for page, windows in PAGES.items():
                    row[f"{way} {page}"] = sorted(pl.run_pipeline(printed(rec, windows), mode="A").findings.codes())
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
