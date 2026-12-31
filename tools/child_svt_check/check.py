"""D441: check.py <k>/<n> <zzu|leipzig|adults> <list.json> <folder or -> <out>    the site with the rule and without it
(of ZZU-pECG without it only where the rule spoke, on a record labelled SVT and on every fifth)

zzu      ZZU-pECG, rows {file, pt, age, dx}; <folder> holds <name>.hea / .dat
leipzig  ten seconds at 500 Hz, rows {rec, kind, file, age}; <folder> holds <file>.npy (12 x 5000, uV)
adults   rows of tools/halved_check"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from cardiolens import pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NAMES = {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}
SVT = "supraventricular_tachycardia"


def signal(x: np.ndarray, fs: float, leads: list[str], age: float) -> SignalRepresentation:
    s = SignalRepresentation(signal=np.nan_to_num(x).astype(np.float32), sampling_rate_hz=fs, lead_names=leads,
                             duration_s=x.shape[1] / fs, source="wfdb")
    s.patient.age_years = age
    return s


def load(mode: str, q: dict, folder: str) -> SignalRepresentation:
    if mode == "zzu":
        import wfdb

        r = wfdb.rdrecord(str(Path(folder) / q["file"].split("/")[-1]))
        return signal(r.p_signal.T * 1000.0, float(r.fs), [NAMES.get(n, n) for n in r.sig_name], q["age"])
    if mode == "leipzig":
        return signal(np.load(Path(folder) / f"{q['file']}.npy"), 500.0, LEADS, q["age"])
    spec = importlib.util.spec_from_file_location("halved_check", Path(__file__).resolve().parents[1] / "halved_check" / "check.py")
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    return h.load(q)


def answer(r) -> dict:
    m, s, t = r.measurements, r.findings.by_code(SVT), r.findings.by_code("sinus_tachycardia")
    return {"codes": sorted(r.findings.codes()), "al": sorted(a.code for a in r.safety.alerts), "hr": m.heart_rate_bpm,
            "score": next((float(e.value) for e in s.evidence if e.feature == "child_svt_score"), None) if s else None,
            "note": t is not None and any(e.feature == "child_svt_rate" for e in t.evidence)}


def run(mode: str, q: dict, folder: str, both: bool = True) -> dict:
    row = dict(q)
    try:
        for on in (True, False):
            if not on and not both and SVT not in row["new"]["codes"] and not row["new"]["note"]:
                break
            P.CHILD_SVT = on
            row["new" if on else "old"] = answer(P.run_pipeline(load(mode, q, folder), mode="A"))
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:90]}"
        P.CHILD_SVT = False
        try:                                     # an answer the site gave before the change?
            P.run_pipeline(load(mode, q, folder), mode="A")
            row["answered before"] = True
        except Exception:
            row["answered before"] = False
    return row


def main() -> None:
    (k, n), mode = map(int, sys.argv[1].split("/")), sys.argv[2]
    with open(f"{sys.argv[5]}.{k}.jsonl", "a") as out:
        for i, q in enumerate(json.loads(Path(sys.argv[3]).read_text())[k::n]):
            both = mode != "zzu" or i % 5 == 0 or "Supraventricular tachycardia" in q["dx"]
            out.write(json.dumps(run(mode, q, sys.argv[4], both)) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
