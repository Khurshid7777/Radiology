"""D432: run.py <k>/<n> <list.json> <out>: the pipeline with the rules on; off as well where a rule spoke and on every
tenth record (there nothing may differ). Writes <out>.<k>.jsonl for score.py. A record of the list: name, db, c, af, age,
path (a WFDB record without extension, or a 12 x N .npy in mV at 500 Hz)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation
from cardiolens.layer1_ingestion import load_wfdb

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load(q: dict):
    if q["path"].endswith(".npy"):
        x = np.nan_to_num(np.load(q["path"]).astype(np.float32)) * 1000
        s = SignalRepresentation(signal=x, sampling_rate_hz=500.0, lead_names=LEADS, duration_s=x.shape[1] / 500,
                                 source="wfdb")
    else:
        s = load_wfdb(q["path"])
        if isinstance(s, str):
            raise ValueError(f"refused: {s}")
    s.patient.age_years = q["age"]
    return s


def run(q: dict, on: bool, mode: str = "A"):
    P.AVB2_BY_P = on
    return P.run_pipeline(load(q), mode=mode)


def rest(r) -> tuple:
    """Everything a rule must not touch where it did not speak."""
    return ([f.model_dump_json() for f in r.findings.findings], [repr(a) for a in r.safety.alerts],
            r.measurements.model_dump_json())


def one(i: int, q: dict) -> dict:
    out = {k: v for k, v in q.items() if k != "path"}
    try:
        on = run(q, True)
        spoke = any((e.feature == "wenckebach_events" and e.value == "D432") or e.feature == "two_p_by_detector"
                    for f in on.findings.findings for e in f.evidence)
        off = run(q, False) if spoke or i % 10 == 0 else on
        a, b = off.findings.codes(), on.findings.codes()
        out.update(hr=on.measurements.heart_rate_bpm, codes=sorted(a), plus=sorted(b - a), minus=sorted(a - b),
                   al=[x.code for x in off.safety.alerts], al2=[x.code for x in on.safety.alerts], spoke=spoke)
        out["differs"] = not spoke and off is not on and rest(off) != rest(on)
        out["compared"] = off is not on
        before, after = [x.label_ru for x in off.safety.alerts], [x.label_ru for x in on.safety.alerts]
        if before != after:
            out["alert text"] = [before, after]
        if spoke:
            out["mode"] = [run(q, False, "B").report.mode, run(q, True, "B").report.mode]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:90]}"
    return out


if __name__ == "__main__":
    k, n = map(int, sys.argv[1].split("/"))
    todo = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))[k::n]
    with open(f"{sys.argv[3]}.{k}.jsonl", "w", encoding="utf-8") as f:
        for i, q in enumerate(todo):
            f.write(json.dumps(one(i, q), ensure_ascii=False) + "\n")
            f.flush()
