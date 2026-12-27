"""D433: run.py <k>/<n> <list.json> <out>: the pipeline with the junctional line on; off as well where it spoke, on every target
and on every tenth record (nothing else may differ). Writes <out>.<k>.jsonl for score.py. A record of the list: name, db, c, dx,
age, long, path (a WFDB record without extension, or a 12 x N .npy in mV at 500 Hz)."""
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


def run(q: dict, on: bool):
    P.JUNCTION_NET = on
    return P.run_pipeline(load(q), mode="A")


def rest(r) -> tuple:
    """Everything but the new line."""
    return ([f.model_dump_json() for f in r.findings.findings if f.code != P.POSSIBLE_JUNCTIONAL],
            [repr(a) for a in r.safety.alerts], list(r.causal_graph.critical_flags), r.measurements.model_dump_json())


def one(i: int, q: dict) -> dict:
    out = {k: v for k, v in q.items() if k != "path"}
    try:
        on = run(q, True)
        f = on.findings.by_code(P.POSSIBLE_JUNCTIONAL)
        out.update(new=f is not None, p=f.evidence[0].value if f else None, hr=on.measurements.heart_rate_bpm,
                   codes=sorted(on.findings.codes() - {P.POSSIBLE_JUNCTIONAL}), compared=False, differs=False)
        if f is not None or i % 10 == 0 or q["c"] == "target":
            out.update(compared=True, differs=rest(on) != rest(run(q, False)))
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
