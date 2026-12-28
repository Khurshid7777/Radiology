"""D434: check.py <k>/<n> <list.json> <out>: the pipeline with the change on; off as well where it acted, at 170/min and more and
on every tenth record (there nothing may differ). Writes <out>.<k>.jsonl for score.py. A record of the list: name, db, dx, svt
(labelled a supraventricular tachycardia), normal (normal or sinus labels only), age, path (WFDB without extension, or .npy)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

import cardiolens.pipeline as P
from cardiolens.arrhythmia import vf
from cardiolens.layer4_findings import rules

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avb2_check"))
from run import load

M = sys.modules["cardiolens.layer3_measure.measure"]
_measure, seen = P.measure, {}


def _keep(sig, *a, **kw):
    seen["sig"] = sig
    return _measure(sig, *a, **kw)


P.measure = _keep


def counted(sig) -> int:
    """Beats by a second way: the slope of the half of the leads that move most, no detector and no refractory of 0.3 s."""
    v = np.nan_to_num(np.asarray(sig.signal, np.float32))[:, ::2]
    d = np.abs(np.diff(v, axis=1))
    w = (d / (np.percentile(d, 98, axis=1)[:, None] + 5)).clip(0, 2)[np.ptp(v, axis=1) > 150]
    if len(w) < 2:
        return 0
    e = np.convolve(np.sort(w, 0)[len(w) // 2:].mean(0), np.ones(20) / 20, "same")
    return len(find_peaks(e, distance=round(0.1 * sig.sampling_rate_hz), height=0.45 * np.percentile(e, 97))[0])


def run(q: dict, on: bool):
    M.HALVED_RATE = M.HALVED_PAGE = rules.FLUTTER_NEEDS_2TO1 = vf.VF_HARMONIC_FIRST = on
    return P.run_pipeline(load(q), mode="A")


def answer(r) -> dict:
    return {"hr": r.measurements.heart_rate_bpm, "n": len(r.measurements.r_peaks_samples or []),
            "codes": sorted(r.findings.codes()), "al": sorted(a.code for a in r.safety.alerts), "texts": sorted(a.label_ru for a in r.safety.alerts)}


def one(i: int, q: dict) -> dict:
    out = {k: v for k, v in q.items() if k != "path"}
    try:
        on = run(q, True)
        out.update(new=answer(on), counted=counted(seen["sig"]), dur=round(seen["sig"].duration_s, 2), acted=any("(D434)" in x for x in on.measurements.notes))
        if out["acted"] or i % 10 == 0 or (out["new"]["hr"] or 0) >= 170:
            off = run(q, False)
            out["old"] = answer(off)
            same = [[f.model_dump_json() for f in r.findings.findings] + [repr(a) for a in r.safety.alerts]
                    + [r.measurements.model_dump_json()] for r in (on, off)]
            out["same"] = same[0] == same[1]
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
