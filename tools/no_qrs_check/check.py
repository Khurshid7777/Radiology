"""D437: check.py <k>/<n> <what> <list.json> <out>: writes <out>.<k>.jsonl for score.py.

what: real     the pipeline with the rule on; off as well where it spoke and on every tenth record
      erased   regular records with every QRS erased; all but the first; those of the last 4.5 s (the list: such records only)
      alarms   the 10 s before the asystole alarms of the PhysioNet Challenge 2015 (the list: name, path, true)
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

_spec = importlib.util.spec_from_file_location("halved_check", Path(__file__).resolve().parents[1] / "halved_check" / "check.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
M = sys.modules["cardiolens.layer3_measure.measure"]
ECG = {"I": "I", "II": "II", "III": "III", "AVR": "aVR", "AVL": "aVL", "AVF": "aVF", "V": "V1", "MCL": "V1", "MCL1": "V1",
       **{f"V{i}": f"V{i}" for i in range(1, 7)}}


def run(sig, on: bool):
    M.NO_QRS = P.NO_QRS = on
    return P.run_pipeline(sig, mode="A")


def answer(r) -> dict:
    return {**H.answer(r), "quiet": r.measurements.no_qrs_s, "max_rr": r.measurements.max_rr_ms}


def whole(r) -> list:
    return [[f.model_dump_json() for f in r.findings.findings], [repr(a) for a in r.safety.alerts], r.measurements.model_dump_json()]


def spoke(r) -> bool:
    return r.measurements.no_qrs_s is not None or any(e.feature == "no_qrs_s" for f in r.findings.findings for e in f.evidence)


def real(i: int, q: dict) -> dict:
    on = run(H.load(q), True)
    out = {"new": answer(on), "spoke": spoke(on)}
    if out["spoke"] or i % 10 == 0:
        off = run(H.load(q), False)
        out.update(old=answer(off), same=whole(on) == whole(off))
    return out


def erase(x: np.ndarray, a: int, b: int, r) -> None:
    """A straight line with the noise of the lead instead of samples a to b."""
    a, b = max(1, a), min(x.shape[1] - 2, b)
    if b - a < 10:
        return
    for row in x:
        ok = np.flatnonzero(np.isfinite(row))                   # a missing sample must not spread over the line
        if not len(ok):
            continue
        sd = np.nanmedian(np.abs(np.diff(row))) / 0.6745 / 1.41
        ends = [np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else row[ok[np.argmin(np.abs(ok - at))]]
                for v, at in ((row[max(0, a - 8):a + 1], a), (row[b:b + 9], b))]
        row[a:b] = np.linspace(*ends, b - a) + r.normal(0, sd, b - a)


def erased(i: int, q: dict) -> dict:
    base = run(H.load(q), False)
    rp, sig, hr = base.measurements.r_peaks_samples or [], H.load(q), base.measurements.heart_rate_bpm or 0
    if len(rp) < 8 or not base.measurements.rhythm_regular or not 50 <= hr <= 110:
        return {"skipped": True}
    fs, x0, rr = sig.sampling_rate_hz, np.asarray(sig.signal, float), int(np.median(np.diff(rp)))
    if max(rp[0], x0.shape[1] - rp[-1], max(np.diff(rp))) > 1.3 * rr:       # beats not marked would stay when the marked are erased
        return {"skipped": True}
    beats, r, out = [rp[0] - rr, *rp, rp[-1] + rr], np.random.default_rng(i), {}
    for mode in ("all", "first", "tail"):
        x = x0.copy()
        for j, p in enumerate(beats):
            if not (mode == "first" and j <= 1) and not (mode == "tail" and p < x.shape[1] - 4.6 * fs):
                erase(x, p - int(0.07 * fs), p + min(int(0.45 * fs), rr - int(0.24 * fs)), r)
        for on in (False, True):
            s = H.load(q)
            s.signal = x.astype(np.float32)
            out[f"{mode} {'new' if on else 'old'}"] = answer(run(s, on))
    return out


def strip(q: dict, at: float = 290.0):
    import wfdb

    fs = wfdb.rdheader(q["path"]).fs
    r = wfdb.rdrecord(q["path"], sampfrom=int(at * fs), sampto=int((at + 10) * fs))
    c = [i for i, s in enumerate(r.sig_name) if s.upper() in ECG]
    x = np.stack([r.p_signal[:, i] * (1000.0 if r.units[i].lower() == "mv" else 1.0) for i in c])
    sig = SignalRepresentation(signal=x.astype(np.float32), sampling_rate_hz=float(fs), lead_names=[ECG[r.sig_name[i].upper()] for i in c],
                               duration_s=x.shape[1] / fs, source="wfdb")
    sig.patient.age_years = 60
    return sig


def alarms(i: int, q: dict) -> dict:
    return {"old": answer(run(strip(q), False)), "new": answer(run(strip(q), True))}


if __name__ == "__main__":
    k, n = map(int, sys.argv[1].split("/"))
    one = {"real": real, "erased": erased, "alarms": alarms}[sys.argv[2]]
    with open(f"{sys.argv[4]}.{k}.jsonl", "w", encoding="utf-8") as f:
        for i, q in enumerate(json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))[k::n]):
            row = {a: b for a, b in q.items() if a != "path"}
            try:
                row.update(one(i, q))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:90]}"
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
