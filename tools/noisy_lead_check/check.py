"""D438: check.py <k>/<n> <what> <list.json> <out>: the pipeline with the change ("new") and as D437 ("old").

what: real     every record; the old answer where the new one speaks of a silence and on every tenth record (what is silent to
               D437 is silent to D438 too, so nothing else can differ)
      erased   as tools/no_qrs_check: every QRS erased; all but the first; those of the last 4.5 s
      noisy    the same with artefacts of the size of a QRS in one (even places of the list) or two of the chest leads
      alarms   the Challenge 2015 strips
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("no_qrs_check", Path(__file__).resolve().parents[1] / "no_qrs_check" / "check.py")
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)
M, H, P = N.M, N.H, N.P


def run(sig, on: bool):
    M.NO_QRS_SEVERAL = on
    return P.run_pipeline(sig, mode="A")


def real(i: int, q: dict) -> dict:
    on = run(H.load(q), True)
    out = {"new": N.answer(on), "silent": N.spoke(on), "spoke": False}
    if out["silent"] or i % 10 == 0:
        off = run(H.load(q), False)
        same = N.whole(on) == N.whole(off)
        out.update(old=N.answer(off), same=same, spoke=out["silent"] and not same)
    return out


def artefacts(x: np.ndarray, leads: list[int], fs: float, r) -> None:
    """An electrode that moves: a jump of 0.4-1.5 mV that dies away, or a short burst of tremor, every 0.8 to 2.4 s."""
    n = x.shape[1]
    for row in leads:
        at = r.uniform(0.0, 1.0)
        while at < n / fs:
            i, size = int(at * fs), r.uniform(400, 1500) * r.choice([-1, 1])
            t = np.arange(min(n - i, int(1.2 * fs))) / fs
            if r.random() < 0.6:
                x[row, i:i + len(t)] += size * np.exp(-t / r.uniform(0.08, 0.4))
            else:
                x[row, i:i + len(t)] += size * np.exp(-0.5 * ((t - 0.2) / 0.08) ** 2) * np.sin(2 * np.pi * r.uniform(8, 25) * t)
            at += r.uniform(0.8, 2.4)


def erased(i: int, q: dict, noisy: bool = False) -> dict:
    sig = H.load(q)
    base = run(H.load(q), False)
    rp, hr = base.measurements.r_peaks_samples or [], base.measurements.heart_rate_bpm or 0
    if len(rp) < 8 or not base.measurements.rhythm_regular or not 50 <= hr <= 110:
        return {"skipped": True}
    fs, x0, rr = sig.sampling_rate_hz, np.asarray(sig.signal, float), int(np.median(np.diff(rp)))
    if max(rp[0], x0.shape[1] - rp[-1], max(np.diff(rp))) > 1.3 * rr:
        return {"skipped": True}
    beats, r, out = [rp[0] - rr, *rp, rp[-1] + rr], np.random.default_rng(i), {}
    chest = [j for j, ln in enumerate(sig.lead_names) if ln.upper() in {"V1", "V2", "V3", "V4", "V5", "V6"}]
    leads = sorted(int(j) for j in r.choice(chest, 1 + i % 2, replace=False)) if noisy else []
    for mode in ("all", "first", "tail"):
        x = x0.copy()
        for j, p in enumerate(beats):
            if not (mode == "first" and j <= 1) and not (mode == "tail" and p < x.shape[1] - 4.6 * fs):
                N.erase(x, p - int(0.07 * fs), p + min(int(0.45 * fs), rr - int(0.24 * fs)), r)
        artefacts(x, leads, fs, r)
        for on in (False, True):
            s = H.load(q)
            s.signal = x.astype(np.float32)
            out[f"{mode} {'new' if on else 'old'}"] = N.answer(run(s, on))
    return {**out, "leads": leads}


def noisy(i: int, q: dict) -> dict:
    return erased(i, q, True)


def alarms(i: int, q: dict) -> dict:
    a, b = run(N.strip(q), False), run(N.strip(q), True)
    return {"old": N.answer(a), "new": N.answer(b), "same": N.whole(a) == N.whole(b)}


if __name__ == "__main__":
    k, n = map(int, sys.argv[1].split("/"))
    one = {"real": real, "erased": erased, "noisy": noisy, "alarms": alarms}[sys.argv[2]]
    todo = list(enumerate(json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))))
    with open(f"{sys.argv[4]}.{k}.jsonl", "w", encoding="utf-8") as f:
        for i, q in todo[k::n]:
            row = {a: b for a, b in q.items() if a != "path"}
            try:
                row.update(one(i, q))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:90]}"
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
