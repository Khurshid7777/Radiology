"""D439: check.py <k>/<n> <what> <list.json> <out>: the pipeline with the change ("new") and without it ("old").

what: real      every record; the old answer where the rule speaks and on every tenth record
      erased    records of pacemakers with the answer to every spike erased (at least five spikes, none 2.2 s after the last)
      monitor   Challenge 2015 recordings, whole, in windows of 10 s
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from cardiolens.config import load_app_config
from cardiolens.layer1_ingestion.checks import check_record
from cardiolens.layer3_measure.pacing import pacing_multilead_spike_times

_spec = importlib.util.spec_from_file_location("no_qrs_check", Path(__file__).resolve().parents[1] / "no_qrs_check" / "check.py")
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)
M, H, P = N.M, N.H, N.P
LIMITS = load_app_config().ingestion


def run(sig, on: bool):
    M.UNANSWERED = P.UNANSWERED = on
    return P.run_pipeline(sig, mode="A")


def answer(r) -> dict:
    return {**N.answer(r), "spikes": r.measurements.unanswered_spikes_s}


def pair(make, always: bool) -> dict:
    on = run(make(), True)
    spoke = on.measurements.unanswered_spikes_s is not None
    out = {"new": answer(on), "spoke": spoke}
    if spoke or always:
        off = run(make(), False)
        out.update(old=answer(off), same=N.whole(on) == N.whole(off))
    return out


def real(i: int, q: dict) -> dict:
    return pair(lambda: H.load(q), i % 10 == 0)


def unanswered(x: np.ndarray, spikes: np.ndarray, fs: float, r) -> np.ndarray:
    """The slow baseline of each lead with its own noise, and on it the spikes as they were (12 ms to both sides)."""
    from scipy.ndimage import median_filter, uniform_filter1d

    step, w, n = max(1, int(fs // 50)), int(0.012 * fs), x.shape[1]
    coarse = uniform_filter1d(median_filter(x[:, ::step], size=(1, int(1.2 * fs / step) | 1), mode="nearest"), int(0.6 * fs / step), axis=1)
    y = np.stack([np.interp(np.arange(n), np.arange(0, n, step), row) for row in coarse])
    line = y.copy()
    y += r.normal(0, 1, x.shape) * (np.median(np.abs(np.diff(x, axis=1)), axis=1) / 0.6745 / 1.41)[:, None]
    for s in spikes:
        a, b = max(0, s - w), min(n, s + w + 1)
        y[:, a:b] = x[:, a:b] - np.median(x[:, max(0, a - 6):a + 1], axis=1, keepdims=True) + line[:, a:b]
    return y


def erased(i: int, q: dict) -> dict:
    sig = H.load(q)
    fs, x = sig.sampling_rate_hz, np.nan_to_num(np.asarray(sig.signal, float))
    # the spikes by the site's older detector (D75), not by the rule under test: those it does not know would be left out
    spikes = np.array([round(t * fs) for t in pacing_multilead_spike_times(sig)], dtype=int)
    if len(spikes) < 5 or max(spikes[0], x.shape[1] - spikes[-1], np.diff(spikes).max()) > 2.2 * fs:
        return {"skipped": True}
    y = unanswered(x, spikes, fs, np.random.default_rng(i)).astype(np.float32)

    def make():
        s = H.load(q)
        s.signal = y.copy()
        return s
    return {**pair(make, True), "n": len(spikes)}


def monitor(i: int, q: dict) -> dict:
    import wfdb

    head = wfdb.rdheader(q["path"])
    windows, seen = [], 0
    for t in range(0, int(head.sig_len / head.fs) - 9, 5):
        sig = N.strip(q, t)
        try:
            check_record(sig, LIMITS)
        except ValueError:                       # a window the site refuses: no signal, too many missing samples
            continue
        seen += 1
        if M.unanswered_spikes(sig.signal, sig.sampling_rate_hz, sig.lead_names):
            windows.append({"at": t, **pair(lambda t=t: N.strip(q, t), True)})         # a failure here is the record's error
    return {"seen": seen, "windows": windows}


if __name__ == "__main__":
    k, n = map(int, sys.argv[1].split("/"))
    one = {"real": real, "erased": erased, "monitor": monitor}[sys.argv[2]]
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
