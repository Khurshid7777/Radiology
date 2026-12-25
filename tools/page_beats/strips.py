"""D421: ten-second records in a known pattern, put together of one record's own dominant beat and its own ventricular beat.

PTB-XL has no labelled ventricular runs; here the runs, couplets and late bigeminies are known by construction. The way is the
first reviewer's of D421. A record whose rules name no single ventricular beat gives no strip."""
import numpy as np
import scipy.signal as ss

from cardiolens.contracts.signal import SignalRepresentation

PATTERNS = {**{f"run3@{k}": "N" * k + "VVV" + "N" * 12 for k in (4, 6, 8)}, **{f"run5@{k}": "N" * k + "V" * 5 + "N" * 12 for k in range(2, 8)},
            **{f"couplet@{k}": "N" * k + "VV" + "N" * 12 for k in (3, 5, 7)}, **{f"bigeminy@{k}": "N" * k + "VN" * 6 for k in (6, 7, 8)},
            **{f"run5gap@{k}": "N" * k + "VVVwV" + "N" * 12 for k in (3, 5, 7)}, "trigeminy": "N" + "NNV" * 9, **{f"early@{k}": "N" * k + "n" + "N" * 12 for k in (4, 7)}}
STEP = {"NN": 0.80, "NV": 0.456, "VV": 0.38, "VN": 1.08, "Nn": 0.52, "nN": 0.904, "Vw": 0.75, "wV": 0.38}
# s, 75/min; n is an early beat of the normal shape, w a ventricular one after a step twice as long
BEFORE = {"N": 0.30, "n": 0.30, "V": 0.12, "w": 0.12}
AFTER = 0.50


def shapes(rec: SignalRepresentation, rp: np.ndarray, pvc: list[int]) -> dict | None:
    """The record's dominant beat (median of the beats in time, away from the ventricular ones) and its first ventricular beat."""
    fs = int(rec.sampling_rate_hz)
    x = ss.sosfiltfilt(ss.butter(2, 0.6 / (fs / 2), "high", output="sos"),
                       rec.signal - np.median(rec.signal, axis=1, keepdims=True), axis=1)
    inside = [i for i in range(len(rp)) if rp[i] >= BEFORE["N"] * fs and rp[i] + AFTER * fs < x.shape[1]]
    rr, near = np.diff(rp), {i + d for i in pvc for d in (-1, 0, 1)}
    own = [i for i in inside if 0 < i < len(rp) - 1 and i not in near and rr[i - 1] > 0.9 * np.median(rr)]
    odd = [i for i in pvc if i in inside]
    if len(rp) < 7 or len(own) < 3 or not odd:
        return None
    cut = lambda i, k: x[:, rp[i] - int(BEFORE[k] * fs):rp[i] + int(AFTER * fs)]
    return {"N": np.median([cut(i, "N") for i in own], axis=0), "V": cut(odd[0], "V")}


def strip(rec: SignalRepresentation, beat: dict, pattern: str, seed: int) -> SignalRepresentation:
    fs, rng, dur = int(rec.sampling_rate_hz), np.random.default_rng(seed), 10.0
    t, at = 0.45, []
    for k, kind in enumerate(pattern):
        t += STEP[pattern[k - 1] + kind] + rng.normal(0, 0.012) if k else 0.0
        if t > dur - 0.25:
            break
        at.append((int(t * fs), kind))
    x = rng.normal(0, 8.0, (len(rec.lead_names), int(dur * fs)))
    for k, (r, kind) in enumerate(at):
        w = beat["V" if kind in "Vw" else "N"]
        start = r - int(BEFORE[kind] * fs)
        first = max(start, at[k - 1][0] + int(0.16 * fs)) if k else max(start, 0)          # an early P is lost in the T before it
        last = min(start + w.shape[1], x.shape[1])
        if k + 1 < len(at):
            last = min(last, at[k + 1][0] - int((0.12 if at[k + 1][1] in "Vw" else 0.02) * fs))
        ramp = np.minimum(1, np.minimum(np.arange(1, last - first + 1), np.arange(last - first, 0, -1)) / (0.03 * fs))
        x[:, first:last] += w[:, first - start:last - start] * ramp
    return SignalRepresentation(signal=x.astype(np.float32), sampling_rate_hz=float(fs), lead_names=list(rec.lead_names),
                                duration_s=dur, source="synthetic")
