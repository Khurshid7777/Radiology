"""Pre-excitation (WPW) on the median beat of the 12 leads (D429): a small network that only adds "possible WPW, check".

The delta-wave rule (rules._conduction_findings) needs a slurred start in the median lead and is silent when V1 ends
positive, so a pre-excited beat with a tall R in V1 was named a right bundle-branch block or nothing at all (66 of 149
labelled records named). Input: the median beat of each lead, -320 ... +440 ms around the R peak at 250 Hz, uV / 500, and
a mask of the leads that have one. Trained by tools/wpw_check/train.py on open Chapman / Ningbo, PTB-XL and Georgia
records. Without onnxruntime or the model file nothing is added.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[3] / "models" / "wpw_check" / "wpw_check_d429.onnx"
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
BEFORE_S, AFTER_S, REST_S = 0.32, 0.44, 0.08
N = 190                  # samples of a beat: 250 Hz
FLAT_UV = 20.0           # peak to peak below this: a lead that is off
MIN_LEADS, MIN_CHEST = 6, 3   # leads with a beat; on the limb leads alone the false calls tripled (12 for 4 of 1474)
SCALE_UV, CLIP = 500.0, 8.0


@lru_cache(maxsize=1)
def _session():
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if not MODEL.exists():
        return None
    try:                 # a damaged model or an onnxruntime it does not suit: nothing added, never a failed analysis
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        return ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])
    except Exception:
        return None


def median_beats(sig, r_peaks, before_s: float = BEFORE_S, after_s: float = AFTER_S,
                 n: int = N) -> tuple[np.ndarray, np.ndarray]:
    """(12, n) uV above the start of the beat, and the mask of the leads with a whole beat inside what the page prints."""
    fs = float(sig.sampling_rate_hz)
    a, b = int(before_s * fs), int(after_s * fs)
    names = {name.upper(): name for name in sig.lead_names}
    printed = getattr(sig.provenance, "lead_windows", None) or {}
    x, mask = np.zeros((12, n), np.float32), np.zeros(12, np.float32)
    for i, up in enumerate(LEADS):
        if up not in names:
            continue
        v = np.nan_to_num(np.asarray(sig.lead(names[up]), float))
        w = printed.get(names[up])
        lo, hi = (0, v.size) if not w else (int(w[0] * fs), min(v.size, int(w[1] * fs)))
        beats = [v[p - a:p + b] for p in r_peaks if p - a >= lo and p + b <= hi]
        if not beats or np.ptp(v[lo:hi]) < FLAT_UV:
            continue
        beat = np.median(beats, axis=0)
        beat = beat - np.median(beat[:max(1, int(REST_S * fs))])
        x[i] = np.interp(np.linspace(0, a + b - 1, n), np.arange(a + b), beat)
        mask[i] = 1.0
    return x, mask


def network_input(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(1, 24, N) float32: the scaled beats and the masks."""
    return np.concatenate([np.clip(x / SCALE_UV, -CLIP, CLIP) * mask[:, None],
                           np.repeat(mask[:, None], N, axis=1)]).astype(np.float32)[None]


def wpw_probability(sig, r_peaks) -> float | None:
    """P(pre-excitation) on the median beat; None without the model, beats or leads enough."""
    ses = _session()
    if ses is None or len(r_peaks or []) < 2:
        return None
    x, mask = median_beats(sig, r_peaks)
    if mask.sum() < MIN_LEADS or mask[6:].sum() < MIN_CHEST:
        return None
    try:
        z = float(np.asarray(ses.run(None, {"x": network_input(x, mask)})[0]).ravel()[0])
    except Exception:    # a model that does not suit this onnxruntime: nothing added, the analysis goes on
        return None
    return float(1.0 / (1.0 + np.exp(-z)))
