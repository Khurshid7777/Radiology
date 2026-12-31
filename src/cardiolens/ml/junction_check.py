"""Junctional rhythm on the median beat of the 12 leads (D433): a small network that only adds "possible junctional rhythm".

The rules read a P by its place before the QRS, and a retrograde P, or the T of the beat before, stands there as well: such
a rhythm was named sinus, or a first-degree AV block (D226, D325, D329). Averaging the beats takes the noise down, so that a
missing or inverted P shows. Input: the median beats of wpw_check from 480 ms before the R, above their own median (at a high
rate the window starts in the QRS before), once as they are and once enlarged for the P, the mask of the leads, the rate and
the spread of the RR. Trained by tools/junction_check/train.py on open Chapman / Ningbo records.
Without onnxruntime or the model file nothing is added.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from cardiolens.ml.wpw_check import MIN_CHEST, MIN_LEADS, median_beats

MODEL = Path(__file__).resolve().parents[3] / "models" / "junction_check" / "junction_check_d433.onnx"
BEFORE_S, AFTER_S, N = 0.48, 0.44, 230     # 250 Hz; 0.32 s before the R cut the P of a PR of 320 ms off
SCALE_UV, P_SCALE_UV, CLIP = 500.0, 60.0, 4.0
MIN_BEATS = 4                 # a median of fewer beats keeps the noise a P is lost in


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


def network_input(x: np.ndarray, mask: np.ndarray, rr_s: float, rr_cv: float) -> np.ndarray:
    """(1, 38, N) float32: the beats, the beats enlarged for the P, the masks, the rate and the spread of the RR."""
    m = np.asarray(mask, np.float32)[:, None]
    n = x.shape[1]
    x = x - np.median(x, axis=1, keepdims=True)
    row = np.array([[(60.0 / max(float(rr_s), 0.2) - 80.0) / 30.0], [min(float(rr_cv), 0.5) * 5.0]], np.float32)
    return np.concatenate([np.clip(x / SCALE_UV, -CLIP, CLIP) * m, np.clip(x / P_SCALE_UV, -CLIP, CLIP) * m,
                           np.repeat(m, n, axis=1), np.repeat(row, n, axis=1)]).astype(np.float32)[None]


def junctional_probability(sig, r_peaks) -> float | None:
    """P(junctional rhythm); None without the model, beats or leads enough."""
    ses = _session()
    if ses is None or len(r_peaks or []) < MIN_BEATS:
        return None
    x, mask = median_beats(sig, r_peaks, BEFORE_S, AFTER_S, N)
    if mask.sum() < MIN_LEADS or mask[6:].sum() < MIN_CHEST:
        return None
    rr = np.diff(np.asarray(r_peaks, float)) / float(sig.sampling_rate_hz)
    try:
        z = float(np.asarray(ses.run(None, {"x": network_input(x, mask, float(np.median(rr)),
                                                               float(rr.std() / rr.mean()))})[0]).ravel()[0])
    except Exception:    # a model that does not suit this onnxruntime: nothing added, the analysis goes on
        return None
    return float(1.0 / (1.0 + np.exp(-z)))
