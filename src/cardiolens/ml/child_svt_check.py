"""Supraventricular tachycardia of a child against a fast sinus rhythm (D441): the network of D431, trained further on children.

Same input as ``af_check``: 12 leads x 10 s at 100 Hz and a mask of the leads there are (nine of them in part of the children).
Trained by tools/child_svt_check/train.py on open records with patients of odd numbers: ZZU-pECG (labels of ECG physicians) and
the Leipzig Heart Center database (AVNRT / AVRT during an electrophysiological study). Without onnxruntime or the model file
nothing is named.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from cardiolens.ml.af_check import network_input

MODEL = Path(__file__).resolve().parents[3] / "models" / "child_svt_check" / "child_svt_d441.onnx"
WINDOWS = 4          # the first 40 s: a longer recording may hold the end of an attack


@lru_cache(maxsize=1)
def _session():
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if not MODEL.exists():
        return None
    try:                 # a damaged model or an onnxruntime it does not suit: nothing named, never a failed analysis
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        return ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])
    except Exception:
        return None


def child_svt_score(sig) -> float | None:
    """Log-odds of a supraventricular tachycardia, the mean over the 10-s windows; None when it cannot be read."""
    ses = _session()
    x = network_input(sig) if ses is not None else None
    if x is None:
        return None
    try:
        z = float(np.mean(np.asarray(ses.run(None, {"x": x[:WINDOWS]})[0], float)))
    except Exception:
        return None
    return z if np.isfinite(z) else None
