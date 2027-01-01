"""Atrial and other supraventricular tachycardias against the rest (D431). The line it was to add ("possible, check the P") was not
accepted and is off; D445 asks it about an SVT the rules have named by the rate.

The rules name a regular narrow tachycardia of 130/min and more; a slower one, and most atrial tachycardias, were read as a
sinus tachycardia. Same input as ``af_check``: 12 leads x 10 s at 100 Hz and a mask of where each lead is printed. Trained by
tools/svt_check/train.py on open Chapman / Ningbo, CPSC-2018 and PTB-XL records. Without onnxruntime or the model file
nothing is added.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from cardiolens.ml.af_check import network_input

MODEL = Path(__file__).resolve().parents[3] / "models" / "svt_check" / "svt_check_d431.onnx"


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


def svt_probability(sig) -> float | None:
    """P(a supraventricular tachycardia that is not sinus), the highest over the 10-s windows; None when it cannot be read."""
    ses = _session()
    x = network_input(sig) if ses is not None else None
    if x is None:
        return None
    try:
        z = np.asarray(ses.run(None, {"x": x})[0], float).ravel()
    except Exception:
        return None
    return float(np.max(1.0 / (1.0 + np.exp(-z))))
