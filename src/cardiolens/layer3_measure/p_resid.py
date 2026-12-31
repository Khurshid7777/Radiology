"""P waves by the two-channel detector D366 (model C): the lead and the lead minus the record's median beat (D391).

The second channel removes what repeats with every beat (QRS, T, conducted P), so P waves that do not keep a fixed place
before the QRS — dissociated or blocked P — stand out. Used by the complete-AV-block rule D391/D392 and the AF check D393;
not a general P detector (D366). The model (models/p_detector/p_cnn_d366_c.onnx, 150 KB) was trained by
tools/p_detector/cnn_resid.py on open LUDB / QT Database records. Without onnxruntime or the model file
``p_train`` returns None and the rule does nothing.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from cardiolens.layer3_measure.atrial import template_subtract

MODEL = Path(__file__).resolve().parents[3] / "models" / "p_detector" / "p_cnn_d366_c.onnx"
FS = 500
THRESHOLD = 0.5          # D366 / D368
GRID_COVER = 0.7         # D368: share of the P-P grid points the detections must cover
MIN_REGION = 15          # samples (30 ms)
PRE_S, POST_S = 0.30, 0.55


@lru_cache(maxsize=1)
def _session():
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if not MODEL.exists():
        return None
    try:                     # a damaged model or an onnxruntime it does not suit: no rule, never a failed analysis
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        return ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])
    except Exception:
        return None


def available() -> bool:
    return _session() is not None


def _prep(x: np.ndarray, fs: float) -> np.ndarray:
    from scipy.signal import butter, filtfilt, resample_poly
    x = np.asarray(x, float)
    if int(round(fs)) != FS:
        x = resample_poly(x, FS, int(round(fs)))
    b, a = butter(2, [0.5 / (FS / 2), 40.0 / (FS / 2)], btype="band")
    y = filtfilt(b, a, x)
    s = 1.4826 * np.median(np.abs(y - np.median(y))) + 1e-6
    return (y / s).astype(np.float32)


def _residual(x: np.ndarray, rp: np.ndarray) -> np.ndarray:
    rp = rp[(rp >= 0) & (rp < x.size)]
    r = template_subtract(x, rp, FS, PRE_S, POST_S) if rp.size >= 3 else None
    return (x if r is None else r).astype(np.float32)


def grid_gate(d: np.ndarray, cov: float = GRID_COVER, tol_s: float = 0.06) -> np.ndarray:
    """Best regular P grid (P-P 0.40-1.50 s, any phase): the detections within ``tol_s`` of it are kept when they cover
    at least ``cov`` of the grid points between the first and last detection; otherwise none are kept (D366)."""
    d = np.sort(np.asarray(d, int))
    tol = tol_s * FS
    best, keep = 0.0, d[:0]
    for pp in np.arange(0.40, 1.50, 0.01) * FS:
        for a in d[: max(1, len(d) // 2)]:
            k = np.round((d - a) / pp)
            hit = np.abs(d - (a + k * pp)) <= tol
            if hit.sum() < 4:
                continue
            ks = np.unique(k[hit])
            c = len(ks) / (ks.max() - ks.min() + 1)
            score = len(ks) * c
            if c >= cov and score > best:
                best, keep = score, d[hit]
    return keep


def p_raw(x: np.ndarray, fs: float, rp500: np.ndarray) -> np.ndarray | None:
    """Every P detection of one lead (region centres, samples at 500 Hz), no grid; None if unavailable (D393)."""
    sess = _session()
    if sess is None or x is None or len(x) < int(2 * fs) or not np.isfinite(x).all():
        return None
    y = _prep(x, fs)
    two = np.stack([y, _residual(y, np.asarray(rp500, int))])
    try:
        logit = sess.run(None, {"x": two[None].astype(np.float32)})[0][0, 0]
    except Exception:
        return None
    on = (1.0 / (1.0 + np.exp(-logit))) >= THRESHOLD
    edges = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(int), [0]))))
    return np.array([(a + b) // 2 for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_REGION], int)


def p_train(x: np.ndarray, fs: float, rp500: np.ndarray) -> np.ndarray | None:
    """The regular P train of one lead, in samples at 500 Hz (``rp500``: R peaks at 500 Hz); None if unavailable."""
    raw = p_raw(x, fs, rp500)
    if raw is None:
        return None
    return grid_gate(raw) if len(raw) >= 3 else raw
