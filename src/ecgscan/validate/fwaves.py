"""SD-199: do the f waves (atrial fibrillation, 4-9 Hz) survive digitisation? Fidelity of the band, not a detector of atrial fibrillation (that is the
core's: ``cardiolens.layer3_measure.atrial`` and the rhythm rules)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


def band(x: np.ndarray, fs: float, lo: float = 4.0, hi: float = 9.0) -> np.ndarray:
    """The part of ``x`` between ``lo`` and ``hi`` Hz (zero-phase Butterworth, 4th order)."""
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x)


def fwave_fidelity(truth: np.ndarray, out: np.ndarray, fs: float, *, before_ms: float = 100.0, after_ms: float = 350.0,
                   min_samples: int = 300) -> dict | None:
    """``{"r_f", "slope", "rms_truth_uv", "rms_out_uv"}`` of the 4-9 Hz band of ``out`` against ``truth`` (mV, the same samples; NaN in
    ``out`` = unresolved), on the TP part of the record: the samples outside R - ``before_ms`` .. R + ``after_ms`` (the QRS, the ST segment and the T wave, whose own 4-9 Hz energy is not the f waves). ``slope`` is the regression of the output band on the true band."""
    g = np.asarray(truth, dtype=np.float64)
    d = np.asarray(out, dtype=np.float64)
    ok = np.isfinite(d)
    if g.size < int(2 * fs) or ok.mean() < 0.5:
        return None
    if not ok.all():
        d = d.copy()
        d[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), d[ok])
    dev = np.abs(g - np.median(g))
    keep = np.ones(g.size, bool)
    if float(dev.max()) > 0:
        pk, _ = find_peaks(dev, height=0.5 * float(dev.max()), distance=max(1, int(0.3 * fs)))
        pre, post = int(round(before_ms * fs / 1000.0)), int(round(after_ms * fs / 1000.0))
        for p in pk:
            keep[max(0, p - pre):p + post + 1] = False
    m = int(0.5 * fs)
    keep[:m] = False
    keep[-m:] = False
    keep &= ok
    if keep.sum() < min_samples:
        return None
    # The QRS is cut out and bridged by a straight line before filtering: its own 4-9 Hz energy would ring far into the TP segment.
    idx = np.flatnonzero(keep)
    g2, d2 = np.interp(np.arange(g.size), idx, g[idx]), np.interp(np.arange(g.size), idx, d[idx])
    bg, bd = band(g2, fs)[keep], band(d2, fs)[keep]
    sg = float(np.sqrt(np.mean(bg ** 2)))
    sd = float(np.sqrt(np.mean(bd ** 2)))
    if sg <= 0 or sd <= 0:
        return {"r_f": None, "slope": None, "rms_truth_uv": sg * 1000.0, "rms_out_uv": sd * 1000.0}
    r = float(np.corrcoef(bg, bd)[0, 1])
    return {"r_f": round(r, 3), "slope": round(float(np.sum(bg * bd) / np.sum(bg * bg)), 3),
            "rms_truth_uv": round(sg * 1000.0, 2), "rms_out_uv": round(sd * 1000.0, 2)}
