"""Second look at a named atrial fibrillation (D426): a small network over the 12 leads themselves.

It answers one question, "AF / flutter or not". Low, it makes a named AF a possible one (``pipeline._af_doubted_by_net``, D427; the
withdrawal of D426 is off); high, where neither was named, it adds a hint (``pipeline._af_missed_by_net``, D446). Input: 12 leads x 10 s at 100 Hz, 0.5-40 Hz, uV / 250, and a mask of
where each lead is printed (a page shows a lead for 2.5 or 5 s only). Trained by tools/af_check/train.py on open Chapman /
Ningbo and CPSC-2018 records. Without onnxruntime or the model file nothing is withdrawn.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[3] / "models" / "af_check" / "af_check_d426.onnx"
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
FS = 100
N = 1000                 # 10 s
RHYTHM_LEADS = ("II", "V1")
MIN_S = 5.0              # one of them must show at least this: on other leads alone the network loses true AF (III: 9 %)
MIN_FS = 50              # Hz; below it there is no P wave to see
FLAT_UV = 20.0           # peak to peak below this: a lead that is off
SCALE_UV, CLIP = 250.0, 8.0


@lru_cache(maxsize=1)
def _session():
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if not MODEL.exists():
        return None
    try:                 # a damaged model or an onnxruntime it does not suit: nothing withdrawn, never a failed analysis
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        return ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])
    except Exception:
        return None


def available() -> bool:
    return _session() is not None


def network_input(sig) -> np.ndarray | None:
    """(windows, 24, 1000) float32: scaled leads and masks, one window per 10 s; None when neither II nor V1 shows ``MIN_S``."""
    from scipy.signal import butter, resample_poly, sosfiltfilt

    fs = int(round(float(sig.sampling_rate_hz)))
    names = {n.upper(): n for n in sig.lead_names}
    printed = getattr(sig.provenance, "lead_windows", None) or {}
    if fs < MIN_FS:
        return None
    sos = butter(2, [0.5, min(40.0, 0.45 * fs)], "band", fs=fs, output="sos")     # a page can be read at 75 Hz
    total = int(np.ceil(sig.duration_s * FS))
    x, mask = np.zeros((12, max(total, N))), np.zeros((12, max(total, N)))
    for i, up in enumerate(LEADS):
        if up not in names:
            continue
        v = np.nan_to_num(np.asarray(sig.lead(names[up]), float))
        a, b = printed.get(names[up], (0.0, sig.duration_s))
        i0, i1 = max(0, int(a * fs)), min(v.size, int(b * fs))
        if i1 - i0 < fs or np.ptp(v[i0:i1]) < FLAT_UV:
            continue
        part = sosfiltfilt(sos, v[i0:i1] - np.median(v[i0:i1]))
        part = resample_poly(part, FS, fs)
        s = int(round(i0 * FS / fs))
        part = part[: x.shape[1] - s]
        x[i, s:s + part.size], mask[i, s:s + part.size] = part, 1.0
    if max(mask[LEADS.index(ln)].sum() for ln in RHYTHM_LEADS) < MIN_S * FS:
        return None
    x = np.clip(x / SCALE_UV, -CLIP, CLIP)
    last = x.shape[1] - N
    starts = sorted({*range(0, last + 1, N), last}) if last > 0 else [0]
    return np.stack([np.concatenate([x[:, s:s + N], mask[:, s:s + N]]) for s in starts]).astype(np.float32)


def af_net_probability(sig) -> float | None:
    """P(AF or flutter), the highest over the record's 10-s windows; None when it cannot be read."""
    ses = _session()
    x = network_input(sig) if ses is not None else None
    if x is None:
        return None
    try:
        z = np.asarray(ses.run(None, {"x": x})[0], float).ravel()
    except Exception:    # a model that does not suit this onnxruntime: the AF stays, the analysis goes on
        return None
    return float(np.max(1.0 / (1.0 + np.exp(-z))))
