"""SD-198: artefacts of the ECG itself (what the recorder wrote), measured on the scanner's output signal.

Four classes, each one number per lead and a page value (see ``docs/scanner/ARTIFACTS.md`` for the doctor's table):
drift of the isoline (``wander_ptp_mv``), muscle-like noise (``noise_rms_uv``), mains interference (``mains_uv`` and its ratio to the
neighbouring spectrum) and a step of the isoline from an electrode moving (``step_mv``). Warnings only: the status and the numbers of a scan are
never changed by them.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from ecgscan.contract import ScanResult, Trace

CODES = {"wander": "ECG_WANDER", "noise": "ECG_NOISE", "mains": "ECG_MAINS", "step": "ECG_STEP"}


def clean_trace(trace: Trace, min_coverage: float = 0.8) -> np.ndarray | None:
    """The trace as floats with its unresolved samples interpolated; None when too little of it was resolved."""
    x = np.array([np.nan if v is None else v for v in trace.samples_mv], dtype=np.float64)
    ok = np.isfinite(x)
    if x.size == 0 or ok.mean() < min_coverage:
        return None
    if not ok.all():
        x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    return x


def _r_mask(x: np.ndarray, fs: float, pad_ms: float = 100.0) -> np.ndarray:
    """True where the sample is far from every R peak (the QRS and its surroundings are left out)."""
    dev = np.abs(x - np.median(x))
    keep = np.ones(x.size, bool)
    if float(dev.max()) <= 0:
        return keep
    pk, _ = find_peaks(dev, height=0.5 * float(dev.max()), distance=max(1, int(0.3 * fs)))
    pad = int(round(pad_ms * fs / 1000.0))
    for p in pk:
        keep[max(0, p - pad):p + pad + 1] = False
    return keep


def wander_ptp_mv(x: np.ndarray, fs: float, *, min_s: float = 4.0, cutoff_hz: float = 0.5) -> float | None:
    """Peak-to-peak (mV) of the part of the trace slower than ``cutoff_hz``; the first and last second are left out (filter edges)."""
    if x.size < min_s * fs:
        return None
    low = sosfiltfilt(butter(2, cutoff_hz, btype="low", fs=fs, output="sos"), x)
    m = int(fs)
    mid = low[m:-m] if low.size > 2 * m + 10 else low
    return float(mid.max() - mid.min())


def noise_rms_uv(x: np.ndarray, fs: float, *, min_s: float = 2.0, above_hz: float = 25.0) -> float | None:
    """RMS (microvolts) of the part faster than ``above_hz``, outside +-100 ms around the R peaks."""
    if x.size < min_s * fs:
        return None
    hi = sosfiltfilt(butter(4, above_hz, btype="high", fs=fs, output="sos"), x)
    keep = _r_mask(x, fs)
    keep[: int(0.2 * fs)] = False
    keep[-int(0.2 * fs):] = False
    if keep.sum() < 0.3 * x.size:
        return None
    return float(np.sqrt(np.mean(hi[keep] ** 2))) * 1000.0


def _line_amp(x: np.ndarray, keep: np.ndarray, fs: float, hz: float) -> float:
    """Amplitude (same unit as ``x``) of a sine at ``hz`` fitted by least squares on the samples ``keep`` (outside the QRS)."""
    t = np.flatnonzero(keep) / fs
    a = np.column_stack([np.sin(2 * np.pi * hz * t), np.cos(2 * np.pi * hz * t)])
    coef, *_ = np.linalg.lstsq(a, x[keep], rcond=None)
    return float(np.hypot(coef[0], coef[1]))


def mains_uv(x: np.ndarray, fs: float, *, min_s: float = 2.0, lines=(50.0, 60.0)) -> tuple[float, float, float] | None:
    """(amplitude in microvolts, power ratio to the neighbouring frequencies, the line's Hz) of the stronger mains line, or None.
    The QRS (broad-band, it has energy at 50 Hz too) is left out; the line is a least-squares sine on what remains, compared with the
    same fit at the frequencies 35-70 Hz around it (not within 3 Hz of it)."""
    if x.size < min_s * fs or fs < 150:
        return None
    hi = sosfiltfilt(butter(4, 25.0, btype="high", fs=fs, output="sos"), x)
    keep = _r_mask(x, fs)
    keep[: int(0.2 * fs)] = False
    keep[-int(0.2 * fs):] = False
    if keep.sum() < 0.3 * x.size:
        return None
    best = None
    for hz in lines:
        around = [f for f in np.arange(35.0, 70.5, 1.5) if abs(f - hz) > 3.0 and abs(f - 50.0) > 3.0 and abs(f - 60.0) > 3.0]
        base = float(np.median([_line_amp(hi, keep, fs, f) ** 2 for f in around])) if around else 0.0
        amp = _line_amp(hi, keep, fs, hz)
        ratio = amp ** 2 / max(base, 1e-18)
        if best is None or amp > best[0]:
            best = (amp * 1000.0, ratio, hz)
    return best


def step_mv(x: np.ndarray, fs: float, *, base_ms=(-70.0, -45.0)) -> float | None:
    """The largest jump (mV) of the isoline between two consecutive beats: the level before each QRS (median of R-70..-45 ms) against
    the previous beat's. A T wave or an ST shift does not move it; an electrode moving does."""
    dev = np.abs(x - np.median(x))
    if float(dev.max()) <= 0 or x.size < 3 * fs:
        return None
    pk, _ = find_peaks(dev, height=0.5 * float(dev.max()), distance=max(1, int(0.3 * fs)))
    b0, b1 = (int(round(v * fs / 1000.0)) for v in base_ms)
    levels = [float(np.median(x[p + b0:p + b1])) for p in pk if p + b0 >= 0]
    if len(levels) < 3:
        return None
    return float(np.max(np.abs(np.diff(levels))))


def measure(res: ScanResult) -> dict:
    """The four numbers for the whole scan: wander / noise / mains by the median over the traces that can be judged, step by the largest."""
    fs = res.sampling_rate_hz
    w, nz, mn, mr, st = [], [], [], [], []
    for trace in [*res.leads.values(), *res.rhythm]:
        x = clean_trace(trace)
        if x is None:
            continue
        if (v := wander_ptp_mv(x, fs)) is not None:
            w.append(v)
        if (v := noise_rms_uv(x, fs)) is not None:
            nz.append(v)
        if (m := mains_uv(x, fs)) is not None:
            mn.append(m[0])
            mr.append(m[1])
        if (v := step_mv(x, fs)) is not None:
            st.append(v)
    med = lambda v: None if not v else round(float(np.median(v)), 3)
    return {"wander_ptp_mv": med(w), "noise_rms_uv": med(nz), "mains_uv": med(mn), "mains_ratio": med(mr),
            "step_mv": None if not st else round(float(max(st)), 3)}


def assess(res: ScanResult, cfg: dict | None = None) -> dict:
    """``{"values": measure(res), "codes": [...]}``: the artefact classes this scan shows (a rejected scan shows none)."""
    cfg = cfg or {}
    if res.status == "rejected":
        return {"values": {}, "codes": []}
    v = measure(res)
    codes = []
    if v["wander_ptp_mv"] is not None and v["wander_ptp_mv"] >= float(cfg.get("wander_mv", 0.30)):
        codes.append(CODES["wander"])
    if v["noise_rms_uv"] is not None and v["noise_rms_uv"] >= float(cfg.get("noise_uv", 40.0)):
        codes.append(CODES["noise"])
    if (v["mains_uv"] is not None and v["mains_uv"] >= float(cfg.get("mains_uv", 30.0))
            and v["mains_ratio"] is not None and v["mains_ratio"] >= float(cfg.get("mains_ratio", 20.0))):
        codes.append(CODES["mains"])
    if v["step_mv"] is not None and v["step_mv"] >= float(cfg.get("step_mv", 0.30)):
        codes.append(CODES["step"])
    return {"values": v, "codes": codes}
