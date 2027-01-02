"""Ventricular fibrillation / flutter from the raw signal (D204).

VF has no QRS complexes, so a detector that first looks for R peaks misses it — on a VF strip the
pipeline used to say "no ECG signal" or nothing at all. VF is a continuous, nearly sinusoidal
oscillation at 3-9 Hz (ventricular flutter: a regular sine wave at ~4-5 Hz, VF: coarse to fine
irregular waves), with no isoelectric baseline. Per lead:

* dominant frequency of the 1-30 Hz band in 2.5-9.5 Hz;
* spectral concentration: share of the 1-30 Hz power within +-1 Hz of that peak and its harmonic;
* leakage (Kuo & Dillman 1978; Amann et al. 2005): a sinusoid of period T added to itself shifted
  by T/2 cancels — sum|x[n] + x[n - T/2]| / sum(|x[n]| + |x[n - T/2]|) is small for VF/VFL and
  close to 1 for a QRS train;
* amplitude: RMS of at least ``VF_RMS_MIN_UV`` (fine VF is >= ~100 µV peak to peak);
* crest factor: no spikes above the waves — atrial flutter with conducted QRS has F waves at
  4-5 Hz too, but its QRS stands well above them.

The record is VF when at least 70 % of its leads (and at least one) satisfy all five. Thresholds:
DECISIONS D204, chosen on MIT-BIH VFDB + CUDB 10-s windows and the 3 662 PTB-XL bench records.
"""

from __future__ import annotations

import numpy as np

VF_BAND_HZ = (2.5, 9.5)
VF_LEAKAGE_MAX = 0.5
VF_CONCENTRATION_MIN = 0.3
VF_RMS_MIN_UV = 60.0
VF_LEAD_SHARE_MIN = 0.7
VF_CREST_MAX = 4.5         # 99.5th percentile |x| / RMS: QRS spikes above flutter waves raise it


def lead_metrics(x: np.ndarray, fs: float) -> dict | None:
    """Dominant frequency, spectral concentration, leakage and RMS of one lead (µV)."""
    from scipy.signal import butter, filtfilt, welch

    x = np.asarray(x, dtype=np.float64)
    if x.size < int(4 * fs) or not np.isfinite(x).all():
        return None
    nyq = fs / 2.0
    b, a = butter(2, [1.0 / nyq, min(30.0, 0.45 * fs) / nyq], btype="band")
    y = filtfilt(b, a, x)
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms == 0:
        return None
    f, p = welch(y, fs=fs, nperseg=min(y.size, int(4 * fs)))
    band = (f >= 1.0) & (f <= 30.0)
    total = float(p[band].sum()) or 1e-12
    inband = (f >= VF_BAND_HZ[0]) & (f <= VF_BAND_HZ[1])
    if not inband.any():
        return None
    f_dom = float(f[inband][np.argmax(p[inband])])
    near = (np.abs(f - f_dom) <= 1.0) | (np.abs(f - 2 * f_dom) <= 1.0)
    conc = float(p[near & band].sum() / total)
    half = max(1, int(round(fs / f_dom / 2.0)))
    num = np.abs(y[half:] + y[:-half]).sum()
    den = (np.abs(y[half:]) + np.abs(y[:-half])).sum() or 1e-12
    crest = float(np.percentile(np.abs(y), 99.5) / rms)
    return {"f_dom": f_dom, "conc": conc, "leak": float(num / den), "rms": rms, "crest": crest}


def lead_is_vf(mt: dict | None) -> bool:
    return (mt is not None and mt["leak"] <= VF_LEAKAGE_MAX and mt["conc"] >= VF_CONCENTRATION_MIN
            and mt["rms"] >= VF_RMS_MIN_UV and mt["crest"] <= VF_CREST_MAX
            and VF_BAND_HZ[0] <= mt["f_dom"])


def detect_vf(signal: np.ndarray, fs: float) -> tuple[bool, list[dict | None]]:
    """(VF?, per-lead metrics) for a leads x samples array in µV."""
    mts = [lead_metrics(row, fs) for row in np.atleast_2d(signal)]
    usable = [m for m in mts if m is not None]
    if not usable:
        return False, mts
    hits = sum(lead_is_vf(m) for m in usable)
    return bool(hits >= 1 and hits / len(usable) >= VF_LEAD_SHARE_MIN), mts


VF_SOFT_SHARE_MIN = 0.5    # D281: same per-lead criteria, half the leads, only over AF / quality-gated windows


def vf_soft_share(mts: list[dict | None]) -> float:
    """Share of usable leads that meet the per-lead VF criteria (0 when none is usable)."""
    usable = [m for m in mts if m is not None]
    return sum(lead_is_vf(m) for m in usable) / len(usable) if usable else 0.0


VF_WINDOW_S, VF_WINDOW_STEP_S = 5.0, 2.5    # D454: a strip that falls into VF, or whose waves change, fails as a whole
VF_WINDOW_SHARE_MIN = 0.5


VF_WINDOW_MIN_BEATS = 4
VF_COMPLEX_MIN, VF_COMPLEX_ALIKE, VF_COMPLEX_HALF_S = 6, 0.90, 0.08


def vf_window(signal: np.ndarray, r_peaks_s, fs: float) -> float | None:
    """D454: the second from which half of the leads show VF waves for 5 s, and no even row of beats goes on in those 5 s. What the
    rhythm was before does not matter: a sinus rhythm of 90 that falls into VF has many even beats."""
    x = np.atleast_2d(signal)
    n, step = int(VF_WINDOW_S * fs), int(VF_WINDOW_STEP_S * fs)
    for a in range(0, x.shape[1] - n + 1, step):
        if (vf_soft_share(detect_vf(x[:, a:a + n], fs)[1]) >= VF_WINDOW_SHARE_MIN
                and not even_beats(here := [r for r in r_peaks_s if a / fs <= r < (a + n) / fs])
                and not same_beats(x, here, fs)):
            return a / fs
    return None


def same_beats(x: np.ndarray, r_peaks_s, fs: float) -> bool:
    """Six complexes and more, one like the other in all the leads together: atrial fibrillation with a bundle branch block has the
    slow waves of VF between its beats, but VF has no complex that comes back."""
    half = int(VF_COMPLEX_HALF_S * fs)
    at = [int(r * fs) for r in r_peaks_s if half <= int(r * fs) < x.shape[1] - half]
    if len(at) < VF_COMPLEX_MIN:
        return False
    seg = np.stack([x[:, r - half:r + half] for r in at]).astype(float)
    seg -= seg.mean(axis=2, keepdims=True)
    usual = np.median(seg, axis=0)
    alike = (seg * usual).sum(axis=(1, 2)) / (np.sqrt((seg * seg).sum(axis=(1, 2)) * (usual * usual).sum()) + 1e-9)
    return float(np.median(alike)) >= VF_COMPLEX_ALIKE


def even_beats(r_peaks_s) -> bool:
    """Four beats and more in an even row: a rhythm, not fibrillation."""
    rr = np.diff(np.sort(np.asarray(r_peaks_s, dtype=float)))
    return rr.size + 1 >= VF_WINDOW_MIN_BEATS and rr.mean() > 0 and float(rr.std() / rr.mean()) <= VF_HARMONIC_RR_CV_MAX


VF_HARMONIC_MIN_BEATS = 6     # D324: a regular R train ...
VF_HARMONIC_RR_CV_MAX = 0.08  # ... (RR spread at most this) ...
VF_HARMONIC_TOL_HZ = 0.25     # ... with the VF leads' dominant frequency at 2x or 3x the beat rate
VF_HARMONIC_FIRST = True      # D434: ... or at the rate itself, now that every beat of a 200-300/min tachycardia is found


def vf_is_harmonic(mts: list[dict | None], r_peaks, fs: float) -> bool:
    """D323/D324: the 'VF' waves are a harmonic of a regular beat train (regular wide tachycardia, flutter 2:1).

    Only the alarm's wording depends on it — the alarm itself stays (D323: the same pattern is true VT)."""
    rp = np.asarray(r_peaks if r_peaks is not None else [], dtype=float)
    f = [m["f_dom"] for m in mts if lead_is_vf(m)]
    if rp.size < VF_HARMONIC_MIN_BEATS or not f:
        return False
    rr = np.diff(np.sort(rp)) / fs
    if rr.mean() <= 0 or rr.std() / rr.mean() > VF_HARMONIC_RR_CV_MAX:
        return False
    fb, fv = 1.0 / float(np.median(rr)), float(np.median(f))
    return any(abs(fv - k * fb) <= VF_HARMONIC_TOL_HZ for k in ((1, 2, 3) if VF_HARMONIC_FIRST else (2, 3)))
