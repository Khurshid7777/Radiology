"""SD-196: is the ST level of this scan to be trusted? From the scanner's own output only (no truth).

A correctly read ECG keeps its ST level, measured against the isoline of the same beat, steady from beat to beat (within the noise);
a distorted trace (a crumpled sheet, a lost lead, a stained stretch) does not. Together with the lead coverage and the scanner's own
consistency warnings this gives one warning, ``ST_UNRELIABLE`` (never a change of the status or of the numbers).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ecgscan.contract import ScanResult, Trace

# LIMB_LEADS_INCONSISTENT is not here (version 2, SD-196): it speaks of the limb leads adding up, fires on compressed copies whose ST is
# right, and is no sign of a wandering ST level.
BAD_WARNINGS = ("LEAD_INCOHERENT", "BEATS_INCONSISTENT", "LEAD_INCOMPLETE", "TRACE_GAPS", "RHYTHM_INCONSISTENT")


def st_scatter_uv(samples_mv: np.ndarray, fs: float, *, st_ms=(80.0, 120.0), base_ms=(-70.0, -45.0), min_beats: int = 3
                  ) -> tuple[float | None, int]:
    """Beat-to-beat scatter (microvolts) of the ST level against the isoline, from the trace itself: R peaks of the trace,
    per beat median(ST window) - median(isoline window), the median absolute deviation of those levels from their median."""
    x = np.asarray(samples_mv, dtype=np.float64)
    ok = np.isfinite(x)
    if ok.sum() < 0.5 * x.size or x.size < int(0.8 * fs):
        return None, 0
    dev = np.abs(x - np.nanmedian(x))
    top = float(np.nanmax(np.where(ok, dev, 0.0)))
    if top <= 0:
        return None, 0
    pk, _ = find_peaks(np.where(ok, dev, 0.0), height=0.5 * top, distance=max(1, int(0.3 * fs)))
    a0, a1 = (int(round(v * fs / 1000.0)) for v in st_ms)
    b0, b1 = (int(round(v * fs / 1000.0)) for v in base_ms)
    levels = []
    for p in pk:
        if p + b0 < 0 or p + a1 >= x.size:
            continue
        st, bs = x[p + a0:p + a1], x[p + b0:p + b1]
        if np.isfinite(st).sum() < 0.5 * len(st) or np.isfinite(bs).sum() < 0.5 * len(bs):
            continue
        levels.append(float(np.nanmedian(st)) - float(np.nanmedian(bs)))
    if len(levels) < min_beats:
        return None, len(levels)
    lv = np.asarray(levels)
    return float(np.median(np.abs(lv - np.median(lv)))) * 1000.0, len(levels)


def _traces(res: ScanResult) -> list[Trace]:
    return [*res.leads.values(), *res.rhythm]


def assess(res: ScanResult, cfg: dict | None = None) -> dict:
    """``{"reliable": bool | None, "scatter_uv", "coverage_med", "reasons": [...]}`` for a scan that was read (None: not rejected
    scans only, nothing to judge)."""
    cfg = cfg or {}
    min_cov = float(cfg.get("min_coverage", 0.90))
    max_scatter = float(cfg.get("max_scatter_uv", 25.0))
    if res.status == "rejected" or not _traces(res):
        return {"reliable": None, "scatter_uv": None, "coverage_med": None, "reasons": []}
    cov = [t.coverage for t in _traces(res) if t.coverage is not None]
    cov_med = float(np.median(cov)) if cov else None
    fs = res.sampling_rate_hz
    scat = [s for s, _ in (st_scatter_uv(np.array([np.nan if v is None else v for v in t.samples_mv]), fs) for t in _traces(res))
            if s is not None]
    scatter = float(np.median(scat)) if scat else None
    reasons = []
    if cov_med is not None and cov_med < min_cov:
        reasons.append("coverage")
    if scatter is not None and scatter > max_scatter:
        reasons.append("scatter")
    reasons += [w for w in BAD_WARNINGS if w in res.warnings]
    return {"reliable": not reasons, "scatter_uv": None if scatter is None else round(scatter, 1),
            "coverage_med": None if cov_med is None else round(cov_med, 3), "reasons": reasons}
