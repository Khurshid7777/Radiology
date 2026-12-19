"""Re-reading a weak page with small variations of the input (SD-203 B).

A page whose first reading carries ``LIMB_LEADS_INCONSISTENT`` or ``TRACE_GAPS`` is read again on
copies with a slightly different scale and contrast; of the readings the most *consistent* one
(the one that has a close partner among the other readings; a first reading with none is the odd one out) is kept. There is no truth in
the field, so nothing is chosen "by r": a variant wins only when the readings agree with it more
than with the first one and enough readings agree at all. Off by default (``reread.enabled``).
"""
from __future__ import annotations

import numpy as np

from ecgscan.contract.models import ScanResult


def _trace(res: ScanResult, lead: str) -> np.ndarray | None:
    t = res.leads.get(lead)
    return None if t is None else t.array()


def agreement(a: ScanResult, b: ScanResult) -> float | None:
    """Mean Pearson correlation of the leads both readings have (over their common length, NaN-safe);
    None when they share fewer than three leads."""
    rs = []
    for lead in sorted(set(a.leads) & set(b.leads)):
        x, y = _trace(a, lead), _trace(b, lead)
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        ok = ~(np.isnan(x) | np.isnan(y))
        if ok.sum() < 100:
            continue
        x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
        d = float(np.sqrt((x * x).sum() * (y * y).sum()))
        if d > 0:
            rs.append(float((x * y).sum() / d))
    return float(np.mean(rs)) if len(rs) >= 3 else None


def choose(readings: list[ScanResult], *, min_agreement: float, margin: float) -> int:
    """Index of the reading to keep (0 = the first one). A reading's score is its agreement with its
    closest partner. A variant replaces the first reading only if the first one has no close partner
    (its score is lower than the variant's by ``margin``) while the variant's score is at least
    ``min_agreement``: the first reading is the odd one out of a consistent pair. Otherwise 0."""
    n = len(readings)
    if n < 3:
        return 0                                  # two readings cannot tell which is the odd one
    score: list[float] = []
    for i in range(n):
        vals = [agreement(readings[i], readings[j]) for j in range(n) if j != i]
        vals = [v for v in vals if v is not None]
        score.append(max(vals) if vals else -1.0)
    best = int(np.argmax(score))
    if best != 0 and score[best] >= min_agreement and score[best] - score[0] >= margin:
        return best
    return 0


def vary(bgr: np.ndarray, scale: float, gamma: float) -> np.ndarray:
    """A copy at ``scale`` of the size, brightness curve ``gamma`` (>1 darker mid-tones)."""
    import cv2

    out = bgr
    if abs(scale - 1.0) > 1e-6:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if abs(gamma - 1.0) > 1e-6:
        lut = (255.0 * (np.arange(256) / 255.0) ** gamma).clip(0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
    return out
