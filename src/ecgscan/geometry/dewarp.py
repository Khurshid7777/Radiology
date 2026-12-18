"""Local de-warping of a rectified page from its own grid (SD-204 step 2).

Rectification fits one perspective + scale to the whole sheet. A crumpled or curved sheet keeps a smooth
local displacement on top of it: the 5-mm lines lie a fraction of a millimetre off their lattice and
drift along the sheet. That drift is measured here from the *phase* of the 5-mm line family in
overlapping blocks (vertical lines give the x displacement, horizontal lines the y one), smoothed, and
undone by one remap. It does nothing when the measured drift is small (a flat page is untouched) or
when the grid is not seen well enough in enough blocks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Dewarp:
    applied: bool
    drift_mm: float          # 95th percentile of the measured displacement, mm
    valid: float             # share of blocks in which the grid phase could be read
    bgr: np.ndarray


def _grid_channel(bgr: np.ndarray) -> np.ndarray:
    f = bgr.astype(np.float32)
    chroma = f.max(axis=2) - f.min(axis=2)
    if np.percentile(chroma, 99) >= 25:
        return chroma
    grey = f.mean(axis=2)
    return np.minimum(255.0 - grey, 60.0)


def _phase_field(q: np.ndarray, period: float, block: int, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(dx, dy, weight, centres): per block the displacement of the line families in px, wrapped to
    +-period/2 around the sheet's own median phase; weight 0 where the grid is not seen."""
    h, w = q.shape
    ys = list(range(0, max(1, h - block + 1), stride))
    xs = list(range(0, max(1, w - block + 1), stride))
    ph = np.zeros((2, len(ys), len(xs)), np.complex128)
    amp = np.zeros((2, len(ys), len(xs)))
    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            sub = q[y0:y0 + block, x0:x0 + block]
            col, row = sub.mean(axis=0), sub.mean(axis=1)
            for k, (prof, o) in enumerate(((col, x0), (row, y0))):
                p = prof - prof.mean()
                z = np.sum(p * np.exp(-2j * np.pi * (np.arange(len(p)) + o) / period))
                amp[k, iy, ix] = abs(z) / max(1e-9, len(p))
                ph[k, iy, ix] = z / abs(z) if abs(z) > 0 else 0
    out = np.zeros((2, len(ys), len(xs)))
    wt = np.zeros((2, len(ys), len(xs)))
    for k in range(2):
        a = amp[k]
        ok = a >= 0.4 * np.median(a[a > 0]) if (a > 0).any() else np.zeros_like(a, bool)
        ref = np.angle(np.sum(ph[k][ok] * a[ok])) if ok.any() else 0.0
        d = -np.angle(ph[k] * np.exp(-1j * ref)) * period / (2 * np.pi)     # >0: the lines lie further along the axis
        out[k], wt[k] = d, ok.astype(float)
    cy = np.array(ys) + block / 2
    cx = np.array(xs) + block / 2
    return out[0], out[1], wt, np.stack([np.repeat(cy[:, None], len(xs), 1), np.repeat(cx[None], len(ys), 0)])


def _smooth_up(f: np.ndarray, wt: np.ndarray, shape: tuple[int, int], centres: np.ndarray, sigma_blocks: float) -> np.ndarray:
    import cv2

    num = cv2.GaussianBlur((f * wt).astype(np.float32), (0, 0), sigma_blocks)
    den = cv2.GaussianBlur(wt.astype(np.float32), (0, 0), sigma_blocks)
    g = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0).astype(np.float32)
    # place the block-centre grid on the full image: bilinear between centres, edge-held outside
    cy, cx = centres[0][:, 0], centres[1][0]
    h, w = shape
    ys = np.clip(np.interp(np.arange(h), cy, np.arange(len(cy))), 0, len(cy) - 1).astype(np.float32)
    xs = np.clip(np.interp(np.arange(w), cx, np.arange(len(cx))), 0, len(cx) - 1).astype(np.float32)
    mx, my = np.meshgrid(xs, ys)
    return cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def measure(bgr: np.ndarray, ppm: float, *, block_mm: float = 15.0, stride_mm: float = 5.0,
            sigma_blocks: float = 1.0) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(dx, dy, drift_mm, valid): the displacement fields in px on the full image and their summary."""
    period = 5.0 * ppm
    block = int(round(block_mm * ppm))
    stride = max(1, int(round(stride_mm * ppm)))
    q = _grid_channel(bgr)
    dx, dy, wt, centres = _phase_field(q, period, block, stride)
    shape = q.shape
    fx = _smooth_up(dx, wt[0], shape, centres, sigma_blocks)
    fy = _smooth_up(dy, wt[1], shape, centres, sigma_blocks)
    valid = float(min(wt[0].mean(), wt[1].mean()))
    mag = np.hypot(fx, fy)
    return fx, fy, float(np.percentile(mag, 95) / ppm), valid


def dewarp(bgr: np.ndarray, ppm: float, *, min_drift_mm: float = 0.5, min_valid: float = 0.5,
           max_drift_mm: float = 2.0, **kw) -> Dewarp:
    """Undo the measured local drift when it is at least ``min_drift_mm`` (and at most ``max_drift_mm``:
    a larger measure is a grid read wrongly, not a fold) and the grid was read in ``min_valid`` of the blocks."""
    import cv2

    fx, fy, drift, valid = measure(bgr, ppm, **kw)
    if valid < min_valid or drift < min_drift_mm or drift > max_drift_mm:
        return Dewarp(False, drift, valid, bgr)
    h, w = bgr.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(bgr, xx + fx, yy + fy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Dewarp(True, drift, valid, out)
