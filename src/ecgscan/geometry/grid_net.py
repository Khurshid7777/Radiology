"""SD-194: the grid's pitch from a learned map of the grid lines (a separate small U-Net, ``models/grid_segmenter``).

Only a fallback for a page whose grid the pixel channels did not find (a grey, black or brown grid): the network's line
probability is read as an image of the grid (dark = line) by the same comb estimator as the pixel channels. The network was
trained at the working scale (about 10 px/mm), the photo's own scale is not known yet, so the photo is resized as if the sheet
were ``sheet_mm`` wide (an A4 landscape page with its margins); the pitch found is converted back to the photo's pixels.
Without the model (or with the switch off) nothing happens.
"""

from __future__ import annotations

import numpy as np

from ecgscan.geometry.grid import GridEstimate, estimate_grid

_SEGMENTERS: dict[tuple, object] = {}


def _segmenter(cfg: dict):
    from ecgscan.segmentation import OnnxSegmenter

    key = (cfg.get("model"), cfg.get("sha256"), cfg.get("tile", 1024), cfg.get("overlap", 32), cfg.get("threads"))
    seg = _SEGMENTERS.get(key)
    if seg is None:
        seg = OnnxSegmenter(key[0], tile=key[2], overlap=key[3], sha256=key[1], threads=key[4])
        ok, _why = seg.available()
        _SEGMENTERS[key] = seg if ok else False
        seg = _SEGMENTERS[key]
    return seg or None


def estimate_grid_from_net(bgr: np.ndarray, cfg: dict, *, probability=None) -> GridEstimate | None:
    """The grid estimate (in the pixels of ``bgr``) from the network's line map, or None (no model, no grid, or off).
    ``probability``: a callable ``(resized BGR) -> H×W line probability`` replacing the model (tests)."""
    import cv2

    if not cfg.get("enabled"):
        return None
    if probability is None:
        seg = _segmenter(cfg)
        if seg is None:
            return None
        probability = seg.probability
    h, w = bgr.shape[:2]
    k = float(cfg.get("target_long_px", 3000.0)) / max(h, w)
    small = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    prob = probability(np.ascontiguousarray(small))
    img = np.clip(255.0 * (1.0 - prob), 0, 255).astype(np.uint8)              # a line is dark, as ink on paper
    est = estimate_grid(img, min_px_per_mm=float(cfg.get("min_px_per_mm", 4.0)), max_px_per_mm=float(cfg.get("max_px_per_mm", 30.0)))
    if est is None or est.px_per_mm_x is None or est.px_per_mm_y is None:
        return None
    return GridEstimate(est.px_per_mm_x / k, est.px_per_mm_y / k, est.score_x, est.score_y, f"net:{est.channel}", est.confidence)


def net_accepts(est: GridEstimate | None, cfg: dict, floor: float) -> bool:
    """Is the network's estimate good enough to read the page by? Its comb confidence reaches ``floor``, or (SD-194, variant 2)
    both axes agree on the pitch within ``accept_agree`` and neither comb score is under ``accept_min_score``."""
    if est is None or est.px_per_mm is None:
        return False
    if est.confidence >= floor:
        return True
    tol, low = cfg.get("accept_agree"), cfg.get("accept_min_score")
    if tol is None or low is None or est.px_per_mm_x is None or est.px_per_mm_y is None:
        return False
    return (abs(est.px_per_mm_x - est.px_per_mm_y) <= float(tol) * max(est.px_per_mm_x, est.px_per_mm_y)
            and min(est.score_x, est.score_y) >= float(low))
