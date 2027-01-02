"""Grid pitch (px per mm) from the paper's 1-mm / 5-mm lattice (TZ §5.3).

The legacy estimator (``cardiolens...digitize.estimate_grid_pitch``) picks the
strongest autocorrelation peak and on photos often lands on a harmonic: 6 instead
of 12 px/mm, or 4 / 8 (M1, SD-022). Here the ECG grid's own structure decides:
the image is periodic with the *major* period M = 5 * pitch, so its spectrum has
teeth at every k / M. For a candidate pitch the comb score is the mean spectral
magnitude on the teeth minus the mean half-way between them:

* the true pitch: teeth on harmonics, half-way points empty -> high;
* half the pitch (6 vs 12): half-way points land on the true odd harmonics -> penalised;
* double / 2/3 / 3/2 pitch: many teeth fall between harmonics -> lower mean.

The grid is taken from the chroma channel (max - min of BGR: a coloured grid on
white paper, the black trace and the paper itself have ~0 chroma) and, for a grey
grid, from the inverted brightness; the channel with the better comb wins.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GridEstimate:
    px_per_mm_x: float | None
    px_per_mm_y: float | None
    score_x: float
    score_y: float
    channel: str
    confidence: float

    @property
    def px_per_mm(self) -> float | None:
        if self.px_per_mm_x is None or self.px_per_mm_y is None:
            return None
        return float(np.sqrt(self.px_per_mm_x * self.px_per_mm_y))


def _sampled(img: np.ndarray, axis: int, max_lines: int = 400) -> np.ndarray:
    """Every k-th row (axis 1: profiles along x) or column (axis 0), before any colour maths:
    the channel conversion of a full 12 Mpx frame cost seconds per call."""
    if axis == 1:
        return img[:: max(1, img.shape[0] // max_lines)]
    return np.swapaxes(img[:, :: max(1, img.shape[1] // max_lines)], 0, 1)


def _channels(img: np.ndarray) -> dict[str, np.ndarray]:
    if img.ndim == 2:
        return {"gray": 255.0 - img.astype(np.float32)}
    import cv2

    # The same values as max - min and the mean over float32 channels, in integer maths
    # first: ~35x faster, 1.3 s of a 10-s scan went here (SD-060).
    b, g, r = cv2.split(np.ascontiguousarray(img))
    chroma = cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r)).astype(np.float32)
    total = b.astype(np.uint16) + g + r
    return {"chroma": chroma, "gray": 255.0 - total.astype(np.float32) / np.float32(3.0)}


def mask_coloured_trace(lines: dict[str, np.ndarray]) -> bool:
    """SD-180: take a coloured trace out of the chroma channel (in place; True when it did). A blue, green or red stroke is
    far more saturated than the grid (chroma p99.5 87-133 against a p90 of 29) and its JPEG colour bleeds into the pixels
    beside it, so the grid's comb was lost in it (the trace's own period won, or none). The trace is the pixels that are
    both far above the page's usual chroma (``TRACE_TAIL`` x its p90) and dark (mean of B, G, R below ``TRACE_DARK``): the
    grid's lines, the 5-mm ones of a clean scan too (orange: chroma 120), are saturated but light, and the dark desk beside
    the sheet is not coloured. Those pixels, widened ``TRACE_PAD_PX`` along the line, get the page's median chroma. A page
    with fewer than ``TRACE_MIN_PIXELS`` of them (a black trace, a plain grid) is not touched at all."""
    import cv2

    chroma, darkness = lines["chroma"], lines["gray"]               # gray = 255 - mean(B, G, R)
    level = TRACE_TAIL * max(float(np.percentile(chroma, 90.0)), 1.0)
    stroke = (chroma > level) & (darkness > 255.0 - TRACE_DARK)
    n = int(stroke.sum())
    if n < TRACE_MIN_PIXELS or not TRACE_SHARE_MIN <= n / stroke.size <= TRACE_SHARE_MAX:
        return False                         # SD-181: a trace is thin; a big dark coloured area (a desk) is not
    wide = cv2.dilate(stroke.astype(np.uint8), np.ones((1, 2 * TRACE_PAD_PX + 1), np.uint8)) > 0
    lines["chroma"] = np.where(wide, np.float32(np.median(chroma)), chroma)
    return True


def _spectrum(ch: np.ndarray, axis: int, max_rows: int = 400) -> np.ndarray:
    """Mean |FFT| of the detrended profiles along ``axis`` (phase-free, perspective-tolerant)."""
    a = ch if axis == 1 else ch.T
    step = max(1, a.shape[0] // max_rows)
    rows = a[::step].astype(np.float64)
    rows = rows - rows.mean(axis=1, keepdims=True)
    win = np.hanning(rows.shape[1])
    return np.abs(np.fft.rfft(rows * win, axis=1)).mean(axis=0)


def _sample(spec: np.ndarray, n: int, freq: float, tol_bins: float) -> float:
    """Max magnitude within ±tol bins of ``freq`` (cycles/px)."""
    b = freq * n
    lo, hi = int(np.floor(b - tol_bins)), int(np.ceil(b + tol_bins)) + 1
    lo, hi = max(1, lo), min(len(spec), hi)
    return float(spec[lo:hi].max()) if hi > lo else 0.0


def comb_score(spec: np.ndarray, n: int, pitch_px: float, *, max_k: int = 12, rel_tol: float = 0.01) -> float:
    major = 5.0 * pitch_px
    teeth, gaps = [], []
    for k in range(1, max_k + 1):
        f = k / major
        if f >= 0.5:
            break
        tol = max(1.0, rel_tol * f * n)               # perspective spreads high harmonics
        teeth.append(_sample(spec, n, f, tol))
        gaps.append(_sample(spec, n, (k - 0.5) / major, tol))
    if len(teeth) < 3:
        return 0.0
    base = float(np.median(spec[1:])) + 1e-9
    return (float(np.mean(teeth)) - float(np.mean(gaps))) / base


_WIDTHS = (3, 5, 9, 17, 33)


def _maxed(spec: np.ndarray) -> dict[int, np.ndarray]:
    from scipy.ndimage import maximum_filter1d

    return {w: maximum_filter1d(spec, size=w, mode="nearest") for w in _WIDTHS}


def comb_scores(spec: np.ndarray, n: int, pitches: np.ndarray, *, max_k: int = 12, rel_tol: float = 0.01,
                maxed: dict[int, np.ndarray] | None = None, explained: bool = True, minor: bool = True) -> np.ndarray:
    """Vectorised ``comb_score`` for many candidate pitches (same definition). ``minor=False``:
    the 1-mm lines are not asked for (a messenger copy has lost them, SD-074)."""
    maxed = maxed or _maxed(spec)
    p = np.asarray(pitches, dtype=np.float64)[:, None]
    k = np.arange(1, max_k + 1, dtype=np.float64)[None, :]
    f_t, f_g = k / (5.0 * p), (k - 0.5) / (5.0 * p)
    valid = f_t < 0.5
    tol = np.maximum(1.0, rel_tol * f_t * n)
    widths = np.array(_WIDTHS)
    wi = np.abs(widths[None, None, :] - (2 * tol + 1)[:, :, None]).argmin(axis=2)
    stack = np.stack([maxed[w] for w in _WIDTHS])            # [n_widths, n_bins]
    last = len(spec) - 1

    def sample(f):
        b = np.clip(np.rint(f * n).astype(int), 1, last)
        return stack[wi, b]

    t, g = sample(f_t), sample(f_g)
    cnt = valid.sum(axis=1)
    mean_t = np.where(cnt > 0, (t * valid).sum(axis=1) / np.maximum(cnt, 1), 0.0)
    mean_g = np.where(cnt > 0, (g * valid).sum(axis=1) / np.maximum(cnt, 1), 0.0)
    base = float(np.median(spec[1:])) + 1e-9
    score = np.where(cnt >= 3, (mean_t - mean_g) / base, 0.0)
    # The 1-mm lines themselves must show: energy at 1/pitch. Without it a sharp
    # lattice's harmonics also fit a comb at 2/5 of the pitch (8 px/mm read as 3.2).
    minor_mag = maxed[9][np.clip(np.rint(n / p[:, 0]).astype(int), 1, last)] / base
    if minor:
        score = np.where(minor_mag >= MINOR_MIN, score, score * 0.25)
    return score * explained_fraction(spec, n, p[:, 0]) ** 2 if explained else score


def _peaks(spec: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    from scipy.signal import find_peaks

    base = float(np.median(spec[1:])) + 1e-9
    idx, _ = find_peaks(spec, prominence=PEAK_PROMINENCE * base)
    idx = idx[idx > 2]
    return idx / n, spec[idx]


def explained_fraction(spec: np.ndarray, n: int, pitches: np.ndarray) -> np.ndarray:
    """Share of the strong spectral peaks' magnitude lying on multiples of 1/(5 * pitch).

    The true grid is the *largest* major period explaining every strong peak: a comb at
    pitch/2 or pitch/3 sits on harmonics too (sharp lines have them all) but leaves the
    major fundamental and its low multiples unexplained.
    """
    f, a = _peaks(spec, n)
    if f.size == 0:
        return np.ones(len(pitches))
    x = f[None, :] * 5.0 * np.asarray(pitches)[:, None]          # harmonic index per peak
    tol = np.maximum(0.08, 1.5 / (5.0 * np.asarray(pitches)[:, None]))   # ±1.5 px of the major period, at least 8 %
    on = np.abs(x - np.rint(x)) <= tol
    on &= np.rint(x) >= 1
    return (on * a[None, :]).sum(axis=1) / a.sum()


def _best_pitch(spec: np.ndarray, n: int, lo: float, hi: float, *, minor: bool = True) -> tuple[float | None, float]:
    """Coarse log-spaced search, divisor check, then a fine search around the winner."""
    maxed = _maxed(spec)
    cands = np.exp(np.linspace(np.log(lo), np.log(hi), 400))
    scores = comb_scores(spec, n, cands, maxed=maxed, minor=minor)
    i = int(np.argmax(scores))
    if scores[i] <= 0:
        return None, 0.0
    best, best_s = float(cands[i]), float(scores[i])
    # A comb at 2x / 3x the pitch keeps the strong low harmonics and can win when the
    # high ones fade (blur, perspective); the true pitch still explains it, so prefer
    # a divisor that scores at least half as well (a wrong divisor scores < 0 on its gaps).
    for d in (2, 3):
        if best / d >= lo:
            sd = float(comb_scores(spec, n, best / d * np.linspace(0.98, 1.02, 9), maxed=maxed, minor=minor).max())
            if sd >= SUBHARMONIC_ACCEPT * best_s:
                best, best_s = best / d, sd
                break
    return _refine(spec, n, best, maxed=maxed), best_s


def _refine(spec: np.ndarray, n: int, p: float, span: float = 0.02, maxed=None) -> float:
    """Precise pitch from the harmonic peaks themselves: each k / (5 p) peak located with
    parabolic interpolation, then f_k = k * F fitted by magnitude-weighted least squares.
    (Maximising a max-filtered comb is flat over a range and biased ~0.3 %; the legacy
    page reader turns that into ~10 ms of QRS error.)"""
    major = 5.0 * p
    ks, fs, ws = [], [], []
    for k in range(1, 400):
        f = k / major
        if f >= 0.45:
            break
        b = f * n
        half = max(2, int(np.ceil(span * b)))
        lo, hi = max(1, int(b) - half), min(len(spec) - 2, int(b) + half + 1)
        if hi <= lo:
            continue
        i = lo + int(np.argmax(spec[lo:hi]))
        if i <= 0 or i >= len(spec) - 1:
            continue
        y0, y1, y2 = spec[i - 1], spec[i], spec[i + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        ks.append(k)
        fs.append((i + float(np.clip(off, -0.5, 0.5))) / n)
        ws.append(float(y1))
    if len(ks) < 3:
        return p
    k_arr, f_arr, w_arr = np.array(ks, float), np.array(fs), np.array(ws)
    base = float(np.median(spec[1:])) + 1e-9
    keep = w_arr >= PEAK_PROMINENCE * base           # only real peaks vote
    if keep.sum() < 3:
        return p
    k_arr, f_arr, w_arr = k_arr[keep], f_arr[keep], w_arr[keep]
    fund = float(np.sum(w_arr * k_arr * f_arr) / np.sum(w_arr * k_arr * k_arr))
    p_new = 1.0 / (5.0 * fund)
    return p_new if abs(p_new - p) <= span * p else p


PEAK_PROMINENCE = 8.0         # spectral peaks this many medians above the floor must be explained
MINOR_MIN = 3.0               # spectral magnitude at the 1-mm frequency, in units of the median
SUBHARMONIC_ACCEPT = 0.5      # a divisor pitch is preferred when it scores at least this fraction
CONF_SCALE = 3.0              # comb score (in spectral medians) that counts as full confidence
# SD-122: on a JPEG of a grey / b/w page the chroma channel is block noise whose comb can win ("chroma first"); the
# brightness channel's pitch overrules it when that one is confident on its own (score / CONF_SCALE at the grid floor).
# Only on a page without colour (chroma 99th percentile below MONO_CHROMA): a coloured page's chroma is the grid.
GRAY_OVERRULES_CHROMA = 0.3
MONO_CHROMA = 8.0
# ... and only when brightness itself reads a square grid: its x and y pitches agree this closely. A pale tinted grid
# saved as JPEG (chroma 99th percentile 6) has no visible grid in brightness and a spurious comb there (core's
# synthetic page: 36.9 / 39.2 px/mm for a true 10); a real neutral grid gives equal pitches on both axes (12.0 / 12.0).
MONO_AGREE = 0.03
SQUARE_TOL = 0.15             # x and y pitch may differ this much (perspective, non-square pixels)
TRACE_TAIL = 1.8              # SD-180: a stroke's chroma is above this many times the page's p90 ...
TRACE_DARK = 150.0            # ... and its mean of B, G, R below this (a grid line, however saturated, is lighter) ...
TRACE_MIN_PIXELS = 200        # ... at least this many such pixels on the sampled lines: a coloured trace is on the page ...
TRACE_PAD_PX = 3              # ... and they are widened this much along the line (JPEG colour bleed) and taken out
TRACE_SHARE_MIN = 0.005       # SD-181: and they are this share of the sampled lines at least (synthetic traces: 0.9-1.8 %) ...
TRACE_SHARE_MAX = 0.025       # ... and this share at most: real photos' dark coloured areas are 5 % (median) and up, SD-180


def _mask_enabled() -> bool:
    from ecgscan.config import load_yaml

    return bool(load_yaml("pipeline").get("geometry", {}).get("mask_coloured_trace", False))


def estimate_grid(img: np.ndarray, *, min_px_per_mm: float = 2.5, max_px_per_mm: float = 40.0,
                  min_score: float = 0.2, gray_overrules_chroma: bool = True,
                  mask_trace: bool | None = None) -> GridEstimate:
    """Grid pitch along x and y; ``None`` where no lattice is found. ``mask_trace``: take a coloured trace out of the
    chroma channel (SD-180/181); None: ``geometry.mask_coloured_trace`` of the settings."""
    best: GridEstimate | None = None
    chroma_est: GridEstimate | None = None
    lines = {ax: _channels(_sampled(img, ax)) for ax in (1, 0)}     # both as [lines, samples]
    mono = "chroma" in lines[1] and float(np.percentile(lines[1]["chroma"], 99)) < MONO_CHROMA
    if img.ndim == 3 and not mono and (_mask_enabled() if mask_trace is None else mask_trace):    # SD-180: a coloured trace is not the grid
        for ax in (1, 0):
            mask_coloured_trace(lines[ax])
    for name in lines[1]:
        res = []
        for axis in (1, 0):
            ch_lines = lines[axis][name]
            spec = _spectrum(ch_lines, 1)
            n = img.shape[axis]
            hi = min(max_px_per_mm, n / 60.0)          # at least a dozen major periods in view
            p, s = _best_pitch(spec, n, min_px_per_mm, hi) if hi > min_px_per_mm else (None, 0.0)
            res.append((p if s >= min_score else None, s))
        (px, sx), (py, sy) = res
        if px is not None and py is not None and abs(px - py) > SQUARE_TOL * max(px, py):
            # The paper grid is square: re-read the weaker axis near the stronger one's pitch.
            specs = {ax: _spectrum(lines[ax][name], 1) for ax in (1, 0)}
            strong_p, weak_axis = (px, 0) if sx >= sy else (py, 1)
            n_w = img.shape[weak_axis]
            grid_f = strong_p * np.linspace(0.9, 1.1, 41)
            # Raw comb here: along x the heartbeat's own periodicity adds peaks no grid explains.
            sc = comb_scores(specs[weak_axis], n_w, grid_f, explained=False)
            sw, pw = float(sc.max()), float(grid_f[int(sc.argmax())])
            weak_p = py if weak_axis == 0 else px
            own = float(comb_scores(specs[weak_axis], n_w, np.array([weak_p]), explained=False)[0])
            if sw >= SUBHARMONIC_ACCEPT * own:
                pw = _refine(specs[weak_axis], n_w, pw)
                if weak_axis == 0:
                    py, sy = pw, sw
                else:
                    px, sx = pw, sw
        conf = float(np.clip(min(sx, sy) / CONF_SCALE, 0.0, 1.0))
        if px is not None and py is not None and abs(px - py) > 0.15 * max(px, py):
            conf *= 0.3                                 # x and y must describe the same square grid
        est = GridEstimate(px, py, sx, sy, name, round(conf, 3))
        # Chroma first: a coloured grid read there is not confused by the black trace rows
        # (a 12x1 strip's row pitch is a strong lattice in brightness). Brightness is the
        # fallback for grey grids only.
        if name == "chroma" and est.px_per_mm is not None:
            chroma_est = est                    # SD-122: brightness is still read, it may contradict this
            continue
        if (chroma_est is not None and mono and gray_overrules_chroma and est.px_per_mm is not None
                and abs(px - py) <= MONO_AGREE * max(px, py)
                and min(sx, sy) / CONF_SCALE >= GRAY_OVERRULES_CHROMA
                and abs(est.px_per_mm - chroma_est.px_per_mm) > SQUARE_TOL * max(est.px_per_mm, chroma_est.px_per_mm)):
            return est
        if chroma_est is not None:
            return chroma_est
        if best is None or min(sx, sy) > min(best.score_x, best.score_y):
            best = est
    return chroma_est if chroma_est is not None else best  # type: ignore[return-value]


WEAK_SHARE = 0.25             # anchored: the other axis near the anchor's pitch scores at least this share
GREY_CLIP = 30.0              # coarse grey channel: darkness clipped this far above the paper's


def _coarse_channels(img: np.ndarray) -> dict[str, np.ndarray]:
    """Chroma, and grey with the darkness clipped ``GREY_CLIP`` above the paper's median: on a
    faded or thermal copy the black trace dominates the grey channel and its beats and rows
    made strong wrong combs (7.3 px/mm for a 4.4 px/mm grid, score 3.8)."""
    ch = _channels(img)
    if img.ndim == 3:
        dark = ch["gray"]
        ch["gray"] = np.minimum(dark, float(np.median(dark)) + GREY_CLIP)
    return ch


def _coarse_axes(img: np.ndarray, lo: float, hi: float, *, max_lines: int = 400, min_periods: float = 12.0,
                 refine: bool = True) -> dict[str, list[tuple[float | None, float]]]:
    """Per channel, per axis (x, y): the best 5-mm comb pitch and its raw score."""
    lines = {ax: _coarse_channels(_sampled(img, ax, max_lines)) for ax in (1, 0)}
    out: dict[str, list[tuple[float | None, float]]] = {}
    for name in lines[1]:
        res: list[tuple[float | None, float]] = []
        for axis in (1, 0):
            n = img.shape[axis]
            top = min(hi, n / (5.0 * min_periods))      # at least ``min_periods`` 5-mm periods in view
            if top <= lo:
                res.append((None, 0.0))
                continue
            spec = _spectrum(lines[axis][name], 1, max_rows=max_lines)
            maxed = _maxed(spec)
            cands = np.exp(np.linspace(np.log(lo), np.log(top), 300))
            sc = comb_scores(spec, n, cands, maxed=maxed, explained=False, minor=False)
            i = int(np.argmax(sc))
            p = float(cands[i])
            res.append((_refine(spec, n, p, maxed=maxed) if refine else p, float(sc[i])))
        out[name] = res
    return out


def _square(axes: dict[str, list[tuple[float | None, float]]], min_score: float,
            first: bool = False) -> tuple[float, float, float, str] | None:
    """The best channel whose x and y pitches agree (``SQUARE_TOL``) with both scores >= ``min_score``;
    ``first``: the first such channel in order (chroma before grey)."""
    best = None
    for name, ((px, sx), (py, sy)) in axes.items():
        if px is None or py is None or abs(px - py) > SQUARE_TOL * max(px, py) or min(sx, sy) < min_score:
            continue
        if best is None or min(sx, sy) > min(best[2], best[3]):
            best = (px, py, sx, sy, name)
        if first:
            break
    return None if best is None else (best[0], best[1], min(best[2], best[3]), best[4])  # type: ignore[return-value]


def _anchored(img: np.ndarray, lo: float, hi: float, *, anchor_min: float, weak_min: float,
              page_mm: tuple[float, float], min_periods: float = 12.0) -> tuple[float, float, float, str] | None:
    """The paper grid is square: an axis that finds the 5-mm comb with confidence anchors the
    other, re-read only near its pitch (±10 %). On a 6x2 thermal copy the y axis alone locks
    on the trace rows (2.7 px/mm for a 4.5 px/mm grid) while x is right. Accepted when the
    other axis has a comb there at all (>= ``weak_min``) and the long side of the image
    then spans a plausible width of paper (``page_mm``)."""
    lines = {ax: _coarse_channels(_sampled(img, ax)) for ax in (1, 0)}
    best = None
    for name in lines[1]:
        specs = {}
        for axis in (1, 0):
            spec = _spectrum(lines[axis][name], 1)
            specs[axis] = (spec, img.shape[axis], _maxed(spec))
        for anchor, other in ((1, 0), (0, 1)):
            spec, n, maxed = specs[anchor]
            top = min(hi, n / (5.0 * min_periods))
            if top <= lo:
                continue
            cands = np.exp(np.linspace(np.log(lo), np.log(top), 300))
            sc = comb_scores(spec, n, cands, maxed=maxed, explained=False, minor=False)
            i = int(np.argmax(sc))
            if sc[i] < anchor_min:
                continue
            pa = _refine(spec, n, float(cands[i]), maxed=maxed)
            ospec, on, omaxed = specs[other]
            near = pa * np.linspace(0.9, 1.1, 41)
            osc = comb_scores(ospec, on, near, maxed=omaxed, explained=False, minor=False)
            j = int(np.argmax(osc))
            if osc[j] < max(weak_min, WEAK_SHARE * float(sc[i])):
                continue
            po = _refine(ospec, on, float(near[j]), maxed=omaxed)
            width_mm = max(img.shape[:2]) / min(pa, po)
            if not page_mm[0] <= width_mm <= page_mm[1]:
                continue
            px, py = (pa, po) if anchor == 1 else (po, pa)
            if best is None or sc[i] > best[2]:
                best = (px, py, float(sc[i]), name)
    return best


def estimate_coarse_grid(img: np.ndarray, *, min_px_per_mm: float = 2.5, max_px_per_mm: float = 8.0,
                         min_score: float = 0.3, tile_px: int = 320, tile_score: float = 1.0,
                         tile_agree: float = 0.06, min_tiles: int = 2, reread: bool = False,
                         anchor_min: float = 0.25, weak_min: float = 0.0,
                         page_mm: tuple[float, float] = (100.0, 450.0),
                         search_max_px_per_mm: float = 12.0) -> GridEstimate | None:
    """The grid of a copy too coarse for the 1-mm lines (a messenger copy: ~3 px/mm, the
    1-mm lines lost to JPEG; D170, SD-074), read from the 5-mm lines alone.

    1. The whole image: the comb on the major period, without asking for energy at 1/pitch,
       raw (``explained=False``: at 3 px/mm the page edge and the trace rows make strong
       peaks that are not grid harmonics). Chroma first (the grid is coloured, the trace
       black); grey — clipped above the paper so the trace does not dominate — when the
       chroma comb is not square (thermal paper's grid is nearly grey).
    2. One confident axis anchors the other (``_anchored``): the grid is square, and a 6x2
       thermal copy's y axis alone reads the trace rows.
    3. When the sheet is a small part of the frame (a strip on a carpet or a lap) its comb is
       diluted below ``min_score``: the image is cut into overlapping ``tile_px`` tiles, each
       votes with its own square comb (>= ``tile_score``), and the pitch at least
       ``min_tiles`` tiles agree on (± ``tile_agree``) is taken.
    ``reread``: the scale re-read on the straightened, upscaled copy near a known scale —
    step 1 only (on that copy the anchoring and the tiles drifted the scale and cost
    140-300 ms of RR on six bench pages).
    Every step searches up to ``search_max_px_per_mm`` and keeps only a result below
    ``max_px_per_mm``: a lattice coarser than the 5-mm grid (a device screen's 9-mm cells, the
    trace rows of a 6x2 page) then finds its own period, instead of a third or a tenth of it
    inside the coarse range (a synthetic screen read as 3.0 px/mm; a 6x2 thermal copy's rows
    as 2.7). A true 5-mm grid does not move: a comb at twice its period scores half.
    ``None``: no 5-mm grid (a device screen, a non-ECG picture)."""
    hi = max_px_per_mm if reread else max(max_px_per_mm, search_max_px_per_mm)

    def coarse(g: tuple[float, float, float, str] | None) -> tuple[float, float, float, str] | None:
        return g if g is not None and np.sqrt(g[0] * g[1]) < max_px_per_mm else None

    whole_any = _square(_coarse_axes(img, min_px_per_mm, hi), min_score, first=True)
    whole = coarse(whole_any)
    if whole is not None:
        px, py, sc, name = whole
        return GridEstimate(px, py, sc, sc, f"{name}:5mm", round(float(np.clip(sc / CONF_SCALE, 0.0, 1.0)), 3))
    if reread:
        return None
    anchored_any = _anchored(img, min_px_per_mm, hi, anchor_min=anchor_min, weak_min=weak_min, page_mm=page_mm)
    anchored = coarse(anchored_any)
    if anchored is not None:
        px, py, sc, name = anchored
        return GridEstimate(px, py, sc, sc, f"{name}:5mm-anchored", round(float(np.clip(sc / CONF_SCALE, 0.0, 1.0)), 3))
    if whole_any is not None or anchored_any is not None:
        # The frame holds a lattice, and it is coarser than the 5-mm grid (a device screen's
        # cells): the tiles must not vote for a third of it (a 6-lead limb screen read as 3.0).
        return None
    h, w = img.shape[:2]
    votes: list[tuple[float, float]] = []
    step = max(1, tile_px // 2)
    for y in range(0, max(1, h - tile_px + 1), step):
        for x in range(0, max(1, w - tile_px + 1), step):
            t = _square(_coarse_axes(img[y:y + tile_px, x:x + tile_px], min_px_per_mm, hi,
                                     max_lines=200, min_periods=6.0, refine=False), tile_score)
            if t is not None:
                votes.append((float(np.sqrt(t[0] * t[1])), t[2]))
    if len(votes) < min_tiles:
        return None
    p = np.array([v[0] for v in votes])
    sc = np.array([v[1] for v in votes])
    support = [float(sc[np.abs(p / c - 1.0) <= tile_agree].sum()) for c in p]
    c = p[int(np.argmax(support))]
    m = np.abs(p / c - 1.0) <= tile_agree
    if m.sum() < min_tiles:
        return None
    pitch, score = float(np.median(p[m])), float(np.median(sc[m]))
    if pitch >= max_px_per_mm:
        return None
    return GridEstimate(pitch, pitch, score, score, "tiles:5mm", round(float(np.clip(score / CONF_SCALE, 0.0, 1.0)), 3))


FOUR_FOR_FIVE = 0.4         # D450: share of its own score the comb a quarter wider keeps on both axes, in grey: 0.75 and more at 46 wrong scales,
#                             0.06 and less at 681 right ones (the channel the scale was read in: 0.12 against 0.13, no gap)


def _four_for_five(img: np.ndarray, px: float, py: float) -> bool:
    """D450: on a black grid the 1-mm lines are nearly as dark as the 5-mm ones, and the comb settles on every fourth of them: the
    square came out 0.80 of the true one and a rate of 98 as 78. The comb a quarter wider (the true 5 mm) then fits as well, on
    both axes; at a right scale there is nothing under it. Asked in grey, whatever channel the scale was read in."""
    for axis, pitch in ((1, px), (0, py)):
        spec = _spectrum(_coarse_channels(_sampled(img, axis))["gray"], 1)
        own, wider = comb_scores(spec, img.shape[axis], np.array([pitch, 1.25 * pitch]), maxed=_maxed(spec), explained=False, minor=False)
        if not wider > FOUR_FOR_FIVE * max(own, 0.0):
            return False
    return True


def without_four_for_five(img: np.ndarray, est: GridEstimate) -> GridEstimate:
    """D450: the same of the usual comb's scale (``estimate_grid``), which settled so now and then long before the 5-mm rule did: a
    rate of 77 shown as 61. Such a scale is no scale: the later searches may still find the grid."""
    if est.px_per_mm is None or not _four_for_five(img, est.px_per_mm_x, est.px_per_mm_y):
        return est
    return GridEstimate(None, None, 0.0, 0.0, est.channel, 0.0)


def on_square_paper(est: GridEstimate) -> GridEstimate:
    """D452: a scale whose axes differ by more than ``SQUARE_TOL`` is not used: mostly one of them is another lattice (the pitch of
    twelve rows, 3.5 times the square; 0.6 of it on a yellow grid, a rate of 96 shown as 68). ``estimate_grid`` multiplies its
    confidence by 0.3 then, and full confidence came out exactly at the floor. On drawn sheets without a strong tilt right scales
    differ by 7 % at most (835 scales of 440 sheets); both axes can be right on a page tilted over 30 degrees or squeezed: refused."""
    px, py = est.px_per_mm_x, est.px_per_mm_y
    if px is None or py is None or abs(px - py) <= SQUARE_TOL * max(px, py):
        return est
    return GridEstimate(None, None, 0.0, 0.0, est.channel, 0.0)


def estimate_major_grid(img: np.ndarray, *, min_px_per_mm: float = 7.0, max_px_per_mm: float = 30.0, min_score: float = 0.5,
                        page_mm: tuple[float, float] = (100.0, 450.0)) -> GridEstimate | None:
    """SD-207: the grid of a full-size photo from its 5-mm lines alone. On a dotted grid (a dot on every 1-mm crossing) the
    usual comb locks on harmonics, another one on each axis (17.3 x 25.9 px/mm for 8.65: 2 and 3 mm). Taken only when both
    axes agree (``_square``) and the frame then spans a plausible width of paper; ``None`` otherwise."""
    got = _square(_coarse_axes(img, min_px_per_mm, max_px_per_mm), min_score, first=True)
    if got is None:
        return None
    px, py, sc, name = got
    if not page_mm[0] <= max(img.shape[:2]) / float(np.sqrt(px * py)) <= page_mm[1] or _four_for_five(img, px, py):
        return None
    return GridEstimate(px, py, sc, sc, f"{name}:5mm-major", round(float(np.clip(sc / CONF_SCALE, 0.0, 1.0)), 3))


def estimate_grid_tiled(img: np.ndarray, *, tiles: int = 3, **kw) -> GridEstimate | None:
    """The grid of a long strip, read on ``tiles`` pieces along its long side (SD-059).

    Over 6000 px a 2 % perspective moves the pitch from 11.8 to 12.4 px/mm and smears the
    comb peaks: the whole-frame score drops below the threshold (0.13 on a strip whose
    thirds score 1.0). Each piece sees one pitch; the estimate is the median of the pieces
    that found a lattice, its confidence their median. None when fewer than two did.
    """
    h, w = img.shape[:2]
    along_x = w >= h
    n = w if along_x else h
    found = []
    for k in range(tiles):
        a, b = k * n // tiles, (k + 1) * n // tiles
        g = estimate_grid(img[:, a:b] if along_x else img[a:b], **kw)
        if g.px_per_mm_x is not None and g.px_per_mm_y is not None:
            found.append(g)
    if len(found) < 2:
        return None
    def med(attr: str) -> float:
        return float(np.median([getattr(g, attr) for g in found]))

    return GridEstimate(med("px_per_mm_x"), med("px_per_mm_y"), med("score_x"), med("score_y"), found[0].channel,
                        round(med("confidence"), 3))


def dominant_line_period(img: np.ndarray, *, min_px: float = 4.0) -> float | None:
    """The strongest period of the grid lines across x (R6, SD-106), in px: on the channel where
    the lines stand out most. Normally the 5-mm lines (or the 1-mm ones when no line is bolder)."""
    best, period = 0.0, None
    for ch in _channels(img).values():
        prof = ch.mean(axis=0).astype(np.float64)
        prof -= prof.mean()
        if prof.size < 8 * min_px:
            continue
        spec = np.abs(np.fft.rfft(prof))
        freqs = np.fft.rfftfreq(prof.size)
        ok = (freqs > 0) & (freqs <= 1.0 / min_px) & (freqs >= 4.0 / prof.size)
        if not ok.any():
            continue
        k = int(np.argmax(np.where(ok, spec, 0.0)))
        if spec[k] > best:
            best, period = float(spec[k]), float(1.0 / freqs[k])
    return period


def scale_matches_lines(img: np.ndarray, px_per_mm: float, *, rel_tol: float = 0.06) -> bool | None:
    """Whether the grid scale agrees with the lines' own period: 1 mm or 5 mm (R6, SD-106). A
    scale off by 2-4x read a clean atlas page (Hampton) as one row. None: no period found."""
    p = dominant_line_period(img)
    if p is None or not px_per_mm:
        return None
    return any(abs(p / (m * px_per_mm) - 1.0) <= rel_tol for m in (1.0, 5.0))

