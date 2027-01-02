"""Six rows of trace are a 6x2 page or a 3x4 page with three rhythm strips: which one, the rows' own curves say (D423).

The leads of either page are bound by equalities that hold beat by beat whatever the heart does (Einthoven, Goldberger, and
a strip repeating its lead's cell), and where one page has II = I + III the other has aVL = -(aVR + aVF): the wrong page
misses by twice the curve. So both are tried and the one whose equalities hold is the page; when neither holds (another
order of the leads, a page read badly), the doctor says. A sheet of the six limb leads for ten seconds is neither: its
right half, V1-V6 on a 6x2 page, obeys the limb leads' equalities as well. The strips' leads are read off the same way: V1, II, V5 on some
machines and II, V1, V5 on others. Strips of any other leads are given the nearer of these two names: not told apart."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ecgscan.layout.panels import frame_page
from ecgscan.layout.registry import get_layout

SIX_BY_TWO, THREE_STRIPS = "6x2", "3x4+3rhythm"
SIX_AND_STRIP = "6x2+rhythm"
STRIP_ORDERS = (("V1", "II", "V5"), ("II", "V1", "V5"))
SPEEDS_MM_S = (12.5, 25.0, 50.0)
SPEED_TOL = 0.15          # the trace ends this near the tenth second
FS = 100.0                # samples per second of the curves compared
PER_MM = 4                # px per mm they are traced at
QUARTER_S = 2.5
MAX_LAG_S = 0.24          # rows straightened from a photo can be this far apart in time
WANDER_S = 0.6            # what is slower than this is the paper's or the breathing's
MIN_SHARE = 0.4           # of a quarter must be readable in all the rows of an equality
FITS = 0.55               # the miss of a page's equalities (0: they hold, 1: unrelated curves, 2: opposite ones) ...
MARGIN = 0.25             # ... and how much smaller it must be than the other page's
LIMBS = 0.5               # the limb leads' equalities hold in the right half too (129 6x2 pages: 0.79-1.45, 134 others: 0-0.42)

SEVEN_LIMBS = 0.45        # D449, the limb leads of a page of seven rows: drawn sheets and a photo 0.01-0.28, a 6x2 page with a stray row 0.60
SEVEN_STRIP = 0.2         # and its strip against row II: 0.00-0.03, that page 0.38
SEVEN_SPEED_TOL = 0.1     # ten seconds as wide as 25 or 50 mm/s make them: right sheets 25.0-25.9; where the square was measured wrong
#                           (a black grid) 31-32, and the rate came out 74 for 93

# (quarter, {row: factor}, {row: factor}): the two sums are one curve. Rows and quarters from 0.
_CELL = {"II": (0, 1), "V1": (2, 0), "V5": (3, 1)}                                    # quarter and row of a strip's lead
_AVL = (1, {1: 1.0}, {0: -1.0, 2: -1.0})                                              # aVL = -(aVR + aVF), 3x4
_SIX = [(q, *e) for q in (0, 1) for e in (({3: 1.0}, {0: -0.5, 1: -0.5}), ({4: 1.0}, {0: 0.5, 2: -0.5}),
                                         ({5: 1.0}, {1: 0.5, 2: 0.5}))] + [(1, {1: 1.0}, {0: 1.0, 2: 1.0})]
_LATE = [(q + 2, left, right) for q, left, right in _SIX]


@dataclass
class SixRows:
    name: str | None                          # None: the rows do not say
    strips: tuple[str, ...] | None            # the strips' leads, top to bottom: also for the doctor who then says 3x4
    miss_six: float
    miss_strips: float
    limbs_only: bool = False                  # I ... aVF over the whole page: neither of the two


def row_curves(ink: np.ndarray, baselines: list[float], x0: float, px_per_mm: float, record_px: float) -> np.ndarray:
    """The six rows as curves in mm above their line, ``FS`` samples per second over ten seconds; NaN: no trace."""
    from ecgscan.vectorize.trace import trace_panel

    k = max(1, int(round(px_per_mm / PER_MM)))
    h, w = (v // k * k for v in ink.shape)
    small = ink[:h, :w].reshape(h // k, k, w // k, k).any(axis=(1, 3))
    weight = small.astype(np.float32)
    rows = [b / k for b in baselines]
    pitch, first, n = float(np.median(np.diff(rows))), int(round(x0 / k)), int(round(record_px / k))
    t = np.arange(int(round(4 * QUARTER_S * FS))) / (4 * QUARTER_S * FS) * n
    out = []
    for y in rows:
        a, b = max(0, first), min(small.shape[1], first + n)
        full = np.full(n, np.nan)
        if b > a:
            got = trace_panel(small, weight, a, b, int(y - 1.3 * pitch), int(y + 1.3 * pitch), y, stroke_px=2.0, pitch_px=pitch).y
            full[a - first:a - first + len(got)] = (y - got) * k / px_per_mm
        there = np.isfinite(full)
        curve = np.interp(t, np.arange(n), np.where(there, full, 0.0))
        curve[np.interp(t, np.arange(n), there.astype(float)) < 0.99] = np.nan
        out.append(_level(curve))
    return np.array(out)


def _level(x: np.ndarray) -> np.ndarray:
    """``x`` less its slow part, lightly smoothed; NaN stays."""
    there = np.isfinite(x)
    if not there.any():
        return x
    y = np.where(there, x, 0.0)
    wide = np.ones(int(round(WANDER_S * FS)) | 1)
    y = y - np.convolve(y, wide, "same") / np.maximum(np.convolve(there.astype(float), wide, "same"), 1.0)
    y[~there] = 0.0
    y = np.convolve(y, np.ones(3) / 3, "same")
    y[~there] = np.nan
    return y


def _quarters(curves: np.ndarray) -> np.ndarray:
    """(quarter, row, sample): each row's quarter moved in time so that its beats stand under those of the clearest row."""
    n, lag = int(round(QUARTER_S * FS)), int(round(MAX_LAG_S * FS))
    steep = np.array([np.convolve(np.abs(np.gradient(np.nan_to_num(c))), np.ones(5) / 5, "same") for c in curves])
    padded = np.pad(steep, ((0, 0), (lag, lag)))
    moved = np.pad(curves, ((0, 0), (lag, lag)), constant_values=np.nan)
    out = np.full((4, len(curves), n), np.nan)
    for q in range(4):
        part = steep[:, q * n:(q + 1) * n]
        clear = part[int(np.argmax(part.sum(axis=1)))]
        for r in range(len(curves)):
            at = {d: float(padded[r, q * n + lag + d:(q + 1) * n + lag + d] @ clear) for d in range(-lag, lag + 1)}
            d = max(at, key=lambda i: (at[i], -abs(i)))
            out[q, r] = moved[r, q * n + lag + d:(q + 1) * n + lag + d]
    return out


def _miss(parts: np.ndarray, equality: tuple) -> float | None:
    """How far the two sums are apart: 0 one curve, 1 unrelated, 2 opposite; None: too little to compare."""
    q, left, right = equality
    a, b = (sum(f * parts[q, r] for r, f in side.items()) for side in (left, right))
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.mean() < MIN_SHARE:
        return None
    power = float((a[ok] ** 2).sum() + (b[ok] ** 2).sum())
    return float(((a[ok] - b[ok]) ** 2).sum()) / power if power > 0 else None


def six_rows(curves: np.ndarray) -> SixRows:
    """The page the six curves (``row_curves``) are of."""
    parts = _quarters(curves)
    known = lambda v: [x for x in v if x is not None]
    six = known(_miss(parts, e) for e in _SIX)
    miss_six = float(np.mean(six)) if len(six) >= 4 else 1.0
    zero = _miss(parts, _AVL)
    by_order = []
    for order in STRIP_ORDERS:
        got = known([zero, *(_miss(parts, (q, {3 + k: 1.0}, {r: 1.0})) for k, (q, r) in enumerate(_CELL[m] for m in order))])
        by_order.append((float(np.mean(got)) if len(got) >= 3 else 1.0, order))
    miss, order = min(by_order)
    name = None
    if min(miss_six, miss) < FITS and abs(miss_six - miss) >= MARGIN:
        name = SIX_BY_TWO if miss_six < miss else THREE_STRIPS
    late = known(_miss(parts, e) for e in _LATE)
    if name == SIX_BY_TWO and len(late) >= 4 and float(np.mean(late)) < LIMBS:
        return SixRows(None, None, round(miss_six, 3), round(miss, 3), limbs_only=True)
    return SixRows(name, order if name != SIX_BY_TWO and miss < 1.0 else None, round(miss_six, 3), round(miss, 3))


def seven_rows(curves: np.ndarray) -> tuple[bool, float, float]:
    """D449: seven rows are a 6x2 page with a strip of lead II: the first six obey the limb leads' equalities in the left half,
    and the seventh is row II there, both on their own (a row count alone took the pages of other formats, SD-115). The two
    misses are returned with the answer."""
    parts = _quarters(curves)
    known = lambda v: [x for x in v if x is not None]
    limbs, strip = (known(_miss(parts, e) for e in v) for v in (_SIX, [(q, {6: 1.0}, {1: 1.0}) for q in (0, 1)]))
    miss, off = (float(np.mean(v)) if len(v) >= n else 1.0 for v, n in ((limbs, 4), (strip, 2)))
    return miss < SEVEN_LIMBS and off < SEVEN_STRIP, round(miss, 3), round(off, 3)


def is_six_and_strip(baselines: list[int], strokes: np.ndarray, pieces: np.ndarray, px_per_mm: float, pulse_right: list[int]) -> bool:
    """``seven_rows`` of a page with these seven lines of trace (the arguments of ``which_six``) whose width agrees with its scale."""
    frame = frame_page(get_layout(SIX_AND_STRIP), baselines, strokes, px_per_mm, pulse_right, pieces)
    if frame is None or not frame.implied_speed_mm_s or all(
            abs(frame.implied_speed_mm_s - v) > SEVEN_SPEED_TOL * v for v in SPEEDS_MM_S[1:]):
        return False
    curves = _page_curves(SIX_AND_STRIP, baselines, strokes, pieces, px_per_mm, pulse_right)
    return curves is not None and seven_rows(curves)[0]


def which_six(baselines: list[int], strokes: np.ndarray, pieces: np.ndarray, px_per_mm: float, pulse_right: list[int]) -> SixRows:
    """``six_rows`` of a page with these six lines of trace; the masks and the pulses are those ``frame_page`` takes."""
    curves = _page_curves(THREE_STRIPS, baselines, strokes, pieces, px_per_mm, pulse_right)
    return SixRows(None, None, 1.0, 1.0) if curves is None else six_rows(curves)


def _page_curves(layout: str, baselines: list[int], strokes: np.ndarray, pieces: np.ndarray, px_per_mm: float,
                 pulse_right: list[int]) -> np.ndarray | None:
    frame = frame_page(get_layout(layout), baselines, strokes, px_per_mm, pulse_right, pieces)
    if frame is None or not frame.implied_speed_mm_s:
        return None
    speed = min(SPEEDS_MM_S, key=lambda v: abs(np.log(frame.implied_speed_mm_s / v)))
    if abs(frame.implied_speed_mm_s - speed) > SPEED_TOL * speed:
        speed = frame.implied_speed_mm_s
    return row_curves(pieces, frame.baselines, frame.x0, px_per_mm, 4 * QUARTER_S * speed * px_per_mm)
