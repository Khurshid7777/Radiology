"""Layout from the trace rows of a rectified page, checked against the registry (TZ §5.6).

Two independent cues:

* the number of trace rows equals a registry layout's rows (+ rhythm strips);
* the median baseline pitch (mm) matches a layout's ``row_pitch_mm``.

Both -> high confidence; the count alone -> medium (printers vary the pitch, e.g. 38 mm);
the pitch alone -> low confidence and a ``LAYOUT_UNCERTAIN`` warning (a stray
row from a shadow or a fold changes the count, rarely the median pitch); neither ->
unknown. Lead labels (OCR) join in M3.

Two layouts with the same number of rows (6x2 and 3x4+3rhythm, S2) are told apart by a
third cue: rhythm strips repeat their panel cells — the same lead over the same seconds,
so the same curve at the same x (D423: compared by the ink the two have in common) — and a
6x2 page repeats nothing. Undecided: the more
likely layout with ``LAYOUT_UNCERTAIN`` (the doctor confirms; TZ 18.5: ask, not guess).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ecgscan.layout.registry import LayoutSpec, available_layouts
from ecgscan.layout.rows import long_stroke_mask, row_baselines

REPEAT_SAME = 0.90      # D423: the worst strip has this much in common with its panel cell: rhythm strips (71 of 73 seen pages)
REPEAT_NONE = 0.87      # less: none (101 of 102 seen 6x2 pages <= 0.86); between the two the doctor says
REPEAT_THERE = 0.97     # ... and also when the curve is all there and only its strokes are not alike
REPEAT_SHIFT_MM = 4.0   # rows straightened from a photo can be this far apart in x ...
REPEAT_DY_MM = 4.0      # ... and their lines this far from where they were found
REPEAT_TOL_MM = 0.4     # ink this near is common
REPEAT_THIN_MM = 1.0    # strokes run together for half the taller one's height, less this much / 2
REPEAT_OFF_MM = 1.0     # a column with ink this far from the line shows a wave
REPEAT_FLAT = 0.8       # of the flat columns must lie on each other at the shift
REPEAT_MIN_COLUMNS = 0.05   # of a cell's columns must show one
REPEAT_PER_MM = 4       # the bands are compared at this many cells per mm


@dataclass
class LayoutGuess:
    name: str | None
    confidence: float
    rows: int
    pitch_mm: float | None
    baselines: list[int]
    uncertain: bool
    repeats_open: bool = False      # 6x2 / 3x4+3rhythm left open by the repeats: only the doctor settles it
    drift: bool = False             # SD-113: found only on a coarse projection (baselines drifting): never settled


def _trace_below(ink: np.ndarray, base: list[int], px_per_mm: float, min_height_mm: float, bridge_mm: float,
                 exclude_boxes: list | None, min_cover: float = 0.4) -> bool:
    """A long trace a row pitch below the last row (a rhythm strip the row search missed)."""
    from ecgscan.layout.rows import long_stroke_mask

    gaps = np.diff(sorted(base))
    pitch = float(np.median(gaps))
    last = max(base)
    y0, y1 = int(last + 0.5 * pitch), int(min(ink.shape[0], last + 1.5 * pitch))
    if y1 - y0 < 2:
        return False
    strokes = long_stroke_mask(ink, px_per_mm, min_height_mm=min_height_mm, bridge_mm=bridge_mm,
                               exclude_boxes=exclude_boxes)
    cols = strokes[y0:y1].any(axis=0)
    span = np.flatnonzero(strokes[min(base):last + 1].any(axis=0))
    width = float(span[-1] - span[0]) if span.size > 1 else float(ink.shape[1])
    return float(cols.sum()) >= min_cover * max(1.0, width)


def drop_crowded_rows(ink: np.ndarray, base: list[int], px_per_mm: float, frac: float) -> list[int]:
    """R6, SD-106: of two "rows" closer than ``frac`` of the widest gap between rows, the one with
    less ink goes. A deep complex or a label line (atlas Hampton: a V2 S wave 15-20 mm below its
    row on a 53-mm pitch) read as a row of its own turned a 3-row 3x4 page into 3x4 + rhythm.
    The widest gap, not the median: the spurious row itself pulls the median down. A real page's
    rows are evenly spaced and lose nothing."""
    base = sorted(base)
    half = max(1, int(round(1.5 * px_per_mm)))
    while len(base) >= 3:
        gaps = np.diff(base)
        pitch = float(np.max(gaps))
        k = int(np.argmin(gaps))
        if gaps[k] >= frac * pitch:
            break
        a, b = base[k], base[k + 1]
        ink_at = [int(ink[max(0, y - half):y + half].sum()) for y in (a, b)]
        base.pop(k if ink_at[0] < ink_at[1] else k + 1)
    return base


def merge_baselines(projection: list[int], pulse_bottoms: list[int], px_per_mm: float,
                    tol_mm: float = 4.0) -> list[int]:
    """Projection peaks plus calibration-pulse bottoms (a pulse stands on its row's baseline).
    Busy rows (a child's 180/min) have few flat segments and a weak projection peak; their
    pulse still marks them."""
    out = sorted(projection)
    for y in sorted(pulse_bottoms):
        if all(abs(y - b) > tol_mm * px_per_mm for b in out):
            out.append(int(y))
    return sorted(out)



def _band(strokes: np.ndarray, base: int, half: int, x0: int, width: int, k: int) -> np.ndarray:
    """The strokes within ``half`` px of a baseline, ``width`` px from ``x0``, ``k`` x ``k`` px to a cell (blank outside the page)."""
    h, w = strokes.shape
    out = np.zeros((2 * half + 1, width), dtype=bool)
    y0, y1, a, b = max(0, base - half), min(h, base + half + 1), max(0, x0), min(w, x0 + width)
    if y1 > y0 and b > a:
        out[y0 - (base - half):y1 - (base - half), a - x0:b - x0] = strokes[y0:y1, a:b]
    hh, ww = out.shape[0] // k * k, width // k * k
    return out[:hh, :ww].reshape(hh // k, k, ww // k, k).any(axis=(1, 3))


def _runs(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per cell with ink, how far the unbroken stroke it belongs to goes up and down in its column, the cell counted
    in both (0: no ink)."""
    up = np.zeros(m.shape, np.int16)
    down = np.zeros(m.shape, np.int16)
    h = m.shape[0]
    for y in range(h):
        up[y] = (up[y - 1] + 1 if y else 1) * m[y]
        down[h - 1 - y] = (down[h - y] + 1 if y else 1) * m[h - 1 - y]
    return up, down


def _shared_ink(a: np.ndarray, b: np.ndarray, per_mm: float, shift_mm: float) -> tuple[float, float] | None:
    """How much of the curve two bands have in common, at the best shift: two shares (0..1) of the columns off
    the line (in either band) - where both have ink at one height, and where the two strokes this ink belongs to
    also run together for half their height or more (a tall R crosses every small wave of another lead, and a
    wave up meets a wave down at the line). Both near 1 for one lead whatever else is in the bands: a neighbour
    row's deep wave adds ink, it does not take the common curve away. The flat stretches do not count (any two
    leads share them), but the shift must lay them on each other too: moved by its own height, a wave down lies
    on a wave up. None: too few columns off the line."""
    import cv2

    tol, dx_max = int(round(REPEAT_TOL_MM * per_mm)), int(round(shift_mm * per_mm))
    dy_max, off = int(round(REPEAT_DY_MM * per_mm)), int(round(REPEAT_OFF_MM * per_mm))
    h, w = a.shape
    if w <= 4 * dx_max or h <= 3 * dy_max:
        return None
    up_a, down_a = _runs(a)
    up_b, down_b = (cv2.dilate(x, np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)) for x in _runs(b))    # also the ink near a cell
    thin = int(round(REPEAT_THIN_MM * per_mm))
    smooth = np.ones(max(1, int(round(0.8 * per_mm))))

    def line(m: np.ndarray) -> int:
        return int(np.argmax(np.convolve(m.sum(axis=1), smooth, "same")))

    def off_line(m: np.ndarray, y: int) -> np.ndarray:
        m = m.copy()
        m[max(0, y - off):y + off + 1] = False
        return m.any(axis=0)

    ya, yb = line(a), line(b)
    ink_a, ink_b, off_a, off_b = a.any(axis=0), b.any(axis=0), off_line(a, ya), off_line(b, yb)
    core = slice(dx_max, w - dx_max)
    least = REPEAT_MIN_COLUMNS * (core.stop - core.start)
    if max(off_a[core].sum(), off_b[core].sum()) < least:
        return None

    def at(dy: int, dx: int) -> tuple[float, float]:
        there = slice(core.start + dx, core.stop + dx)
        seen = ink_a[core] & ink_b[there] & (off_a[core] | off_b[there])
        if not seen.any():
            return 0.0, 0.0
        dy += yb - ya
        y0, y1 = max(0, -dy), min(h, h - dy)
        ua, da = up_a[y0:y1, core][:, seen], down_a[y0:y1, core][:, seen]
        ub, db = up_b[y0 + dy:y1 + dy, there][:, seen], down_b[y0 + dy:y1 + dy, there][:, seen]
        both = (ua > 0) & (ub > 0)
        alike = both & (2 * (np.minimum(ua, ub) + np.minimum(da, db)) + thin >= np.maximum(ua + da, ub + db))
        return float(both.any(axis=0).mean()), float(alike.any(axis=0).mean())

    def flat(dy: int, dx: int) -> bool:
        there = slice(core.start + dx, core.stop + dx)
        seen = ink_a[core] & ink_b[there] & ~off_a[core] & ~off_b[there]
        dy += yb - ya
        y0, y1 = max(0, -dy), min(h, h - dy)
        both = (up_a[y0:y1, core][:, seen] > 0) & (up_b[y0 + dy:y1 + dy, there][:, seen] > 0)
        return seen.sum() < least or float(both.any(axis=0).mean()) >= REPEAT_FLAT

    # every second shift, then the ones around the best: a cell is a quarter of a millimetre
    tried = {(dy, dx): at(dy, dx) for dy in range(-dy_max, dy_max + 1, 2) for dx in range(-dx_max, dx_max + 1, 2)}
    order = sorted(tried, key=lambda k: -sum(tried[k]))
    dy0, dx0 = next((k for k in order if flat(*k)), order[-1])
    near = {(dy0 + i, dx0 + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if abs(dx0 + j) <= dx_max}
    return max((at(*k) for k in near if k == (dy0, dx0) or flat(*k)), key=sum)


def rhythm_repeats(strokes: np.ndarray, baselines: list[int], px_per_mm: float, spec: LayoutSpec) -> bool | None:
    """Do the layout's rhythm strips repeat their panel cells? A strip of lead L shows, over the seconds of L's
    panel cell, the same curve as that cell (``_shared_ink``). True: every strip does. False: one does not.
    None: the doctor says - no strip has its lead in the panels, the rows do not fit the layout, there is too
    little to compare, or a strip is in between (its curve is there, but a tall wave of the neighbour row
    drawn through its small QRS leaves little of the strokes).

    D423: the curves used to be compared by the mean height of all the ink in a row's band; a deep wave of the
    neighbour row in the band made the same lead look like another one, and 27 of 33 drawn 3x4 + 3 strips
    pages were read as 6x2, the leads mixed up."""
    n_panel, n_cols = len(spec.rows), spec.n_columns
    if not spec.rhythm or len(baselines) != n_panel + len(spec.rhythm):
        return None
    cells = [(n_panel + k, p, row.index(lead)) for k, lead in enumerate(spec.rhythm)
             for p, row in enumerate(spec.rows) if lead in row]
    if not cells:
        return None
    half = max(2, int(0.5 * float(np.median(np.diff(baselines)))))
    spans = []
    for b in baselines:
        cols = np.flatnonzero(strokes[max(0, b - half):b + half].any(axis=0))
        if cols.size:
            spans.append((cols[0], cols[-1]))
    if len(spans) < len(baselines):
        return None
    x0, x1 = (float(np.median([s[i] for s in spans])) for i in (0, 1))
    seg = (x1 - x0) / n_cols
    if seg < 10 * px_per_mm:
        return None
    k = max(1, int(round(px_per_mm / REPEAT_PER_MM)))
    out = []
    for r, p, c in cells:
        a, b = (_band(strokes, baselines[i], half, int(x0 + c * seg), int(seg), k) for i in (r, p))
        out.append(_shared_ink(a, b, px_per_mm / k, REPEAT_SHIFT_MM))
    if any(v is not None and 0.5 * sum(v) < REPEAT_NONE and v[0] < REPEAT_THERE for v in out):
        return False
    return True if all(v is not None and 0.5 * sum(v) >= REPEAT_SAME for v in out) else None


def _by_repeats(names: list[str], ink: np.ndarray, base: list[int], px_per_mm: float, stroke_min_height_mm: float,
                stroke_bridge_mm: float, exclude_boxes) -> tuple[str | None, bool]:
    """Among layouts with the same row count: (choice, settled)."""
    specs = available_layouts()
    with_rhythm = [x for x in names if specs[x].rhythm]
    without = [x for x in names if not specs[x].rhythm]
    if len(with_rhythm) != 1 or len(without) > 1:
        return None, False
    strokes = long_stroke_mask(ink, px_per_mm, min_height_mm=stroke_min_height_mm, bridge_mm=stroke_bridge_mm,
                               exclude_boxes=exclude_boxes)
    rep = rhythm_repeats(strokes, base, px_per_mm, specs[with_rhythm[0]])
    if rep:
        return with_rhythm[0], True
    if without:
        return without[0], rep is False
    return (with_rhythm[0] if rep is not False else None), False


def detect_layout(ink: np.ndarray, px_per_mm: float, *, pitch_tol: float = 0.1,
                  pulse_bottoms: list[int] | None = None, stroke_min_height_mm: float = 3.0,
                  stroke_bridge_mm: float = 0.0, exclude_boxes: list | None = None,
                  min_gap_frac: float | None = None, min_gap_max_rows: int = 5,
                  drift_smooth_mm: tuple[float, ...] | list[float] | None = None) -> LayoutGuess:
    """The layout from the trace rows. ``drift_smooth_mm`` (SD-113): when the page shows no layout, the
    rows are looked for again on projections smoothed this much (mm, tried in turn): a drifting
    baseline spreads one row's pieces over its band and the fine projection finds many peaks. A
    layout found so is returned uncertain (``drift``): the doctor confirms it."""
    guess = _detect(ink, px_per_mm, pitch_tol=pitch_tol, pulse_bottoms=pulse_bottoms,
                    stroke_min_height_mm=stroke_min_height_mm, stroke_bridge_mm=stroke_bridge_mm,
                    exclude_boxes=exclude_boxes, min_gap_frac=min_gap_frac, min_gap_max_rows=min_gap_max_rows)
    for sm in (drift_smooth_mm or ()) if guess.name is None else ():
        again = _detect(ink, px_per_mm, pitch_tol=pitch_tol, pulse_bottoms=pulse_bottoms,
                        stroke_min_height_mm=stroke_min_height_mm, stroke_bridge_mm=stroke_bridge_mm,
                        exclude_boxes=exclude_boxes, min_gap_frac=min_gap_frac, min_gap_max_rows=min_gap_max_rows,
                        smooth_mm=float(sm))
        if again.name is not None:
            return LayoutGuess(again.name, min(again.confidence, 0.4), again.rows, again.pitch_mm, again.baselines,
                               True, repeats_open=again.repeats_open, drift=True)
    return guess


def _detect(ink: np.ndarray, px_per_mm: float, *, pitch_tol: float = 0.1,
            pulse_bottoms: list[int] | None = None, stroke_min_height_mm: float = 3.0,
            stroke_bridge_mm: float = 0.0, exclude_boxes: list | None = None,
            min_gap_frac: float | None = None, min_gap_max_rows: int = 5, smooth_mm: float = 0.8) -> LayoutGuess:
    # A pulse bottom near a found row is that row's pulse, even when the printer floats it a
    # few mm off the baseline (a real strip: 4.1 mm below row II, read as a 4th row and a
    # 3x4+rhythm page, SD-059): no two rows are closer than the smallest registry pitch.
    near_mm = 0.35 * min(spec.row_pitch_mm for spec in available_layouts().values() if spec.auto_detect)
    base = merge_baselines(row_baselines(ink, px_per_mm, min_height_mm=stroke_min_height_mm, bridge_mm=stroke_bridge_mm,
                                         exclude_boxes=exclude_boxes, smooth_mm=smooth_mm),
                           pulse_bottoms or [], px_per_mm, tol_mm=max(4.0, near_mm))
    if min_gap_frac and len(base) <= min_gap_max_rows:
        # One spurious row among a few real ones (a deep complex, a label line). Many "rows" are
        # the grid's lines in the mask (a phone photo): thinned, they passed for a 6x2 page and
        # the photo segmenter, which reads such pages, was never asked (ecgdig 1184-v4).
        base = drop_crowded_rows(ink, base, px_per_mm, min_gap_frac)
    n = len(base)
    pitch = float(np.median(np.diff(base))) / px_per_mm if n > 1 else None
    by_count, by_pitch = [], []
    trace_below = None
    for spec in available_layouts().values():
        if not spec.auto_detect:
            continue
        if spec.max_gap_ratio and n > 2:
            gaps = np.diff(sorted(base))
            if gaps.max() > spec.max_gap_ratio * max(1, gaps.min()):
                continue
        if spec.clear_below and spec.n_trace_rows == n and n > 1:
            if trace_below is None:
                trace_below = _trace_below(ink, base, px_per_mm, stroke_min_height_mm, stroke_bridge_mm, exclude_boxes)
            if trace_below:
                continue
        if spec.n_trace_rows == 1 and pulse_bottoms and len({int(y // (8 * px_per_mm)) for y in pulse_bottoms}) > 1:
            continue    # several pulses at different heights: not a single strip
        if spec.n_trace_rows == n:
            by_count.append(spec.name)
        tol = pitch_tol if spec.row_pitch_tol is None else spec.row_pitch_tol
        if pitch is not None and abs(pitch - spec.row_pitch_mm) <= tol * spec.row_pitch_mm:
            by_pitch.append(spec.name)
    if len(by_count) > 1:
        # Same row count (6x2 / 3x4+3rhythm): the rhythm strips' repeats decide (S2).
        name, settled = _by_repeats(by_count, ink, base, px_per_mm, stroke_min_height_mm, stroke_bridge_mm, exclude_boxes)
        if name is not None:
            return LayoutGuess(name, 0.9 if settled and name in by_pitch else 0.8 if settled else 0.4, n, pitch, base,
                               not settled, repeats_open=not settled)
    both = [x for x in by_count if x in by_pitch]
    if len(both) == 1:
        return LayoutGuess(both[0], 0.9, n, pitch, base, False)
    if len(by_count) == 1:
        return LayoutGuess(by_count[0], 0.7, n, pitch, base, False)
    if len(by_pitch) == 1:
        return LayoutGuess(by_pitch[0], 0.4, n, pitch, base, True)
    return LayoutGuess(None, 0.0, n, pitch, base, True)
