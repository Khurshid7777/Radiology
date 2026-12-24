"""Panels of a page from the layout registry: which lead is where, in pixels and seconds (TZ §5.6).

* **Rows**: the layout needs ``n`` trace rows; the detected baselines may include a
  stray one (a fold, a shadow edge). The subset of ``n`` baselines whose spacing best
  matches the registry pitch (or the median detected pitch when the printer uses
  another) is taken.
* **Time origin** ``x0``: where the traces start — after the calibration pulse of
  each row, the first trace ink near the baseline; the earliest start that another
  row confirms (a row starting off its baseline is found late).
* **Columns**: from the *calibrated* paper speed — column ``c`` of a row spans
  ``[x0 + c * panel_s * speed * ppm, ...)``, so a page is never stretched to the ink
  extent (the legacy reader did, and a desk edge or a shadow then shifted every
  column — M1, SD-019).
* The ink extent is still measured: its length in mm over the record length is an
  independent paper-speed estimate (``implied_speed``), offered as a candidate.
* **Strips** (``panel_gap_mm`` > 0, SD-059): the groups are separated by blank paper, so
  each column's start is read from the page — the first trace ink after a blank stretch
  of at least half the nominal gap — and the speed estimate is the median group width
  over ``panel_s``. Fewer groups than the layout has means the photo does not show the
  whole strip (``column_x0`` stays None).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, pairwise

import numpy as np

from ecgscan.layout.registry import LayoutSpec


@dataclass
class Panel:
    lead: str
    kind: str                  # panel | rhythm
    row: int
    t0_s: float
    t1_s: float
    x0: int
    x1: int
    baseline: float


@dataclass
class PageFrame:
    baselines: list[float]
    x0: float
    ink_x1: float | None
    implied_speed_mm_s: float | None
    pitch_px: float
    column_x0: list[float] | None = None     # strips: each group's start read from the page
    groups_found: int | None = None          # strips: groups of trace ink between blank gaps


def pick_rows(baselines: list[int], n: int, pitch_px: float | None) -> list[int] | None:
    """The ``n`` baselines (in order) whose consecutive gaps vary least (and match the pitch)."""
    b = sorted(baselines)
    if len(b) < n:
        b = fill_gaps(b, pitch_px)
    if len(b) < n:
        return None
    if len(b) == n:
        return b
    best, best_cost = None, np.inf
    combos = combinations(b, n) if len(b) <= 18 else [tuple(b[i:i + n]) for i in range(len(b) - n + 1)]
    for c in combos:
        d = np.diff(c)
        ref = pitch_px if pitch_px else float(np.median(d))
        cost = float(np.mean(np.abs(d - ref)) / ref) + float(np.std(d) / max(np.mean(d), 1.0))
        if cost < best_cost:
            best, best_cost = list(c), cost
    return best


def fill_gaps(baselines: list[int], pitch_px: float | None, tol: float = 0.15) -> list[int]:
    """Insert baselines into gaps that are a whole number (>1) of row pitches: a row whose
    flat segments are short (a low-amplitude or very busy lead) can miss the projection peak."""
    b = sorted(baselines)
    if len(b) < 2:
        return b
    d = np.diff(b)
    p = float(np.median(d))
    if pitch_px and abs(p - pitch_px) > 0.25 * pitch_px:
        p = float(pitch_px) if np.min(np.abs(d - pitch_px)) < tol * pitch_px else p
    out = [b[0]]
    for prev, nxt in pairwise(b):
        k = int(round((nxt - prev) / p))
        if k > 1 and abs((nxt - prev) - k * p) <= tol * p:
            out += [int(round(prev + j * (nxt - prev) / k)) for j in range(1, k)]
        out.append(nxt)
    return out


def pulses_before_rows(pulses: list, strokes: np.ndarray, baselines: list[int], px_per_mm: float,
                       trace_mm: float = 10.0, flat_mm: float = 1.5, same_mm: float = 1.0, wide_mm: float = 3.5) -> list:
    """D423: the pulses that can mark where the rows start. Calibration pulses stand one above another before
    the rows. A "pulse" with ``trace_mm`` of its row's trace to its left, or to the right of the pulses' column,
    is a wave taken for one (3 mm tall, a flat top): every row then started after it, and a 6x2 page was read
    0.3-2.4 s late, its first column ending in the second.

    Some printers draw a line before the pulse. It is flat (within ``flat_mm`` of the pulse's foot) and half of the
    rows have the same pulse at the same place; a wave has a curve to its left (437 records: 5 mm or more against
    0.4) and no equal in the other rows. A pulse may stand in every third or fourth row only: two rows are enough when it
    is ``wide_mm`` wide (0.2 s are 5 mm). Beats after a quiet line, drawn thick, are alike in two rows too: up to 2.9 mm."""
    if len(baselines) == 0 or not pulses:
        return list(pulses)
    rows = np.sort(np.asarray(baselines, float))
    half = int(0.45 * float(np.median(np.diff(rows)))) if len(rows) > 1 else int(12 * px_per_mm)

    def row(p) -> int:
        return int(np.argmin(np.abs(rows - p.bottom)))

    def in_rows(p) -> int:
        """Rows with the same pulse (place, height, width) as ``p``."""
        return len({row(q) for q in pulses if q.x_left < p.x_right and p.x_left < q.x_right
                    and abs(q.height_mm - p.height_mm) <= same_mm and abs(q.width_mm - p.width_mm) <= same_mm})

    before = []
    for p in sorted(pulses, key=lambda q: q.x_left):
        top = max(0, int(rows[row(p)]) - half)
        left = strokes[top:int(rows[row(p)]) + half + 1, :max(0, int(p.x_left - px_per_mm))]
        long = left.any(axis=0).sum() >= trace_mm * px_per_mm
        if long and in_rows(p) >= (2 if p.width_mm >= wide_mm else max(2, len(rows) / 2)):
            off = np.abs(np.flatnonzero(left.any(axis=1)) + top - p.bottom).max()
            long = off > flat_mm * px_per_mm              # a flat line before the pulse, not a trace
        if not long:
            before.append(p)
    columns: list[list] = []
    for p in before:
        if columns and p.x_left < columns[-1][0].x_right:
            columns[-1].append(p)
        else:
            columns.append([p])
    if not columns:
        return []
    most = max(len(c) for c in columns)
    k = next(i for i, c in enumerate(columns) if 2 * len(c) >= most)
    return [p for c in columns[:k + 1] for p in c]


def without_feet(mask: np.ndarray, pulses: list, px_per_mm: float, foot_mm: float = 3.0, gap_mm: float = 0.3) -> np.ndarray:
    """D423: ``mask`` less the ink that a pulse leaves to its right (its foot), when blank paper follows within ``foot_mm``.
    A pulse standing apart is not in the mask; with a line drawn before it it is, and the rows seemed to start at its
    foot, 3 mm early. A trace that goes on from the pulse without a gap stays."""
    out = mask
    band, foot, gap = (max(1, int(round(v * px_per_mm))) for v in (1.5, foot_mm, gap_mm))
    for p in pulses:
        y0, y1 = max(0, int(p.bottom) - band), int(p.bottom) + band + 1
        if not mask[y0:y1, int(p.x_left):int(p.x_right) + 1].any():
            continue
        after = mask[y0:y1, int(p.x_right) + 1:int(p.x_right) + 1 + foot + gap].any(axis=0)
        end = next((i for i in range(len(after) - gap + 1) if not after[i:i + gap].any()), None)
        if end:
            out = out.copy() if out is mask else out
            out[y0:y1, int(p.x_right) + 1:int(p.x_right) + 1 + end] = False
    return out


def trace_start(strokes: np.ndarray, baselines: list[float], px_per_mm: float, pulse_right: list[int],
                band_mm: float = 2.5, agree_mm: float = 1.5) -> tuple[float, float | None]:
    """(x0, ink right end): first/last long-stroke ink within ``band_mm`` of each baseline
    (after any calibration pulse); the start that rows agree on, the median end.

    D423: a trace that begins off its baseline enters the band late, and two such rows confirm each other (or
    all of them begin with the next column). The start is looked for over the rows' whole height too; an
    earlier one is taken."""
    tol = agree_mm * px_per_mm
    starts, ends = _row_ends(strokes, baselines, int(round(band_mm * px_per_mm)), px_per_mm, pulse_right)
    if not starts:
        return 0.0, None
    x0 = _common_start(starts, tol)
    if len(baselines) > 1:
        half = int(0.45 * float(np.median(np.diff(np.sort(np.asarray(baselines, float))))))
        whole = _common_start(_row_ends(strokes, baselines, half, px_per_mm, pulse_right)[0], tol)
        if x0 - whole > tol:
            x0 = whole
    return x0, float(np.median(ends))


def _row_ends(strokes: np.ndarray, baselines: list[float], band: int, px_per_mm: float,
              pulse_right: list[int]) -> tuple[list[int], list[int]]:
    """Per row, the first and the last column with ink within ``band`` px of its baseline, after the pulse."""
    h, w = strokes.shape
    starts, ends = [], []
    after = [p for p in pulse_right if p < w * 0.3]
    for yb in baselines:
        y0, y1 = max(0, int(yb) - band), min(h, int(yb) + band + 1)
        cols = np.flatnonzero(strokes[y0:y1].any(axis=0))
        if after:
            cols = cols[cols > max(after) + int(0.5 * px_per_mm)]
        if cols.size:
            starts.append(cols[0])
            ends.append(cols[-1])
    return starts, ends


def _common_start(starts: list[int], tol_px: float) -> float:
    """Every row starts at the same moment. A row whose trace begins off its baseline
    (baseline wander, a DC offset) is found late; the median of six rows with three late
    put a 6x2 page 176 ms off. The earliest start that another row confirms is taken."""
    s = sorted(starts)
    need = 2 if len(s) >= 2 else 1
    for i, x in enumerate(s):
        if sum(1 for y in s[i:] if y - x <= tol_px) >= need:
            return float(np.median([y for y in s[i:] if y - x <= tol_px]))
    return float(np.median(s))


def earlier_start(x0: float, pieces: np.ndarray, rows: list[int], px_per_mm: float, pulse_right: list[int],
                  agree_mm: float = 1.5) -> float:
    """D423: the rows' start read from short pieces of trace, when it is earlier than ``x0`` and a third of the rows
    (at least two) agree on it. The mask breaks a noisy trace into pieces shorter than a "long stroke": the first column of a
    6x2 page was not seen at all and the page began with its second (19841: 125 mm late). Only with the pulses'
    column found: without it a piece at the left edge could be anything."""
    if len(pulse_right) < 2 or len(rows) < 2:
        return x0
    tol = agree_mm * px_per_mm
    half = int(0.45 * float(np.median(np.diff(rows))))
    starts = sorted(_row_ends(pieces, rows, half, px_per_mm, pulse_right)[0])
    for i, x in enumerate(starts):
        same = [y for y in starts[i:] if y - x <= tol]
        if len(same) >= max(2, len(rows) / 3):
            start = float(np.median(same))
            return start if x0 - start > tol else x0
    return x0


def frame_page(layout: LayoutSpec, baselines: list[int], strokes: np.ndarray, px_per_mm: float,
               pulse_right: list[int], pieces: np.ndarray | None = None) -> PageFrame | None:
    rows = pick_rows(baselines, layout.n_trace_rows, layout.row_pitch_mm * px_per_mm)
    if rows is None:
        return None
    x0, x_end = trace_start(strokes, rows, px_per_mm, pulse_right)
    if pieces is not None and x_end is not None:
        x0 = earlier_start(x0, pieces, rows, px_per_mm, pulse_right)
    implied = None
    pitch = float(np.median(np.diff(rows))) if len(rows) > 1 else layout.row_pitch_mm * px_per_mm
    if layout.panel_gap_mm > 0:
        groups = strip_groups(strokes, rows, pitch, x0, x_end, px_per_mm, layout.panel_gap_mm)
        complete = len(groups) == layout.n_columns
        if groups:
            implied = float(np.median([b - a for a, b in groups])) / px_per_mm / layout.panel_s
        return PageFrame([float(r) for r in rows], x0, x_end, implied, pitch,
                         column_x0=[float(a) for a, _ in groups] if complete else None, groups_found=len(groups))
    if x_end is not None and x_end > x0:
        implied = (x_end - x0) / px_per_mm / layout.record_s
    return PageFrame([float(r) for r in rows], x0, x_end, implied, pitch)


def strip_groups(strokes: np.ndarray, rows: list[int], pitch_px: float, x0: float, x_end: float | None,
                 px_per_mm: float, gap_mm: float) -> list[tuple[float, float]]:
    """(start, end) of each run of trace ink across the rows, split where the paper is blank
    for at least half the nominal gap (the labels printed in a gap are not long strokes)."""
    if x_end is None or x_end <= x0:
        return []
    h, w = strokes.shape
    half = int(0.45 * pitch_px)
    cols = np.zeros(w, dtype=bool)
    for yb in rows:
        cols |= strokes[max(0, int(yb) - half):min(h, int(yb) + half + 1)].any(axis=0)
    a, b = int(round(x0)), int(round(x_end)) + 1
    ink = np.flatnonzero(cols[a:b]) + a
    if ink.size == 0:
        return []
    min_gap = 0.5 * gap_mm * px_per_mm
    breaks = np.flatnonzero(np.diff(ink) > min_gap)
    starts = [ink[0], *ink[breaks + 1]]
    ends = [*ink[breaks], ink[-1]]
    return [(float(s0), float(e0)) for s0, e0 in zip(starts, ends, strict=True)]


def panels(layout: LayoutSpec, frame: PageFrame, px_per_mm: float, speed_mm_s: float) -> list[Panel]:
    px_s = px_per_mm * speed_mm_s
    out = []
    for r, row in enumerate(layout.rows):
        for c, lead in enumerate(row):
            t0, t1 = c * layout.panel_s, (c + 1) * layout.panel_s
            xs = (frame.column_x0[c] if frame.column_x0 is not None
                  else frame.x0 + layout.column_offset_mm(c, speed_mm_s) * px_per_mm)
            out.append(Panel(lead, "panel", r, t0, t1, int(round(xs)), int(round(xs + layout.panel_s * px_s)),
                             frame.baselines[r]))
    for k, lead in enumerate(layout.rhythm):
        r = len(layout.rows) + k
        out.append(Panel(lead, "rhythm", r, 0.0, layout.record_s, int(round(frame.x0)),
                         int(round(frame.x0 + layout.record_s * px_s)), frame.baselines[r]))
    return out
