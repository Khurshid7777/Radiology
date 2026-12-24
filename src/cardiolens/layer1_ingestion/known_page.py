"""D420: read a photo of an ECG page whose blank form is known (the recorder's passport).

A passport (``configs/pages/<id>.yaml`` + ``<id>.png``) is the empty form — frame, lead labels, calibration pulses, grid —
with no trace and no patient, plus the place of every lead, the paper speed and the gain. The photo is matched to the form
(SIFT on its printed marks, a homography, then the local bend of the paper by the grid); the trace of each lead is followed
inside its own band. A page no passport matches returns None and goes the usual way (the scanner, then the readers).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from cardiolens.contracts.signal import Provenance, SignalRepresentation

NOTE = "known page: "
ROWS_CROSS_NOTE = "known page: the traces of two rows overlap"
HIDDEN_NOTE = "known page: the trace is not seen in "
TWICE_NOTE = "known page: the rhythm strip is unlike the same lead above"
NAMES_NOTE = "known page: the printed name cannot be told of "
SCALE = 2                    # the page is read at twice the passport image's resolution
MIN_MATCHES = 16             # inlier features of the first match
MIN_MARKS, LOCATE_TURNS, MIN_MARK_SCORE = 8, 8, 0.6     # marks a form must have; passes over them; likeness of one mark
STEP_MM = 75.0               # how far from a known point the next mark may be
# This is the form, and the photo lies on it: its marks are in place and its grid is on the form's. On our drawn sheets
# every exact read had 0.93 / 0.99 or more, another form 0.62 at most, a page laid wrong 0.80 of the grid at most (D420).
MIN_FOUND, MIN_LAID = 0.8, 0.9
CHECK_MM = 18.0
MIN_FIRST_FOUND = 0.6        # before the grid is asked; the pages read in the end had 0.74 or more
HIDDEN_COST = 0.25           # of a column passed under a printed mark: on ink 0, on bare paper 1
MARK_COST = 0.0              # ... of the way through a printed letter: an R wave crosses the label above it
MIN_SETTINGS = 0.80          # likeness of the worst letter or digit of the print
MIN_BESIDE = 0.5             # ... of the letters next to those numbers: "10/5mm/mV" pushes them away
MIN_LETTER = 0.77            # of a lead's name: likeness of its worst letter
MIN_SEEN = 0.6               # ... share of a letter no wave covers, or it has not been read
MIN_SEEN_CHEST = 0.75        # ... of a chest lead's: with a third of the digit under a wave V8 was read as V5, V9 as V2
MIN_AHEAD, MAX_MORE = 0.03, 0.5          # ... more like it than any other name by; other ink beside it, in letters
MIN_AFTER = 0.8             # ... share of the place after it no wave covers, where one more letter makes another name
MAX_GAP_S = 0.06             # of a lead without ink: longer, and a narrow QRS may be under it; whole own sheets had 0.02 at most
MAX_TWICE_GAP = 0.6          # a lead printed twice: rms of the difference over the larger,
MAX_TWICE_SHARE = 0.75       # ... and over that to the lead it is next like: 288 drawn strips of other leads had 0.86 or more
TEXT_MM = 2.5                # how far from its place a printed number or label is looked for: a corner of the sheet lies worst
HOME_COST = 0.001            # of a column passed a pixel away from the lead's own printed row
STEP_COST, PAPER_COST = 0.002, 0.05     # of a pixel up or down: always; more on bare paper
MAX_INK_LIKENESS = 0.995     # cosine of the two inks' colours above which they are one colour
GRID_WINDOWS_MM = ((26.0, 26.0, 18.0), (12.0, 12.0, 14.0))
MIN_GRID_SCORE, MIN_GRID_SHARE = 0.30, 0.15      # likeness of one window of the grid; share of the page it must cover
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


@dataclass(frozen=True)
class Page:
    id: str
    image: np.ndarray        # BGR, the empty form
    px_per_mm: float
    speed_mm_s: float
    gain_mm_mv: float
    windows: tuple[dict, ...]     # {lead, y, x0, x1, t0}: baseline row, columns (px of ``image``), start time (s)
    personal: tuple[tuple[int, int, int, int], ...]     # boxes that may carry a name or an id: never drawn
    settings: tuple          # x0, y0, x1, y1 of the digits of the printed speed and of the printed gain
    marks: np.ndarray        # mask of the printed marks (dark, not grid)
    keypoints: tuple
    descriptors: np.ndarray
    boxes: tuple             # the marks one by one: x0, y0, x1, y1
    centres: np.ndarray
    colour: np.ndarray | None        # see ``_grid_colour``
    grid_dark: float         # ink darker than this is not the grid's
    soft_marks: np.ndarray   # the form's ink, softened: what a mark is compared with


def _flat(gray: np.ndarray) -> np.ndarray:
    """Paper -> 230 whatever the light: divided by the local background."""
    import cv2

    small = cv2.resize(gray, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, 21), (gray.shape[1], gray.shape[0])).astype(np.float32)
    return np.clip(gray.astype(np.float32) / np.maximum(bg, 20) * 230, 0, 255).astype(np.uint8)


def _ink(bgr: np.ndarray) -> np.ndarray:
    """Darkness 0..1 in the red channel: a red grid is faint there, the black trace is not."""
    return np.clip(1.0 - _flat(bgr[:, :, 2]).astype(np.float32) / 230.0, 0.0, 1.0)


def _sift():
    import cv2

    return cv2.SIFT_create(8000, contrastThreshold=0.02)


def _ink_view(bgr: np.ndarray, px_per_mm: float | None = None) -> np.ndarray:
    """What the marks are searched on: the dark ink alone, softened (a faint grid and sensor noise give no features)."""
    import cv2

    soft = cv2.GaussianBlur(_ink(bgr), (0, 0), 1.2 if px_per_mm is None else 0.12 * px_per_mm)
    return (255 - np.clip((soft - 0.12) / 0.5, 0, 1) * 255).astype(np.uint8)


def load_page(yaml_path: Path) -> Page:
    import cv2
    import yaml

    d = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    img = cv2.imread(str(yaml_path.with_suffix(".png")))
    if img is None:
        raise ValueError(f"no image for the page passport {yaml_path.name}")
    personal = tuple(tuple(int(v) for v in b) for b in d["personal"])      # a passport must say where names are printed
    for x0, y0, x1, y1 in personal:
        img[y0:y1, x0:x1] = 255
    settings = tuple(tuple(int(v) for v in b) for b in d["settings"])      # ... and where its speed and gain are
    ppm = float(d["px_per_mm"])
    if d["speed_mm_s"] not in (25, 50) or d["gain_mm_mv"] not in (5, 10, 20):
        raise ValueError(f"page passport {yaml_path.name}: no recorder prints {d['speed_mm_s']} mm/s, {d['gain_mm_mv']} mm/mV")
    marks = (_ink(img) > 0.45).astype(np.uint8) * 255
    if wrong := _passport_faults(img, _ink(img) * (marks > 0), d["windows"], settings, ppm):
        raise ValueError(f"page passport {yaml_path.name}: {wrong}")
    kp, desc = _sift().detectAndCompute(_ink_view(img), cv2.dilate(marks, np.ones((25, 25), np.uint8)))
    boxes = _mark_boxes(marks, ppm)
    return Page(id=d["id"], image=img, px_per_mm=ppm, speed_mm_s=float(d["speed_mm_s"]), gain_mm_mv=float(d["gain_mm_mv"]),
                windows=tuple(d["windows"]), personal=personal, settings=settings, marks=marks, keypoints=tuple(k.pt for k in kp),
                descriptors=desc, boxes=boxes,
                centres=np.float32([((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in boxes]).reshape(-1, 2),
                soft_marks=cv2.GaussianBlur(_ink(img), (0, 0), 0.12 * ppm), colour=_grid_colour(img, marks),
                grid_dark=max(0.25, 1.5 * float(np.percentile(_ink(img)[marks == 0], 95))))


def _passport_faults(img: np.ndarray, print_: np.ndarray, windows: list[dict], settings: tuple, ppm: float) -> str | None:
    """What is wrong with a passport written by hand. Two leads named the wrong way round it cannot tell: look at
    ``tools/known_page/build.py --check``."""
    if {w["lead"] for w in windows} != set(LEADS):
        return "every one of the 12 leads must have its place"
    if len(settings) < 2 or not all(_glyphs(print_[y0:y1, x0:x1], ppm) for x0, y0, x1, y1 in settings):
        return "the digits of the printed speed and of the printed gain are not in their boxes"
    last = {}
    for w in windows:
        if not (0 <= w["x0"] < w["x1"] <= img.shape[1] and 0 < w["y"] < img.shape[0]):
            return f"the band of {w['lead']} leaves the page"
        if w["x1"] - w["x0"] < last.get(w["lead"], 0):
            return f"{w['lead']} is printed twice: the longer strip goes last"
        last[w["lead"]] = w["x1"] - w["x0"]
        x0, y0, x1, y1 = w["label"]
        n = len(_glyphs(print_[y0:y1, x0:x1], ppm))
        if n < 1 or (set(w["lead"]) == {"I"} and n != len(w["lead"])):
            return f"the label of {w['lead']} is not in its box"
    rows = np.where(img.max(axis=2) < 120, 0.0, 255.0 - img.min(axis=2)).mean(axis=0)         # its colour, without black print
    rows = np.convolve(rows, (0.25, 0.5, 0.25), "same")[2:-2]
    line = rows - np.convolve(rows, np.ones(int(6 * ppm)) / int(6 * ppm), "same")
    like = [float((line[:-k] * line[k:]).sum()) for k in range(1, int(27.5 * ppm) + 1)]            # the grid against itself, k px off
    five = max(like[int(4.9 * ppm) - 1:int(np.ceil(5.1 * ppm))])
    if five <= 0 or five < 0.9 * max(like[int(3 * ppm) - 1:int(7.5 * ppm)]) or max(like[int(2.4 * ppm) - 1:int(2.6 * ppm)]) > 0.9 * five:
        return f"its grid has no 5-mm lines {5 * ppm:g} px apart (px_per_mm)"
    far = like[int(22.6 * ppm) - 1:int(27.4 * ppm)]                 # five squares on, 1 % of the scale is 2 px
    if abs(int(np.argmax(far)) + int(22.6 * ppm) - 25 * ppm) > 0.25 * ppm:
        return f"its 25 mm are {int(np.argmax(far)) + int(22.6 * ppm)} px, not {25 * ppm:g} (px_per_mm)"
    return None


@lru_cache(maxsize=1)
def pages() -> tuple[Page, ...]:
    from cardiolens.config import configs_dir

    return tuple(load_page(p) for p in sorted((configs_dir() / "pages").glob("*.yaml")))


def match(img: np.ndarray, page: Page, features=None) -> tuple[np.ndarray, int, np.ndarray] | None:
    """(first placing photo -> passport image, inlier features, where they lie on the form) or None. Most marks sit in the header and on the left, so it
    is good near them only: ``locate`` carries it over the page."""
    import cv2

    f, kp, desc = features if features is not None else photo_features(img)
    if desc is None or len(kp) < MIN_MATCHES:
        return None
    pairs = cv2.BFMatcher().knnMatch(page.descriptors, desc, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < MIN_MATCHES:
        return None
    a = np.float32([page.keypoints[m.queryIdx] for m in good])
    b = np.float32([kp[m.trainIdx].pt for m in good]) / f
    cv2.setRNGSeed(0)
    # Turn, size and place only: the matches are mostly one line of the header, and any freer fit on it runs away on the far
    # side of the page (a perspective: 26 mm on our drawn sheets).
    aff, inl = cv2.estimateAffinePartial2D(b, a, method=cv2.RANSAC, ransacReprojThreshold=1.5 * page.px_per_mm, maxIters=5000)
    if aff is None or inl is None or int(inl.sum()) < MIN_MATCHES:
        return None
    if not 0.3 < abs(np.linalg.det(aff[:, :2])) ** 0.5 * max(img.shape[:2]) / max(page.image.shape[:2]) < 4.0:
        return None
    return np.vstack([aff, [0.0, 0.0, 1.0]]), int(inl.sum()), a[inl.ravel() > 0]


def _mark_boxes(marks: np.ndarray, px_per_mm: float) -> tuple[tuple[int, int, int, int], ...]:
    """The printed marks one by one (a label, a pulse, a word): boxes x0, y0, x1, y1 on the form."""
    import cv2

    k = max(3, int(round(1.2 * px_per_mm)))
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(marks, np.ones((k, k), np.uint8)))
    h, w = marks.shape
    boxes = []
    for x, y, bw, bh, _area in st[1:n]:
        if max(bw, bh) < 2.0 * px_per_mm or max(bw, bh) > 40.0 * px_per_mm or bh - k < 1.0 * px_per_mm:
            continue             # too small or too long to place, or a flat leftover of a trace
        boxes.append((max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)))
    return tuple(boxes)


@dataclass
class Placed:
    """Where the photo lies on the form: ``hom`` (photo -> form), then ``field`` (the paper's own bend, px of the form)."""

    hom: np.ndarray
    field: np.ndarray | None
    found: int               # marks seen where the form has them
    total: int
    laid: float              # share of the page where the photo's grid lies on the form's


def _plane(src: np.ndarray, dst: np.ndarray, size: tuple[int, int], px_per_mm: float) -> np.ndarray | None:
    """The plane that carries ``src`` onto ``dst``: a perspective only when the points hold the page on all sides."""
    import cv2

    cv2.setRNGSeed(0)
    if len(dst) >= 12 and (np.ptp(dst, axis=0) / np.float32(size)).min() > 0.5:
        fix, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0 * px_per_mm)
        if fix is not None and inl.sum() >= 0.6 * len(dst):
            return fix
    wide = (np.ptp(dst, axis=0) / np.float32(size)).min() > 0.25
    fit = cv2.estimateAffine2D if wide else cv2.estimateAffinePartial2D
    aff, inl = fit(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0 * px_per_mm)
    return None if aff is None or inl.sum() < 4 else np.vstack([aff, [0.0, 0.0, 1.0]])


def _spread(points: np.ndarray, shift: np.ndarray, shape: tuple[int, int], reach_px: float) -> np.ndarray:
    """Shifts known at a few points -> a smooth field over the page, fading to nothing far from them all."""
    import cv2

    h, w = shape
    cell = 16
    gy, gx = np.mgrid[0:h + cell:cell, 0:w + cell:cell].astype(np.float32)
    d2 = (gx[..., None] - points[:, 0]) ** 2 + (gy[..., None] - points[:, 1]) ** 2
    k = np.exp(-d2 / (2 * reach_px**2)) + 1e-12
    out = ((k @ shift.astype(np.float32)) / (k.sum(axis=2, keepdims=True) + 0.05)).astype(np.float32)
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32) / cell, np.arange(h, dtype=np.float32) / cell)
    return cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _lay(img: np.ndarray, hom: np.ndarray, field: np.ndarray | None, shape: tuple[int, int], scale: int = 1,
         white: bool = False) -> np.ndarray:
    """The photo resampled once onto the form (``scale`` times its resolution)."""
    import cv2

    h, w = shape
    gx, gy = np.meshgrid(np.arange(w * scale, dtype=np.float32) / scale, np.arange(h * scale, dtype=np.float32) / scale)
    if field is not None:
        size = (w * scale, h * scale)
        gx, gy = (g + (field[..., c] if scale == 1 else cv2.resize(field[..., c], size)) for c, g in ((0, gx), (1, gy)))
    back = np.linalg.inv(hom)
    d = back[2, 0] * gx + back[2, 1] * gy + back[2, 2]
    mx, my = ((back[i, 0] * gx + back[i, 1] * gy + back[i, 2]) / d for i in (0, 1))
    how = {"borderMode": cv2.BORDER_CONSTANT, "borderValue": (255, 255, 255)} if white else {"borderMode": cv2.BORDER_REPLICATE}
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, **how)


def locate(img: np.ndarray, page: Page, hom: np.ndarray, seeds: np.ndarray) -> Placed | None:
    """Carry the first match over the whole page, from its features (``seeds``) outwards. The marks go first, each looked for
    only next to known points; then the grid, whose shift is followed cell by cell from the marks to where there are none;
    then the marks once more, now everywhere: how many are in place says whether this is the form."""
    shape = page.image.shape[:2]
    centres = page.centres
    if len(centres) < MIN_MARKS:
        return None
    known, field, found = seeds, None, -1
    for _turn in range(LOCATE_TURNS):
        index, off = _seek_marks(_lay(img, hom, field, shape, white=True), page, _far(centres, known))
        fitted = _fit(centres[index], off, field, page, 18.0)
        if fitted is None:
            return None
        fix, field, at = fitted
        hom, known = fix @ hom, np.vstack([seeds, at])
        if len(at) <= found:
            break
        found = len(at)
    if found < MIN_FIRST_FOUND * len(centres):    # another form; the grid takes seconds and will not mend it
        return None
    ref = _grid_view(page.image, page)
    for windows in GRID_WINDOWS_MM:              # wide windows first; crumpled paper bends inside them and needs small ones
        went = False
        for win_mm in windows:
            at, off = _grid_shifts(ref, _grid_view(_lay(img, hom, field, shape), page), page, win_mm, known)
            fitted = _fit(at, off, field, page, 0.4 * win_mm) if len(at) else None
            if fitted is None:
                break
            fix, field, known = fitted
            hom, went = fix @ hom, True
        if went:
            break
    index, _off = _seek_marks(_lay(img, hom, field, shape, white=True), page, np.zeros(len(centres)))
    # The last word is the grid's: over how much of the page it lies on the form's own.
    every = np.float32([(x, y) for y in range(0, shape[0], int(8 * page.px_per_mm)) for x in range(0, shape[1], int(8 * page.px_per_mm))])
    _at, off = _grid_shifts(ref, _grid_view(_lay(img, hom, field, shape), page), page, CHECK_MM, every)
    r = int(CHECK_MM * page.px_per_mm) // 2
    windows = len(range(r, shape[0] - r + 1, r)) * len(range(r, shape[1] - r + 1, r))
    laid = int((np.abs(off).max(axis=1) < 0.5 * page.px_per_mm).sum()) / windows if len(off) else 0.0
    return Placed(hom, field, len(index), len(centres), laid)


def _far(points: np.ndarray, known: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points[:, None] - known[None], axis=2).min(axis=1)


def _seek_marks(flat: np.ndarray, page: Page, far: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(marks seen on the laid photo, their shifts): the further from a known point, the wider the search."""
    import cv2

    ppm = page.px_per_mm
    got = cv2.GaussianBlur(_ink(flat), (0, 0), 0.12 * ppm)
    index, off = [], []
    for i in np.nonzero(far < STEP_MM * ppm)[0]:
        x0, y0, x1, y1 = page.boxes[i]
        r = int(2.0 * ppm + 0.07 * far[i])
        area = cv2.copyMakeBorder(got, r, r, r, r, cv2.BORDER_CONSTANT, value=0)[y0:y1 + 2 * r, x0:x1 + 2 * r]
        _, top, _, at = cv2.minMaxLoc(cv2.matchTemplate(area, page.soft_marks[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED))
        if top >= MIN_MARK_SCORE:
            index.append(i)
            off.append((at[0] - r, at[1] - r))
    return np.array(index, int), np.float32(off).reshape(-1, 2)


def _fit(at: np.ndarray, off: np.ndarray, field, page: Page, reach_mm: float):
    """Points of the form seen shifted by ``off`` on the laid photo -> (correction of the plane, the paper's bend it leaves,
    the points that agree with their neighbours) or None when too few do."""
    import cv2

    if len(at) < 4:
        return None
    h, w = page.image.shape[:2]
    ppm = page.px_per_mm
    whole = off if field is None else off + np.float32([field[min(h - 1, int(y)), min(w - 1, int(x))] for x, y in at])
    src = at + whole
    fix = _plane(src, at, (w, h), ppm)
    if fix is None:
        return None
    left = cv2.perspectiveTransform(src[None].astype(np.float32), fix)[0] - at
    keep = np.zeros(len(at), bool)
    for i, c in enumerate(at):                   # a point agrees with its neighbours, or it is something else's ink
        away = np.linalg.norm(at - c, axis=1)
        peers = np.argsort(away)[1:6]
        slack = 2.0 * ppm + 0.05 * float(np.median(away[peers]))
        keep[i] = np.abs(np.median(left[peers], axis=0) - left[i]).max() < slack
    if keep.sum() < 4:
        return None
    return fix, _spread(at[keep], left[keep], (h, w), reach_mm * ppm), at[keep]


def _grid_shifts(ref: np.ndarray, got: np.ndarray, page: Page, win_mm: float, known: np.ndarray):
    """(points of the form, shift of the photo's grid there); nothing when too little of the page tells it. A grid repeats
    itself, so it is followed from the windows next to known points to their neighbours: each is looked for within half a
    cell of where the found ones around it say it lies."""
    import cv2

    h, w = ref.shape
    ppm = page.px_per_mm
    r, half = int(win_mm * ppm) // 2, int(2.4 * ppm)
    xs, ys = np.arange(r, w - r + 1, r), np.arange(r, h - r + 1, r)
    where = np.float32([(x, y) for y in ys for x in xs])
    far = _far(where, known).reshape(len(ys), len(xs))
    pad = 6 * half
    wide = cv2.copyMakeBorder(got, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    done, tried, val = np.zeros(far.shape, bool), np.zeros(far.shape, int), np.zeros((*far.shape, 2), np.float32)

    def look(i: int, j: int, guess: np.ndarray) -> bool:
        gx, gy = (int(round(float(np.clip(v, half - pad, pad - half)))) for v in guess)
        x0, y0 = xs[j] - r + pad + gx - half, ys[i] - r + pad + gy - half
        score = cv2.matchTemplate(wide[y0:y0 + 2 * (r + half), x0:x0 + 2 * (r + half)],
                                  ref[ys[i] - r:ys[i] + r, xs[j] - r:xs[j] + r], cv2.TM_CCOEFF_NORMED)
        _, top, _, (px, py) = cv2.minMaxLoc(score)
        if top < MIN_GRID_SCORE or not (1 <= px < score.shape[1] - 1 and 1 <= py < score.shape[0] - 1):
            return False
        sub = []
        for a, b, c in ((score[py, px - 1], top, score[py, px + 1]), (score[py - 1, px], top, score[py + 1, px])):
            sub.append(0.5 * (a - c) / min(a - 2 * b + c, -1e-6))
        val[i, j] = gx + px - half + sub[0], gy + py - half + sub[1]
        return True

    for i, j in zip(*np.nonzero(far < 0.8 * r), strict=True):
        done[i, j] = look(i, j, np.zeros(2))
    grew = done.sum() >= 3
    while grew:
        grew = False
        for i, j in sorted(zip(*np.nonzero(~done), strict=True), key=lambda c: far[c]):
            i0, j0 = max(0, i - 2), max(0, j - 2)
            near = done[i0:i + 3, j0:j + 3]
            if near.sum() < 3 or near.sum() <= tried[i, j]:
                continue
            tried[i, j] = near.sum()
            gi, gj = np.nonzero(near)
            pts, here = np.column_stack([gi + i0 - i, gj + j0 - j, np.ones(len(gi))]), val[i0:i + 3, j0:j + 3][near]
            guess = np.median(here, axis=0)
            if len(gi) >= 6 and np.linalg.matrix_rank(pts) == 3:
                guess = np.linalg.lstsq(pts, here, rcond=None)[0][2]
            if look(i, j, guess):
                done[i, j] = grew = True
    if done.sum() < MIN_GRID_SHARE * done.size:
        done[:] = False
    return where[done.ravel()], val[done]


def printed_settings(black: np.ndarray, page: Page) -> float:
    """Likeness of the worst digit of the printed speed and gain. The form is the same at 20 mm/mV and at "10/5 mm/mV":
    every other mark is in place (D420). ``black``: the black ink of the laid photo, marks included."""
    import cv2

    size = black.shape[1::-1]
    own = _ink(cv2.resize(page.image, size)) * cv2.resize(page.marks, size).clip(0, 1)
    ppm = page.px_per_mm * SCALE
    got, soft = _soften(black, ppm), _soften(own, ppm)
    least, play = 1.0, int(0.2 * ppm)

    def likeness(x0, y0, x1, y1, dx, dy) -> float:
        a, b = max(x0 - play, 0), max(y0 - play, 0)
        return _seek(got, soft[b:y1 + play, a:x1 + play], a + dx, b + dy, play)[1]

    for box in page.settings:
        x0, y0, x1, y1 = (int(v * SCALE) for v in box)
        (dx, dy), _ = _seek(got, soft[y0:y1, x0:x1], x0, y0, int(TEXT_MM * ppm))
        beside = y1 - y0
        for gx0, gy0, gx1, gy1 in _glyphs(own[y0:y1], ppm):      # letter by letter: 20 is half of a 10; and the next ones
            if gx1 > x0 - beside and gx0 < x1 + beside:          # of the line: "10/5mm" pushes them out of their place
                like, inside = likeness(gx0, y0 + gy0, gx1, y0 + gy1, dx, dy), x0 <= gx0 and gx1 <= x1
                least = min(least, like if inside else 1.0 if like >= MIN_BESIDE else 0.0)
        if _more_print(black, own, (x0, y0, x1, y1), (dx, dy), ppm):
            least = 0.0
    return least


def lead_names(black: np.ndarray, page: Page, drawn: list) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """Whose names stand at the leads -> (leads named otherwise, leads whose name cannot be told, is the name of the lead
    printed again, the rhythm strip, surely its own; when it is not, its curve is asked). The followed lines are
    taken away first, so that a wave is neither an extra letter nor a cover for one: what is left must be the form's own
    name, more like it than any other name of the form, letter by letter, with nothing beside it (V4 is not V4R). A limb
    lead's name under a wave is told by the others: a recorder prints no lead twice. A chest lead's is not: the digit may be
    that of a lead the form does not have (V7 read as V1 made RBBB of LBBB)."""
    import cv2

    size = black.shape[1::-1]
    own = _ink(cv2.resize(page.image, size)) * cv2.resize(page.marks, size).clip(0, 1)
    ppm = page.px_per_mm * SCALE
    form = (own > 0.5).astype(np.uint8)
    core = cv2.erode(form, np.ones((3, 3), np.uint8)).astype(np.float32)
    smooth = cv2.GaussianBlur(black, (3, 3), 0)
    dark = (smooth > 0.5 * float(np.median(smooth[core > 0]))).astype(np.uint8)
    got, soft = _soften(black, ppm), _soften(own, ppm)
    line = np.zeros_like(dark)
    for x0, y in drawn:
        pts = np.column_stack([x0 + np.arange(len(y)), np.rint(y)]).astype(np.int32)
        cv2.polylines(line, [pts.reshape(-1, 1, 2)], False, 1, _stroke(dark, drawn) + 6)
    bare = line == 0
    first, strips = {}, {}
    for w in page.windows:
        (strips if w["lead"] in first else first)[w["lead"]] = tuple(int(v * SCALE) for v in w["label"])
    letter = float(np.mean([form[b:d, a:c].sum() / len(_glyphs(own[b:d, a:c], ppm)) for a, b, c, d in first.values()]))   # its ink
    pad, r = int(0.4 * ppm), int(0.2 * ppm)
    state, rival, again = {}, {}, {}
    for named, lead, (x0, y0, x1, y1) in [(state, *v) for v in first.items()] + [(again, *v) for v in strips.items()]:
        (dx, dy), _ = _cover(dark.astype(np.float32), core[y0:y1, x0:x1], x0, y0, pad)
        like = {}
        for k, (a, b, c, d) in first.items():                    # each name of the form laid where this one stands
            t = _around(soft, (y1 - y0 + 2 * pad, max(x1 - x0, c - a) + 2 * pad), a - pad, b - pad, 0)
            like[k] = _alike(got, bare, t, x0 + dx - pad, y0 + dy - pad, r - 1, 2)
        next_like = max((k for k in like if k != lead), key=like.get)
        if named is state:
            rival[lead] = {next_like}
        ahead = like[lead] - like[next_like]
        worst, last, seen = 1.0, 1.0, []
        for a, b, c, d in _glyphs(own[y0:y1, x0:x1], ppm):
            t = _around(soft, (d - b + 2 * r, c - a + 2 * r), x0 + a - r, y0 + b - r, 0)
            xa, ya = x0 + a + dx - r, y0 + b + dy - r
            last = float(_around(bare.astype(np.uint8), t.shape, xa, ya, 0).mean())
            seen.append(last)
            if last > MIN_SEEN:
                worst = min(worst, _alike(got, bare, t, xa, ya, r))
        h = y1 - y0                                              # one letter before the name to two after it
        box = (int(1.3 * h), x1 - x0 + int(2.1 * h)), x0 - h // 2, y0 - int(0.15 * h)
        mine = cv2.dilate(_around(form, *box, 0), np.ones((7, 7), np.uint8))
        rest = _around(dark * bare, box[0], box[1] + dx, box[2] + dy, 0) * (1 - mine)
        more = float(cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).sum()) / letter
        room = int((0.7 if lead[0] == "V" else 0.35) * h)        # an R after V4, one more stroke after I
        after = float(_around(bare.astype(np.uint8), (h, room), x1 + dx, y0 + dy, 0).mean())
        longer = {"I": {"II", "III"}, "II": {"III"}}.get(lead, set()) if after < MIN_AFTER else set()      # what it may be
        if named is state:
            rival[lead] |= longer & first.keys()
        if max(seen) < 0.4 and more <= MAX_MORE:
            named[lead] = "which"
        elif ahead < -MIN_AHEAD or worst < MIN_LETTER - 0.12 or more > 1.6:
            named[lead] = "other"
        elif worst < MIN_LETTER or more > MAX_MORE:
            named[lead] = "unlike"
        elif longer or ahead < MIN_AHEAD or min(seen) <= (MIN_SEEN_CHEST if lead[0] == "V" else MIN_SEEN):
            named[lead] = "which"                                # half a stroke under a wave: II read as I
        else:
            named[lead] = "hidden" if lead[0] == "V" and after < MIN_AFTER else "own"         # half an R: V4R read as V4
    limbs = [k for k in LEADS[:6] if k in state]
    for k in limbs[::-1]:                                        # II first: once it is told, I is
        if state[k] == "which" and (all(state[q] == "own" for q in rival[k]) or all(state[q] == "own" for q in limbs if q != k)):
            state[k] = "own"
    return (tuple(k for k, v in state.items() if v == "other"), tuple(k for k, v in state.items() if v not in ("own", "other")),
            all(v == "own" for v in again.values()))


def _stroke(dark: np.ndarray, drawn: list) -> int:
    """How thick the followed line is on the photo, px: over its flat columns the dark run is the pen's width."""
    runs = [int(dark[max(0, int(y[t]) - 12):int(y[t]) + 13, x0 + t].sum()) for x0, y in drawn for t in range(0, len(y), 25)]
    return int(np.median([v for v in runs if v] or [0]))


def _alike(got: np.ndarray, bare: np.ndarray, t: np.ndarray, x: int, y: int, r: int, step: int = 1) -> float:
    """Likeness of a template to the photo within ``r`` px of (x, y), over the pixels no followed line crosses (every
    ``step``-th of them)."""
    h, w = t.shape
    best = 0.0
    field, free = _around(got, (h, w), x, y, r), _around(bare.astype(np.uint8), (h, w), x, y, r) > 0
    t = t[::step, ::step]
    for i in range(0, 2 * r + 1, step):
        for j in range(0, 2 * r + 1, step):
            on = free[i:i + h:step, j:j + w:step]
            if on.sum() < 30:
                continue
            a, b = field[i:i + h:step, j:j + w:step][on], t[on]
            a, b = a - a.mean(), b - b.mean()
            best = max(best, float((a * b).sum() / max(float(np.sqrt((a * a).sum() * (b * b).sum())), 1e-6)))
    return best


def _cover(dark: np.ndarray, core: np.ndarray, x: int, y: int, r: int) -> tuple[tuple[int, int], float]:
    """(shift, share of the strokes that are dark on the photo) of the best place within ``r`` px of (x, y)."""
    import cv2

    _, top, _, at = cv2.minMaxLoc(cv2.matchTemplate(_around(dark, core.shape, x, y, r), core, cv2.TM_CCORR))
    return (at[0] - r, at[1] - r), float(top) / max(float(core.sum()), 1.0)


def _around(img: np.ndarray, size: tuple[int, int], x: int, y: int, r: int) -> np.ndarray:
    """The part of a picture of ``size`` at (x, y) with ``r`` px more on every side; nothing beyond its edges."""
    h, w = size
    out = np.zeros((h + 2 * r, w + 2 * r), img.dtype)
    x0, y0, x1, y1 = max(x - r, 0), max(y - r, 0), min(x + w + r, img.shape[1]), min(y + h + r, img.shape[0])
    if x1 > x0 and y1 > y0:
        out[y0 - y + r:y1 - y + r, x0 - x + r:x1 - x + r] = img[y0:y1, x0:x1]
    return out


def _soften(ink: np.ndarray, ppm: float) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(ink.astype(np.float32), (0, 0), 0.10 * ppm)


def _seek(got: np.ndarray, template: np.ndarray, x: int, y: int, r: int) -> tuple[tuple[int, int], float]:
    """(shift, likeness) of the best place of a template within ``r`` px of (x, y)."""
    import cv2

    _, top, _, at = cv2.minMaxLoc(cv2.matchTemplate(_around(got, template.shape, x, y, r), template, cv2.TM_CCOEFF_NORMED))
    return (at[0] - r, at[1] - r), float(top)


def _glyphs(ink: np.ndarray, ppm: float) -> list[tuple[int, int, int, int]]:
    """Boxes of the letters and digits of a line of print."""
    import cv2

    n, _, st, _ = cv2.connectedComponentsWithStats((ink > 0.4).astype(np.uint8))
    return [(x, y, x + w, y + h) for x, y, w, h, _ in st[1:n] if h > 0.6 * ppm]


def _more_print(black: np.ndarray, own: np.ndarray, box, shift: tuple[int, int], ppm: float) -> bool:
    """Does a letter or a digit that the form does not have stand right beside its print ("10" -> "10/5", "V4" -> "V4R")?
    It is of the print's own height and on its line; a wave of the trace is not."""
    import cv2

    x0, y0, x1, y1 = box
    rows = np.flatnonzero((own[y0:y1, x0:x1] > 0.4).any(axis=1))
    if not len(rows):
        return True
    y0, y1 = y0 + int(rows[0]), y0 + int(rows[-1]) + 1
    tall = y1 - y0
    ax0, ay0 = max(0, x0 - tall), max(0, y0 - int(0.6 * tall))
    here = own[ay0:y1 + int(0.6 * tall), ax0:x1 + tall] > 0.25
    there = np.zeros(here.shape, np.float32)
    bx, by = max(0, ax0 + shift[0]), max(0, ay0 + shift[1])
    part = black[by:by + here.shape[0], bx:bx + here.shape[1]]
    there[:part.shape[0], :part.shape[1]] = part
    k = 2 * int(0.35 * ppm) + 1
    extra = (there > 0.5) & (cv2.dilate(here.astype(np.uint8), np.ones((k, k), np.uint8)) == 0)
    n, _, st, _ = cv2.connectedComponentsWithStats(extra.astype(np.uint8))
    top, end = y0 - ay0, y1 - ay0
    return any(0.6 * tall < h < 1.6 * tall and y > 0 and y + h < extra.shape[0] and min(y + h, end) - max(y, top) > 0.6 * tall
               for _, y, _, h, _ in st[1:n])


def photo_features(img: np.ndarray):
    import cv2

    f = min(1.0, 2600 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    kp, desc = _sift().detectAndCompute(_ink_view(small), None)
    return f, kp, desc


def _grid_view(bgr: np.ndarray, page: Page) -> np.ndarray:
    """The grid alone. A coloured one by its colour (shade and black ink have none); a grey one without the dark ink: the
    trace is not on the form and would pull the shifts."""
    import cv2

    ppm = page.px_per_mm
    if page.colour is not None:
        im = cv2.GaussianBlur(bgr, (0, 0), 0.12 * ppm).astype(np.float32)
        view = im @ page.colour / np.maximum(im.max(axis=2), 30.0)
    else:
        ink = _ink(bgr)
        dark = cv2.dilate((ink > page.grid_dark).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        view = cv2.GaussianBlur(_flat(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)), (0, 0), 0.12 * ppm).astype(np.float32) / 230
        view[dark] = float(np.median(view[~dark])) if (~dark).any() else 1.0
    return view - cv2.blur(view, (int(5 * ppm), int(5 * ppm)))


def _grid_colour(img: np.ndarray, marks: np.ndarray) -> np.ndarray | None:
    """Channel weights (sum 0) that show the form's grid and not its paper or ink; None for a grey grid."""
    px = img[marks == 0].astype(np.float32)
    lum = px.min(axis=1)
    grid, paper = px[lum < np.percentile(lum, 10)].mean(axis=0), px[lum > np.percentile(lum, 60)].mean(axis=0)
    drop = 1.0 - grid / np.maximum(paper, 1.0)               # how much of each channel the grid's ink takes
    drop -= drop.mean()
    return (drop / np.abs(drop).max()).astype(np.float32) if np.ptp(drop) > 0.08 else None


def _density(bgr: np.ndarray) -> np.ndarray:
    """Optical density of the ink in every channel, paper = 0: inks printed over each other add up in it."""
    return np.dstack([-np.log(np.clip(_flat(bgr[:, :, c]).astype(np.float32) / 230.0, 0.03, 1.0)) for c in range(3)])


def trace_ink(flat: np.ndarray, page: Page) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ink that is not the form's own, 0..1; where the form's marks hide what is under them; all black ink, marks too).
    A coloured grid is told from the black trace by its colour, wherever its lines lie; both inks are looked up on this very
    photo, where the form says they are: black on the marks, the grid's on its darkest lines. A grid of the marks' own
    colour is taken off where the form has it. A shadow or a stain is wider than any line of a trace and goes too."""
    import cv2

    h, w = flat.shape[:2]
    big = cv2.resize(page.image, (w, h))
    printed = cv2.resize(page.marks, (w, h))
    marks = cv2.dilate(printed, np.ones((7, 7), np.uint8)) > 0
    form, dens = _density(big).sum(axis=2), _density(flat)
    form[marks] = 0.0
    lines = form > max(float(np.percentile(form[::4, ::4], 97)), 0.05)
    black, hue = (np.median(dens[at], axis=0) if at.any() else np.ones(3)
                  for at in (cv2.erode(printed, np.ones((3, 3), np.uint8)) > 0, lines))
    black, hue = (v / max(float(np.linalg.norm(v)), 1e-3) for v in (black, hue))
    if float(black @ hue) < MAX_INK_LIKENESS:
        out = 1.0 - np.exp(-np.clip(dens @ np.linalg.pinv(np.column_stack([black, hue]))[0].astype(np.float32), 0, None))
    else:
        ink = _ink(flat)
        near = cv2.dilate(_ink(big), np.ones((3, 3), np.uint8))
        grid = (near > 0.10) & ~marks
        dark = float(np.median(ink[grid])) if grid.any() else 0.0
        out = np.where(grid, np.clip(ink - dark, 0, 1), ink)
    k = int(1.6 * page.px_per_mm * w / page.image.shape[1]) | 1
    out = out.astype(np.float32)
    black = out.copy()
    wide = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    out -= np.where(wide < 0.6, wide, 0.0)           # as dark as ink it is ink: tall waves run together
    out[marks] = 0.0
    return out, marks, black


def follow(ink: np.ndarray, hidden: np.ndarray, centre: float, marks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The darkest continuous line through a band, column by column -> (row of every column, was there ink in it).
    Moving up or down along ink is next to free, over bare paper it is dear: a tall wave is followed to its tip, a speck
    off the line is not worth the way. Where a printed mark stands on the line (``hidden``) the line may well go on; through
    the letters of a label (``marks``) a wave may pass on its way up, but the line does not run there."""
    import cv2

    a = cv2.GaussianBlur(ink, (3, 3), 0)
    n, m = a.shape
    level = max(float(np.percentile(a, 99.7)), 0.15)
    cost = np.where(hidden, HIDDEN_COST, 1.0 - np.clip(a / level, 0, 1)).astype(np.float64)
    bare = cost.copy() if marks is None else np.where(marks, np.minimum(cost, MARK_COST), cost)
    cost += HOME_COST * np.abs(np.arange(n) - centre)[:, None]
    acc = cost[:, 0].copy()
    back = np.empty((m, n), np.int32)
    rows = np.arange(n)
    for t in range(1, m):
        way = np.cumsum(STEP_COST + PAPER_COST * np.minimum(bare[:, t - 1], bare[:, t]))      # up to a row, from the top
        down, up = acc - way, (acc + way)[::-1]
        low, high = np.minimum.accumulate(down), np.minimum.accumulate(up)[::-1]
        at_low = np.maximum.accumulate(np.where(down <= low, rows, 0))
        at_high = n - 1 - np.maximum.accumulate(np.where(up <= high[::-1], rows, 0))[::-1]
        below = low + way <= high - way
        back[t] = np.where(below, at_low, at_high)
        acc = np.where(below, low + way, high - way) + cost[:, t]
    path = np.empty(m, np.int32)
    path[-1] = int(acc.argmin())
    for t in range(m - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    y, seen = path.astype(np.float64), np.zeros(m, bool)
    top, bottom = path.astype(np.float64), path.astype(np.float64)
    on = a > 0.5 * level
    for t in range(m):
        q = path[t]
        lo = max(0, q - 5)
        c = a[lo:lo + 11, t]
        if c.max() <= 0.35 * level:
            continue
        seen[t] = True
        y[t] = lo + float((c * np.arange(len(c))).sum() / c.sum())
        q = lo + int(c.argmax())
        if on[q, t]:
            i = j = q
            while i > 0 and on[i - 1, t]:
                i -= 1
            while j < n - 1 and on[j + 1, t]:
                j += 1
            top[t], bottom[t] = i, j
    run = bottom - top
    stroke = float(np.median(run[run > 0])) if (run > 0).any() else 0.0
    for t in np.nonzero(run > 2.0 * stroke + 2)[0]:       # a steep part: the column holds a stretch of the trace
        near = slice(max(0, t - 4), t + 5)
        if top[t] <= top[near].min():
            y[t] = top[t] + stroke / 2
        elif bottom[t] >= bottom[near].max():
            y[t] = bottom[t] - stroke / 2
    if seen.any():                               # no ink (a mark was there, the end of the trace): held between what was seen
        y = np.interp(np.arange(m), np.flatnonzero(seen), y[seen])
    return y, seen


def _follow_rows(ink: np.ndarray, hidden: np.ndarray, page: Page, half: int, fs: float):
    """Every lead's line -> ([(left, rows)], [the longest stretch without ink, s], do the lines of two rows overlap).
    A tall wave that reaches the next row's line cannot be told from it by the ink alone (D420: V3, V4 of a 6x2 page took
    each other's R and S, r 0.2-0.5, with the baseline, ST and T read right), nor can one that leaves its band."""
    import cv2

    drawn, gaps, cross = [], [], False
    on_line = int(1.5 * page.px_per_mm * SCALE)
    letters = np.zeros_like(hidden)
    for w in page.windows:
        a, b, c, d = (int(v * SCALE) for v in w["label"])
        letters[b - 4:d + 4, a - 4:c + 4] = hidden[b - 4:d + 4, a - 4:c + 4]
    for w in page.windows:
        x0, x1, yc = int(w["x0"] * SCALE), int(w["x1"] * SCALE), int(w["y"] * SCALE)
        top = max(0, yc - half)
        band = ink[top:yc + half, x0:x1]
        marks, names = hidden[top:yc + half, x0:x1], letters[top:yc + half, x0:x1]
        under = marks & marks[yc - top - on_line:yc - top + on_line].any(axis=0)
        y, seen = follow(band, under, yc - top, names)
        cross = cross or bool(((y < 4) | (y > len(band) - 5)).any())
        drawn.append((x0, y + top))
        bare = np.flatnonzero(np.diff(np.pad(~(seen | under.any(axis=0)), 1).astype(np.int8)))
        gaps.append(float((bare[1::2] - bare[::2]).max() / fs) if len(bare) else 0.0)
    near = np.ones((1, 2 * int(0.06 * fs) + 1), np.uint8)          # the two waves belong to one beat
    for (xa, ya), (xb, yb) in itertools.permutations(drawn, 2):
        x0, x1 = max(xa, xb), min(xa + len(ya), xb + len(yb))
        if x1 - x0 < len(near[0]) or np.median(ya) >= np.median(yb):
            continue
        low = cv2.dilate(ya[None, x0 - xa:x1 - xa].astype(np.float32), near)[0]
        high = cv2.erode(yb[None, x0 - xb:x1 - xb].astype(np.float32), near)[0]
        cross = cross or bool((low >= high).any())
    return drawn, gaps, cross or _touch(ink, drawn)


def _touch(ink: np.ndarray, drawn: list) -> bool:
    """Does unbroken ink run from the line of one row to the line of another?"""
    import cv2

    at = [(np.clip(np.rint(y).astype(int), 0, ink.shape[0] - 1), x0 + np.arange(len(y))) for x0, y in drawn]
    level = float(np.median(np.concatenate([ink[rc] for rc in at])))
    _, lab = cv2.connectedComponents((ink > 0.5 * level).astype(np.uint8))
    own = [set(np.unique(lab[rc])) - {0} for rc in at]
    return any(own[i] & own[j] for i, j in itertools.combinations(range(len(drawn)), 2)
               if abs(np.median(drawn[i][1]) - np.median(drawn[j][1])) > 0.25 * ink.shape[0] / len(drawn))


def read_page(img: np.ndarray, page: Page, placed: Placed) -> SignalRepresentation | None:
    """The leads of a photo laid on its form; None when another speed, gain or lead is printed on it."""
    flat = _lay(img, placed.hom, placed.field, page.image.shape[:2], SCALE)
    ink, hidden, black = trace_ink(flat, page)
    alike = printed_settings(black, page)
    if alike < MIN_SETTINGS:
        return None
    ppm = page.px_per_mm * SCALE
    fs = ppm * page.speed_mm_s
    total = max(w["t0"] + (w["x1"] - w["x0"]) * SCALE / fs for w in page.windows)
    n = int(round(total * fs))
    sig, windows, gap = np.zeros((12, n), np.float32), {}, {}
    rows = sorted({w["y"] for w in page.windows})
    half = int(min(20.0 * ppm, 0.95 * SCALE * min(np.diff(rows)))) if len(rows) > 1 else int(20 * ppm)
    drawn, gaps, cross = _follow_rows(ink, hidden, page, half, fs)
    other, unsure, strip_named = lead_names(black, page, drawn)
    if other:
        return None
    twice = False
    for w, (x0, y), bare in zip(page.windows, drawn, gaps, strict=True):   # printed twice (the rhythm strip): the last, longer one wins
        uv = -(y - np.median(y)) / ppm / page.gain_mm_mv * 1000.0
        i, a = LEADS.index(w["lead"]), int(round(w["t0"] * fs))
        b = min(n, a + len(uv))
        if w["lead"] in windows:
            twice = twice or not _same_lead(sig, i, uv, a, windows, fs, strip_named)
        sig[i] = 0.0
        sig[i, a:b] = uv[:b - a]
        windows[w["lead"]], gap[w["lead"]] = (a / fs, b / fs), max(bare, gap.get(w["lead"], 0.0))
    notes = [f"{NOTE}{page.id}", f"marks {placed.found} of {placed.total}, laid {placed.laid:.2f}, longest gap {max(gap.values()):.2f} s, settings {alike:.2f}",
             f"calibration: speed={page.speed_mm_s:g} (known_page) gain={page.gain_mm_mv:g} (known_page)"]
    if cross:
        notes.append(ROWS_CROSS_NOTE)
    if twice:
        notes.append(TWICE_NOTE)
    if unsure:
        notes.append(NAMES_NOTE + ", ".join(unsure))
    if any(v > MAX_GAP_S for v in gap.values()):
        notes.append(HIDDEN_NOTE + ", ".join(k for k, v in gap.items() if v > MAX_GAP_S))
    out = SignalRepresentation(signal=sig, sampling_rate_hz=float(fs), lead_names=list(LEADS), duration_s=n / fs, source="image",
                               provenance=Provenance(digitized=True, lead_windows=windows, notes=notes))
    out.provenance.overlay_jpeg = _overlay(flat, page, drawn)
    return out


def twice_gap(first: np.ndarray, again: np.ndarray, start: int, window: tuple[float, float], fs: float) -> float:
    """rms of the difference of one lead printed twice, as a share of the larger, over the time both show."""
    a, b = max(start, int(window[0] * fs)) + 4, min(start + len(again), int(window[1] * fs)) - 4
    r = int(0.04 * fs)
    if b - a < fs:
        return 0.0
    x, best = first[a:b] - np.mean(first[a:b]), np.inf
    for k in range(-r, r + 1):
        lo, hi = max(a + k - start, 0), min(b + k - start, len(again))
        y = again[lo:hi]
        z = x[lo - (a + k - start):][:len(y)]
        best = min(best, float(np.std(y - z)))
    return best / max(float(np.std(x)), float(np.std(again[a - start:b - start])), 1e-6)


def _same_lead(sig: np.ndarray, i: int, again: np.ndarray, start: int, windows: dict, fs: float, named: bool) -> bool:
    """Is a lead printed again (the rhythm strip) the one the form has there? Its curve is not unlike that lead above, and
    either its printed name is surely the form's (``named``) or, under a wave, the curve is clearly less like any other lead."""
    gap = {k: twice_gap(sig[k], again, start, windows[lead], fs) for k, lead in enumerate(LEADS) if lead in windows}
    others = min((v for k, v in gap.items() if k != i), default=np.inf)
    return gap[i] <= MAX_TWICE_GAP and (named or gap[i] <= MAX_TWICE_SHARE * others)


def _overlay(flat: np.ndarray, page: Page, drawn: list) -> bytes | None:
    """What was read, over the straightened page, for the doctor's eye (D163). Only the field of the leads is kept: a name
    may be printed, stuck or written anywhere in the margins, not only where the passport expects it (D136)."""
    import cv2

    im, ppm = flat.copy(), page.px_per_mm * SCALE
    top = min(min(w["label"][1] * SCALE for w in page.windows), min(float(y.min()) for _, y in drawn))
    bottom = max(max(w["label"][3] * SCALE for w in page.windows), max(float(y.max()) for _, y in drawn))
    left, right = min(x0 for x0, _ in drawn), max(x0 + len(y) for x0, y in drawn)
    im[:max(0, int(top - ppm))] = 255
    im[int(bottom + ppm):] = 255
    im[:, :max(0, int(left - ppm))] = 255
    im[:, int(right + ppm):] = 255
    for x0, y0, x1, y1 in page.personal:
        im[y0 * SCALE:y1 * SCALE, x0 * SCALE:x1 * SCALE] = 255
    for x0, y in drawn:
        pts = np.column_stack([x0 + np.arange(len(y)), y]).astype(np.int32)
        cv2.polylines(im, [pts.reshape(-1, 1, 2)], False, (200, 60, 0), 3, cv2.LINE_AA)
    im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def read_known_page(img: np.ndarray, candidates: tuple[Page, ...] | None = None) -> SignalRepresentation | None:
    """The record of a photo of a known form, or None: no passport matches (the usual readers take it)."""
    todo = pages() if candidates is None else candidates
    if not todo:
        return None
    feats = photo_features(img)
    laid = []
    for page in todo:
        first = match(img, page, feats)
        placed = None if first is None else locate(img, page, first[0], first[2])
        if placed is not None and placed.found >= MIN_FOUND * placed.total and placed.laid >= MIN_LAID:
            laid.append((placed, page))
    for placed, page in sorted(laid, key=lambda c: -c[0].found / c[0].total):
        if (record := read_page(img, page, placed)) is not None:
            return record
    return None
