"""ecgscan pipeline: image -> ScanResult (TZ §5).

Intake, grid and resolution check, rectification to a known px/mm, calibration
from pulse + header OCR (M2); segmentation, registry panels, vectorisation and
physiological validation (M3).

Status rules:
* ``rejected`` — LOW_RESOLUTION, GRID_NOT_FOUND, LOW_CONTRAST, LAYOUT_UNKNOWN,
  TRACE_BROKEN, PROCESSING_ERROR (no traces are returned);
* ``needs_confirmation`` — speed or gain not established (SD-011), sources disagree,
  layout uncertain, limb leads inconsistent, a lead largely missing, the CardioLens
  beats disagreeing with the page columns (D130), or overall quality below
  ``validate.ok_min_overall``;
* ``ok`` — otherwise.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ecgscan import PIPELINE_VERSION
from ecgscan.board import compose_zone, detect_board, load_boards, warp_zone
from ecgscan.buildinfo import build_info
from ecgscan.calibration.header_fields import parse_fields
from ecgscan.calibration.header_ocr import group_lines, mixed_gain, read_bands
from ecgscan.calibration.pulse import (
    dark_ink,
    extend_pulses,
    find_pulses,
    find_topless_pulses,
    grid_in_mask,
    summarize_pulses,
    widen_strokes,
)
from ecgscan.calibration.resolve import resolve
from ecgscan.config import load_yaml, repo_root
from ecgscan.contract import Calibration, Layout, QualitySummary, ScanResult, Source
from ecgscan.contract.models import (
    RHYTHM_MISMATCH,
    RHYTHM_REPEATS_PANEL,
    BuildInfo,
    DeviceMeasurements,
    HeaderOcr,
)
from ecgscan.geometry.grid import (
    GridEstimate,
    estimate_coarse_grid,
    estimate_grid,
    estimate_grid_tiled,
    estimate_major_grid,
    on_square_paper,
    scale_matches_lines,
    without_four_for_five,
)
from ecgscan.geometry.grid_net import estimate_grid_from_net, net_accepts
from ecgscan.geometry.rectify import Rectified, rectify, tile_residual
from ecgscan.io import ImageRefused, _mime, flat_field, load_image, paper_level
from ecgscan.layout import get_layout
from ecgscan.layout.detect import detect_layout
from ecgscan.layout.devices import device_profile
from ecgscan.layout.panels import frame_page, panels, pulses_before_rows, without_feet
from ecgscan.layout.registry import layout_name as registry_name
from ecgscan.layout.rows import long_stroke_mask
from ecgscan.layout.six_rows import SIX_AND_STRIP, THREE_STRIPS, is_six_and_strip, which_six
from ecgscan.segmentation import TraceMask, make_segmenter
from ecgscan.segmentation.grid_lines import drop_grid_lines, drop_labels, drop_red
from ecgscan.validate import (
    limb_consistency,
    measurement_check,
    pr_unstable,
    rhythm_check,
    rhythm_inconsistent,
    strip_is_another,
    strip_is_its_lead,
    strip_misses,
)
from ecgscan.validate.artifacts import assess as assess_artifacts
from ecgscan.validate.coherence import coherence_by_lead
from ecgscan.validate.speed_hr import speed_hr_ratio, speed_suspect
from ecgscan.validate.st_reliability import assess as assess_st
from ecgscan.vectorize import read_panels


@dataclass
class ScanHints:
    """What the client or the doctor already knows (TZ §6.3: confirmation and corrections)."""

    paper_speed_mm_s: float | None = None
    gain_mm_mv: float | None = None
    layout: str | None = None
    client: str | None = None
    device: str | None = None
    header_masked: bool = False
    capture: dict | None = None      # ecgscan.contract.Capture as JSON: how the phone took the photo (SD-071)
    device_profile: str | None = None    # the recording machine's profile id (configs/scanner/devices, S2)
    piece: bool = False              # a sheet of a multi-page study (S2): shorter than its layout by design
    pages: bool = False              # a list of photos is a multi-page study (S2), not one page in parts on a board
    gain_chest_mm_mv: float | None = None   # SD-153: the doctor says the chest leads were printed at this gain (mixed)


@dataclass
class ScanDebug:
    """Intermediate results for artifacts and the bench (TZ §5.9)."""

    alignment: object = None             # SD-168: ecgscan.vectorize.align.Alignment, the time shifts given to the panels

    rectified: Rectified | None = None
    pulses: list = field(default_factory=list)
    ocr_texts: list[str] = field(default_factory=list)
    rows: int | None = None
    frame: object | None = None
    readings: list = field(default_factory=list)
    consistency: object | None = None
    rhythm_checks: dict[str, dict[str, float]] = field(default_factory=dict)
    strip_misses: dict[str, dict[str, float]] = field(default_factory=dict)      # D423: strip -> every lead -> miss
    board: object | None = None             # BoardFit (a list for a set of parts), None: no marker seen
    composite: object | None = None         # board.Composite of a set of parts
    timings: dict[str, float] = field(default_factory=dict)


_QC_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ecgscan-qc")


_BOARDS: dict[tuple[str, ...], list] = {}


def _weak_grid(raw, q_cfg: dict):
    """SD-123: a grid read below the confidence floor whose x and y pitches nevertheless agree is accepted at the floor.

    A dark grid on a phone photo leaves the comb scores low (0.04-0.29 in confidence) while both axes still give the
    right pitch within 2-3 %; two independent axes agreeing is not chance. The confidence is set to the floor, so
    ``overall`` (a factor sqrt(0.3)) stays under ``ok_min_overall``: such a page is never "ok" by itself."""
    tol, floor = q_cfg.get("weak_grid_agree"), q_cfg.get("weak_grid_min_score")
    floor_conf = q_cfg["min_grid_confidence"]
    if (tol is None or floor is None or raw.confidence >= floor_conf or raw.px_per_mm_x is None
            or raw.px_per_mm_y is None):
        return raw
    if (abs(raw.px_per_mm_x - raw.px_per_mm_y) > tol * max(raw.px_per_mm_x, raw.px_per_mm_y)
            or min(raw.score_x, raw.score_y) < floor):
        return raw
    return dataclasses.replace(raw, confidence=floor_conf)


def _fits(works: list[np.ndarray], b_cfg: dict, *, whole_zone: bool) -> list:
    key = tuple(b_cfg.get("specs", []))
    if key not in _BOARDS:
        _BOARDS[key] = load_boards(list(key))
    return [detect_board(w, _BOARDS[key], min_markers=int(b_cfg.get("min_markers", 3)),
                         max_residual_mm=float(b_cfg.get("max_residual_mm", 1.0)),
                         max_side_px=int(b_cfg.get("detect_max_side_px", 2000)), whole_zone=whole_zone)
            for w in works]


def _page_crop(zone: np.ndarray, wppm: float, b_cfg: dict) -> np.ndarray:
    """The part of the zone the page covers, with ``crop_pad_mm`` around it (SD-069).

    The A3 zone is 340 x 217 mm and an A4 page or a strip covers half of it or less; the
    segmenter and OCR cost scales with the area. Page pixels are those darker or more
    coloured than the white board (grid lines, traces, thermal paper tint). A band of
    ``crop_edge_mm`` along the zone edge is ignored (the printed zone outline sits on it).
    Nothing is cropped when the page fills most of the zone or no page is found."""
    pad_mm = b_cfg.get("crop_pad_mm")
    if pad_mm is None:
        return zone
    h, w = zone.shape[:2]
    small = zone[::4, ::4].astype(np.int16)                       # 2.5 px/mm is plenty for a box
    chroma = small.max(axis=2) - small.min(axis=2)
    gray = small.mean(axis=2)
    page = (chroma > int(b_cfg.get("crop_chroma_min", 14))) | (gray < float(b_cfg.get("crop_gray_max", 200)))
    e = max(1, int(round(float(b_cfg.get("crop_edge_mm", 3.0)) * wppm / 4)))
    page[:e, :] = page[-e:, :] = False
    page[:, :e] = page[:, -e:] = False
    # A column / row belongs to the page when a few per cent of it is page pixels: dust and
    # a stray pen mark on the board do not move the box.
    frac = float(b_cfg.get("crop_line_fraction", 0.02))
    cols = np.flatnonzero(page.mean(axis=0) > frac)
    rows = np.flatnonzero(page.mean(axis=1) > frac)
    if cols.size == 0 or rows.size == 0:
        return zone
    pad = int(round(float(pad_mm) * wppm))
    x0, x1 = max(0, cols[0] * 4 - pad), min(w, (cols[-1] + 1) * 4 + pad)
    y0, y1 = max(0, rows[0] * 4 - pad), min(h, (rows[-1] + 1) * 4 + pad)
    if (x1 - x0) * (y1 - y0) > float(b_cfg.get("crop_min_gain", 0.85)) * w * h:
        return zone
    return np.ascontiguousarray(zone[y0:y1, x0:x1])


def _zone_rect(zone: np.ndarray, raw: GridEstimate, wppm: float, name: str, cfg: dict,
               *, rescale_to_grid: bool, need_flat_grid: bool = False,
               rewarp: Callable[[float, float], np.ndarray] | None = None) -> Rectified | str:
    """The rectified zone, cross-checked with the paper grid; a string: why the board is
    not used. The paper is the ECG's own scale, the board gives the plane (SD-075):

    * a confident grid within ``grid_mismatch`` of the board: the zone is rescaled per axis
      so the grid is exact (a printer's feed error of ~1 % no longer reaches the timing);
    * further apart: a page printed scaled or lifted off the board. One photo: refused
      here (the grid path reads it instead); a set of parts (no grid path for them): rescaled;
    * ``need_flat_grid`` (the board fitted to its corners only): the grid must be found and
      even over the page, else a bent board could pass for an unevenly printed one.

    ``rewarp(fx, fy)``: the zone warped again from the photo with the correction (one
    resample); without it (a composed set) the zone itself is resized."""
    import cv2

    b_cfg = cfg.get("board") or {}
    zone = _page_crop(zone, wppm, b_cfg)
    grid = estimate_grid(zone)
    confident = grid.px_per_mm is not None and grid.confidence >= cfg["quality"]["min_grid_confidence"]
    if need_flat_grid and not confident:
        return "corner fit without a paper grid to check it"
    if confident:
        if abs(grid.px_per_mm / wppm - 1) > float(b_cfg.get("grid_mismatch", 0.03)) and not rescale_to_grid:
            return "the paper grid disagrees with the board scale"
        fx, fy = wppm / (grid.px_per_mm_x or grid.px_per_mm), wppm / (grid.px_per_mm_y or grid.px_per_mm)
        if max(abs(fx - 1), abs(fy - 1)) > float(b_cfg.get("grid_rescale_min", 0.0)):
            if rewarp is not None:
                zone = _page_crop(rewarp(fx, fy), wppm, b_cfg)
            else:
                zone = cv2.resize(zone, None, fx=fx, fy=fy,
                                  interpolation=cv2.INTER_LINEAR if max(fx, fy) > 1 else cv2.INTER_AREA)
            grid = estimate_grid(zone)
    residual, pitches = tile_residual(zone, wppm)
    if need_flat_grid and (len(pitches) < 3 or np.std(pitches) / np.mean(pitches) > float(b_cfg.get("corner_fit_max_spread", 0.005))):
        return "corner fit and the paper grid uneven over the page (board or page not flat)"
    return Rectified(zone, cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY), wppm, grid, grid, residual, pitches,
                     method=f"board:{name}")


def _beyond_zone(zone: np.ndarray, cover: np.ndarray, spec, area: tuple[float, float, float, float], wppm: float,
                 stretch: tuple[float, float], b_cfg: dict) -> np.ndarray | None:
    """The area up to the markers with the board's own print cleared (SD-077).

    Between the zone and the markers the board has rulers, the zone outline and its title:
    grey, untinted print. They are kept only where paper lies over them, i.e. where the
    paper's tint or colour grid reaches; elsewhere in that band (and outside the photo) the
    area is board white. Inside the zone, less ``print_inset_mm`` (the outline's width),
    nothing changes. ``None``: no such paper found (a grey grid on white is not told from
    the board); the zone alone is read, as before."""
    import cv2

    fx, fy = stretch
    h, w = zone.shape[:2]
    inset = float(b_cfg.get("print_inset_mm", 2.0))
    x0, y0, x1, y1 = spec.zone_mm
    ix0, iy0 = int(round((x0 + inset - area[0]) * wppm * fx)), int(round((y0 + inset - area[1]) * wppm * fy))
    ix1, iy1 = int(round((x1 - inset - area[0]) * wppm * fx)), int(round((y1 - inset - area[1]) * wppm * fy))
    band = np.ones((h, w), bool)
    band[max(0, iy0):max(0, iy1), max(0, ix0):max(0, ix1)] = False
    # Paper: its tint or colour grid, closed over the grid's white cells, in pieces of paper
    # size (dust and a coloured pen mark on the board are not paper), widened by a millimetre.
    q = 4
    small = zone[::q, ::q].astype(np.int16)
    chroma = (small.max(axis=2) - small.min(axis=2)) > int(b_cfg.get("crop_chroma_min", 14))
    mm = wppm / q
    k = max(3, int(round(float(b_cfg.get("paper_close_mm", 3.0)) * mm)) | 1)
    paper = cv2.morphologyEx(chroma.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(paper, 8)
    big = np.zeros(n, bool)
    big[1:] = stats[1:, cv2.CC_STAT_AREA] >= float(b_cfg.get("paper_min_mm2", 400.0)) * mm * mm
    if not big.any():
        return None
    paper = big[lab].astype(np.uint8)
    d = max(1, int(round(mm))) * 2 + 1
    paper = cv2.dilate(paper, np.ones((d, d), np.uint8))
    paper = cv2.resize(paper, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    clear = band & (~paper | ~cover)
    out = zone.copy()
    out[clear] = 255
    return out


def _board(work: np.ndarray, cfg: dict, dbg: ScanDebug) -> tuple[Rectified | None, GridEstimate, float] | None:
    """The zone of a capture board in the photo rectified at the working scale, the
    photo's scale as a grid estimate (the board's mean) and its worst px/mm over the
    zone; ``None``: no usable board (the reason is in ``dbg.board``). Below the
    resolution floor the rectified image is ``None``: nothing is warped."""
    b_cfg = cfg.get("board") or {}
    if not b_cfg.get("enabled"):
        return None
    fit = _fits([work], b_cfg, whole_zone=True)[0]
    dbg.board = fit
    if fit is None or not fit.ok:
        return None
    wppm = float(cfg["geometry"]["working_px_per_mm"])
    raw = GridEstimate(fit.mean_px_per_mm, fit.mean_px_per_mm, 0.0, 0.0, "board", 1.0)
    if fit.min_px_per_mm < cfg["quality"]["min_px_per_mm"]:
        return None, raw, fit.min_px_per_mm
    area = fit.spec.read_mm(float(b_cfg.get("read_margin_mm", 1.5))) if b_cfg.get("read_beyond_zone") else None

    def board_zone(fx: float = 1.0, fy: float = 1.0) -> np.ndarray:
        nonlocal area
        if area is not None:
            zone, cover = warp_zone(work, fit, wppm, with_mask=True, stretch=(fx, fy), area_mm=area)
            out = _beyond_zone(zone, cover, fit.spec, area, wppm, (fx, fy), b_cfg)
            if out is not None:
                return out
            area = None                    # no tinted paper: the zone alone, now and on the re-warp
        return warp_zone(work, fit, wppm, stretch=(fx, fy))

    rect = _zone_rect(board_zone(), raw, wppm, fit.spec.name, cfg, rescale_to_grid=False,
                      need_flat_grid=fit.corners_only, rewarp=board_zone)
    if isinstance(rect, str):
        fit.ok = False
        fit.reason = rect
        return None
    return rect, raw, fit.min_px_per_mm


def _board_set(works: list[np.ndarray], cfg: dict, dbg: ScanDebug) -> tuple[Rectified | None, GridEstimate, float] | str:
    """A page photographed in parts on one board (SD-066): the parts composed into one
    zone, or the refusal code. Every part needs its own markers; the composed zone must
    be covered (``board.min_coverage``) and is judged at its worst best-resolution."""
    b_cfg = cfg.get("board") or {}
    if not b_cfg.get("enabled"):
        return "BOARD_NOT_FOUND"
    fits = _fits(works, b_cfg, whole_zone=False)
    dbg.board = fits
    if any(f is None or not f.ok for f in fits) or len({f.spec.name for f in fits}) != 1:
        return "BOARD_NOT_FOUND"
    wppm = float(cfg["geometry"]["working_px_per_mm"])
    comp = compose_zone(works, fits, wppm)
    dbg.composite = comp
    if comp.coverage < float(b_cfg.get("min_coverage", 0.99)):
        return "PAGE_INCOMPLETE"
    raw = GridEstimate(comp.mean_px_per_mm, comp.mean_px_per_mm, 0.0, 0.0, "board", 1.0)
    if comp.min_px_per_mm < cfg["quality"]["min_px_per_mm"]:
        return None, raw, comp.min_px_per_mm
    rect = _zone_rect(comp.bgr, raw, wppm, fits[0].spec.name, cfg, rescale_to_grid=True,
                      need_flat_grid=any(f.corners_only for f in fits))
    if isinstance(rect, str):
        return "BOARD_NOT_FOUND"
    return rect, raw, comp.min_px_per_mm


def _coarse_grid(work: np.ndarray, raw: GridEstimate, cfg: dict, original: np.ndarray | None = None) -> GridEstimate | None:
    """A messenger copy read in the coarse mode (D170, SD-074): the 5-mm grid of a small
    image whose fine grid is missing, below the floor or implausible (a 1280-px page read
    at 16 px/mm would be 80 mm wide). ``None``: not such an image, or no 5-mm grid either
    (then the usual GRID_NOT_FOUND / LOW_RESOLUTION refusal stands). Photos above
    ``max_side_px`` (every phone original) never get here."""
    c = cfg.get("coarse") or {}
    if not c.get("enabled"):
        return None
    q = cfg["quality"]
    side = max(work.shape[:2])
    if side > int(c.get("max_side_px", 2000)):
        return None
    ppm = raw.px_per_mm
    if (ppm is not None and raw.confidence >= q["min_grid_confidence"] and ppm >= q["min_px_per_mm"]
            and side / ppm >= float(c.get("min_page_mm", 120))):
        return None                                    # a small but sharp image: the usual path
    # The photo as received first: the flattened copy of dark thermal paper (LOW_LIGHT) loses
    # the faint 5-mm lines and kept the trace rows (the owner's GE MAC 5 copy: 2.7 px/mm on the
    # flattened copy, 4.5 — right — on the photo itself).
    for img in ([original] if original is not None and original is not work else []) + [work]:
        g = estimate_coarse_grid(img, min_px_per_mm=float(c.get("min_px_per_mm", 2.5)),
                                 max_px_per_mm=float(q["min_px_per_mm"]), min_score=float(c.get("min_score", 0.5)))
        if g is not None and g.px_per_mm < q["min_px_per_mm"]:
            return g
    return None


def _capture(hints: ScanHints):
    from ecgscan.contract import Capture

    return None if not hints.capture else Capture.model_validate(hints.capture)


def _client_crop(hints: ScanHints) -> list[list[float]] | None:
    """The page corners the doctor confirmed on the phone (``capture.corners.final``)."""
    cap = _capture(hints)
    return None if cap is None or cap.corners is None else cap.corners.final


def pipeline_config() -> dict:
    return load_yaml("pipeline.yaml")


def trace_contrast(bgr: np.ndarray, px_per_mm: float) -> float:
    """1 - (darkest neutral ink / paper): ~0.9 for a fresh print, low for faded thermal paper."""
    import cv2

    # uint8 throughout (the same percentiles, ~3x faster than on float copies; SD-060).
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    b, gr, r = cv2.split(bgr)
    chroma = cv2.subtract(cv2.max(cv2.max(b, gr), r), cv2.min(cv2.min(b, gr), r))
    neutral = g[chroma < 40]
    if neutral.size < 100:
        return 0.0
    paper = float(np.percentile(g, 90))
    ink = float(np.percentile(neutral, 0.2))
    return max(0.0, 1.0 - ink / max(paper, 1.0))


def header_ocr_fields(reading, device_models: list[str]) -> HeaderOcr:
    """The printed header's other fields (S3, TZ 18.6) from an OCR reading. Lines with personal
    data are dropped in ``parse_fields`` before anything is parsed; only their count is kept."""
    f = parse_fields(group_lines(reading.boxes), models=device_models)
    m = f.measurements
    return HeaderOcr(
        engine=reading.engine, confidence=round(float(np.mean([b.score for b in reading.boxes])), 3),
        recorded_at=f.recorded_at, device_model=f.device_model, filter_hp_hz=f.filter_hp_hz,
        filter_lp_hz=f.filter_lp_hz, mains_hz=f.mains_hz if f.mains_hz in (50, 60) else None,
        device_measurements=DeviceMeasurements(**vars(m)) if m.any() else None,
        device_text_conclusion=(f.conclusion or None) and f.conclusion[:500], phi_lines_dropped=f.phi_lines_dropped)



CHEST_GAINS = (2.5, 5.0, 10.0)          # = Calibration.gain_chest_mm_mv


def chest_gain(mixed: tuple[float, float] | None, hint: float | None, sheet_gain: float | None) -> float | None:
    """SD-153: the chest leads' own gain, when it differs from the sheet's: the doctor's word first, else the header's
    "A/B mm/mV" when its A is the gain the sheet was read at (the pulse is printed for the limb leads)."""
    if not sheet_gain:
        return None
    if hint:                              # the doctor's word wins, "the same as the sheet" included
        if abs(hint - sheet_gain) < 1e-6:
            return None
        # Only a chest gain the contract knows and smaller than the sheet's (review of D353); any other word is no word,
        # and the header decides (review of D354, SD-155).
        if any(abs(hint - g) < 1e-6 for g in CHEST_GAINS) and hint < sheet_gain:
            return float(hint)
    if mixed and abs(mixed[0] - sheet_gain) < 1e-6:
        return float(mixed[1])
    return None


def rescale_chest(readings, factor: float) -> None:
    """V1-V6 (panels and rhythm strips) read at the sheet's gain, brought to their own: samples times ``factor``."""
    for r in readings:
        if r.panel.lead.startswith("V"):
            r.trace.samples_mv = [None if v is None else round(v * factor, 5) for v in r.trace.samples_mv]


def narrow_filter(header: HeaderOcr | None, q_cfg: dict) -> bool:
    """SD-151: the header says the recorder filtered the trace beyond what keeps amplitudes and ST true (AHA 2007: high
    cut-off at least 150 Hz in adults, low cut-off at most 0.67 Hz for ST). Unread filters say nothing."""
    if header is None:
        return False
    lp, hp = header.filter_lp_hz, header.filter_hp_hz
    return bool((lp is not None and lp < float(q_cfg.get("narrow_filter_lp_hz", 150.0)))
                or (hp is not None and hp > float(q_cfg.get("wide_filter_hp_hz", 0.67))))


def rhythm_strip_absent(spec, min_s: float | None) -> bool:
    """SD-106: the page has no lead as long as ``min_s`` (a rhythm strip spans the record; a
    panel only its column). None or 0: the check is off."""
    if not min_s:
        return False
    return (spec.record_s if spec.rhythm else spec.panel_s) < min_s


def pulses_at_row_edges(ink: np.ndarray, pulses: list, edge_frac: float) -> list:
    """R6, SD-106: a calibration pulse stands at a row's start or end, never mid-row. A "pulse"
    farther than ``edge_frac`` of its own row's ink width from both ends is a complex with a flat
    top (atlas Hampton: an aVR complex taken for the pulse moved the rows' start, PAGE_INCOMPLETE).
    The row, not the page: a screen's bezel or a desk edge widens the page's ink and real pulses
    at a row's start fell "mid-page" (ecgdig 1375-v5)."""
    out = []
    for p in pulses:
        half = max(1, (int(p.bottom) - int(p.top)) // 2)
        band = ink[max(0, int(p.top) - half):int(p.bottom) + half]
        cols = np.flatnonzero(band.sum(axis=0) > 0)
        if cols.size < 2:
            out.append(p)
            continue
        lo, hi = float(np.percentile(cols, 5)), float(np.percentile(cols, 95))
        reach = edge_frac * max(1.0, hi - lo)
        if p.x_left - lo <= reach or hi - p.x_right <= reach:
            out.append(p)
    return out

def scan(image: str | Path | bytes | list[str | Path | bytes], *, hints: ScanHints | None = None, fs_out: float = 500.0,
         debug: ScanDebug | None = None, artifacts_dir: str | Path | None = None,
         config: dict | None = None) -> ScanResult:
    """Digitise one photo/scan: the reading with its segmenter fallback (``_scan_fb``), then, for a weak
    reading only and only when ``reread.enabled``, the re-reading on small variations (SD-203 B)."""
    cfg = config or pipeline_config()
    res = _scan_fb(image, hints=hints, fs_out=fs_out, debug=debug, artifacts_dir=artifacts_dir, config=cfg)
    rr = cfg.get("reread") or {}
    if (not rr.get("enabled") or isinstance(image, (list, tuple)) or res.status == "rejected"
            or not set(rr.get("on_warnings", [])) & set(res.warnings)):
        return res
    from ecgscan import reread

    try:
        first = load_image(image, max_megapixels=float(cfg["quality"].get("max_megapixels", 60)),
                           min_side_px=int(cfg["quality"].get("min_side_px", 200)))
        readings = [res]
        for v in rr.get("variants", []):
            png = cv2.imencode(".png", reread.vary(first.bgr, float(v["scale"]), float(v.get("gamma", 1.0))))[1].tobytes()
            one = _scan_fb(png, hints=hints, fs_out=fs_out, artifacts_dir=None, config={**cfg, "reread": {}})
            if one.status != "rejected":
                readings.append(one)
        pick = reread.choose(readings, min_agreement=float(rr.get("min_agreement", 0.8)),
                             margin=float(rr.get("margin", 0.02)))
    except Exception:
        return res                              # the first reading stands; a re-reading never makes a result fail
    if pick == 0:
        return res
    return readings[pick].model_copy(update={"source": res.source, "status": "needs_confirmation",
                                              "warnings": sorted({*readings[pick].warnings, "REREAD_VARIANT"})})


def _scan_fb(image: str | Path | bytes | list[str | Path | bytes], *, hints: ScanHints | None = None,
             fs_out: float = 500.0, debug: ScanDebug | None = None, artifacts_dir: str | Path | None = None,
             config: dict | None = None) -> ScanResult:
    """Digitise one photo/scan (``_scan_once``). R5, SD-105: a page the main segmenter leaves
    unread for its layout (on a phone photo it takes the grid for trace) is read once more with
    the photo segmenter (``segmentation.fallback``); that reading is never "ok" by itself and
    carries SEGMENTER_FALLBACK. A page read the first time is never touched."""
    cfg = config or pipeline_config()
    res = _scan_once(image, hints=hints, fs_out=fs_out, debug=debug, artifacts_dir=artifacts_dir, config=cfg)
    fb = (cfg.get("segmentation") or {}).get("fallback") or {}
    if (res.status != "rejected" or not fb.get("enabled") or isinstance(image, (list, tuple))
            or not set(res.reject_reasons) or not set(res.reject_reasons) <= set(fb.get("on_reasons", []))):
        return res
    seg = {**cfg["segmentation"], "kind": "onnx", "onnx_model": fb["onnx_model"],
           "onnx": {**(cfg["segmentation"].get("onnx") or {}), "sha256": fb.get("sha256")}}
    again = _scan_once(image, hints=hints, fs_out=fs_out, debug=debug, artifacts_dir=artifacts_dir,
                       config={**cfg, "segmentation": seg})
    if again.status == "rejected":
        return res
    return again.model_copy(update={"status": "needs_confirmation",
                                    "warnings": sorted({*again.warnings, "SEGMENTER_FALLBACK"})})


class _ScanTimeout(Exception):
    """SD-202: the cooperative deadline ``limits.max_scan_s`` passed at a stage boundary."""


def _scan_once(image: str | Path | bytes | list[str | Path | bytes], *, hints: ScanHints | None = None,
               fs_out: float = 500.0, debug: ScanDebug | None = None, artifacts_dir: str | Path | None = None,
               config: dict | None = None) -> ScanResult:
    """``_scan_once_inner`` under the cooperative deadline (SD-202): a scan that runs past
    ``limits.max_scan_s`` at a stage boundary is refused PROCESSING_ERROR, it never hangs."""
    t0 = time.perf_counter()
    try:
        return _scan_once_inner(image, hints=hints, fs_out=fs_out, debug=debug, artifacts_dir=artifacts_dir,
                                config=config)
    except _ScanTimeout:
        first = image[0] if isinstance(image, (list, tuple)) and image else image
        try:
            data = first if isinstance(first, bytes) else Path(first).read_bytes()
        except Exception:
            data = b""
        h = hints or ScanHints()
        return ScanResult(
            scan_id=str(uuid.uuid4()), status="rejected", reject_reasons=["PROCESSING_ERROR"],
            source=Source(modality="photo", original_sha256=hashlib.sha256(data).hexdigest(),
                          original_bytes=len(data), mime_type=_mime(data), client=h.client,
                          capture=_capture(h), client_crop=_client_crop(h), device=h.device,
                          header_masked=h.header_masked, pipeline_version=PIPELINE_VERSION),
            calibration=Calibration(confidence=0.0), layout=Layout(confidence=0.0), sampling_rate_hz=fs_out,
            quality=QualitySummary(overall=0.0, processing_ms=int((time.perf_counter() - t0) * 1000)),
            build=BuildInfo(**build_info(config or pipeline_config())))


def _scan_once_inner(image: str | Path | bytes | list[str | Path | bytes], *, hints: ScanHints | None = None,
                     fs_out: float = 500.0, debug: ScanDebug | None = None,
                     artifacts_dir: str | Path | None = None, config: dict | None = None) -> ScanResult:
    """Digitise one photo/scan. ``artifacts_dir``: write rectified / mask / overlay images there.

    A list: one page photographed in parts on a capture board (SD-066); the parts are
    composed by the board's markers, and a part without them refuses the set. With
    ``hints.pages`` a list is a study on several sheets instead (``ecgscan.multipage``)."""
    t_start = time.perf_counter()
    cfg = config or pipeline_config()
    hints = hints or ScanHints()
    if hints.pages and isinstance(image, (list, tuple)) and len(image) > 1:
        # Several sheets of one study (TZ 18.4, S2): read one by one, stitched by overlap.
        from ecgscan.multipage import scan_pages

        return scan_pages(list(image), hints=dataclasses.replace(hints, pages=False), fs_out=fs_out,
                          config=config)[0]
    dbg = debug if debug is not None else ScanDebug()
    q_cfg, g_cfg = cfg["quality"], cfg["geometry"]

    max_scan_s = float((cfg.get("limits") or {}).get("max_scan_s", 0) or 0)

    def tick(name: str, t0: float) -> float:
        dbg.timings[name] = round(time.perf_counter() - t0, 3)
        now = time.perf_counter()
        if max_scan_s > 0 and now - t_start > max_scan_s:
            raise _ScanTimeout(name)
        return now

    parts = list(image) if isinstance(image, (list, tuple)) else [image]
    if not parts:
        raise ValueError("scan: no image")
    imgs = []
    try:
        for part in parts:
            imgs.append(load_image(part, max_megapixels=float(q_cfg.get("max_megapixels", 60)),
                                   min_side_px=int(q_cfg.get("min_side_px", 200))))
    except ImageRefused as exc:
        # Refused before decoding (D136): nothing of the picture was looked at.
        data = part if isinstance(part, bytes) else Path(part).read_bytes()
        return ScanResult(
            scan_id=str(uuid.uuid4()), status="rejected", reject_reasons=[exc.code],
            source=Source(modality="photo", original_sha256=hashlib.sha256(data).hexdigest(),
                          original_bytes=len(data), mime_type=_mime(data), client=hints.client,
                          capture=_capture(hints), client_crop=_client_crop(hints),
                          device=hints.device, header_masked=hints.header_masked, pipeline_version=PIPELINE_VERSION),
            calibration=Calibration(confidence=0.0), layout=Layout(confidence=0.0), sampling_rate_hz=fs_out,
            quality=QualitySummary(overall=0.0, processing_ms=int((time.perf_counter() - t_start) * 1000)))
    turn = _capture(hints).rotate_deg if hints.capture else 0
    if turn:
        # The doctor's quarter turn (SD-071): on the decoded copy only, the original is as sent.
        for im in imgs:
            im.bgr = np.ascontiguousarray(np.rot90(im.bgr, k=-turn // 90))
    img = imgs[0]
    source = Source(modality="photo", original_sha256=img.original_sha256, original_bytes=img.original_bytes,
                    mime_type=img.mime_type, width_px=img.width_px, height_px=img.height_px,
                    exif_orientation=img.exif_orientation, client=hints.client, device=hints.device,
                    capture=_capture(hints), client_crop=_client_crop(hints),
                    header_masked=hints.header_masked, pipeline_version=PIPELINE_VERSION)
    if len(imgs) > 1:
        shas = [i.original_sha256 for i in imgs]
        source.parts_sha256 = shas
        source.original_sha256 = hashlib.sha256("".join(shas).encode()).hexdigest()
        source.original_bytes = sum(i.original_bytes for i in imgs)
    reasons: list[str] = []
    warnings: list[str] = []
    # The phone's frame checks, repeated on the photo as received (TZ §6.1, SD-046):
    # recorded for the record and for comparing client and server, not a gate.
    frame_qc = None
    qc_future = None
    if q_cfg.get("capture_qc", True):
        # Recorded only, never a gate: computed alongside the rest (~1 s; SD-063).
        from ecgscan.capture_qc import check_frame

        qc_future = _QC_POOL.submit(check_frame, img.bgr[..., ::-1], grid=False)

    header: HeaderOcr | None = None          # the printed header's other fields, once read (S3)

    not_square = False                  # D452: the grid came out different along the two sides, and was not used

    def result(status: str, *, calibration: Calibration | None = None, layout: Layout | None = None,
               leads=None, rhythm=None, overall: float = 0.0, ppm: float | None = None,
               contrast: float | None = None) -> ScanResult:
        nonlocal frame_qc
        if not_square and status == "rejected":
            reasons.append("GRID_NOT_SQUARE")      # D452: also when the 5-mm lines gave a scale and the page was refused by it later
        if qc_future is not None and frame_qc is None:
            frame_qc = qc_future.result()
        return ScanResult(
            scan_id=str(uuid.uuid4()), status=status, reject_reasons=sorted(set(reasons)) if status == "rejected" else [],
            warnings=sorted(set(warnings)), source=source,
            calibration=calibration or Calibration(confidence=0.0), layout=layout or Layout(confidence=0.0),
            sampling_rate_hz=fs_out, leads=leads or {}, rhythm=rhythm or [],
            quality=QualitySummary(overall=round(float(overall), 3), px_per_mm=None if ppm is None else round(ppm, 3),
                                   trace_contrast=None if contrast is None else round(contrast, 3),
                                   sharpness=None if frame_qc is None else frame_qc.sharpness,
                                   glare_fraction=None if frame_qc is None else frame_qc.glare,
                                   processing_ms=int((time.perf_counter() - t_start) * 1000)),
            header_ocr=header, build=BuildInfo(**build_info(cfg)))

    # 0. A dark photo (indoor light): the working copy is divided by the local paper level so
    # the segmenter, trained on lit pages, sees paper as paper (SD-062). Deterministic
    # photometry of the copy only; the original is hashed and kept as received (TZ §10).
    works = []
    for im in imgs:
        works.append(im.bgr)
        if paper_level(im.bgr) < q_cfg.get("flatfield_below", 0):
            works[-1] = flat_field(im.bgr, target=float(q_cfg.get("flatfield_target", 235)))
            warnings.append("LOW_LIGHT")
    work = works[0]

    # 0b. A capture board (SD-065): its markers give the exact scale and perspective and the
    # photo's resolution over the whole zone; the scan then sees only the zone. No board, or
    # one that cannot be trusted: the grid path below, unchanged.
    t = time.perf_counter()
    if len(works) > 1:
        on_board = _board_set(works, cfg, dbg)
        if isinstance(on_board, str):
            reasons.append(on_board)
            return result("rejected")
        warnings.append("STITCHED")
    else:
        on_board = _board(work, cfg, dbg)
    t = tick("board", t)
    weak_grid = False                  # SD-123/124: the scale came from a weak grid whose x and y pitches agree
    if on_board is not None:
        rect, raw, raw_ppm = on_board
        if rect is None:
            reasons.append("LOW_RESOLUTION")
            return result("rejected", ppm=raw_ppm)
        if raw_ppm < q_cfg["marginal_px_per_mm"]:
            warnings.append("LOW_RESOLUTION_MARGINAL")
        dbg.rectified = rect
    else:
        # 1. Grid and resolution on the photo as taken (TZ §5.3).
        t = time.perf_counter()
        raw = estimate_grid(work)
        plain = None
        if work is not img.bgr:
            # Flattening can weaken a faint grid as well: the better of the two reads is kept.
            plain = estimate_grid(img.bgr)
            if plain.confidence > raw.confidence:
                raw = plain
        h_img, w_img = work.shape[:2]
        if (g_cfg.get("check_line_period") and raw.px_per_mm and raw.confidence >= q_cfg["min_grid_confidence"]
                and scale_matches_lines(work, raw.px_per_mm) is False):
            # R6, SD-106: a confident scale the lines' own period contradicts (2-4x off on atlas
            # pages): the tiled estimate is taken when the lines agree with it, else the page is
            # read as before.
            tiled = estimate_grid_tiled(work, tiles=int(g_cfg.get("grid_tiles", 3)))
            if (tiled is not None and tiled.px_per_mm and tiled.confidence >= q_cfg["min_grid_confidence"]
                    and scale_matches_lines(work, tiled.px_per_mm)):
                raw = tiled
        if raw.confidence < q_cfg["min_grid_confidence"] and max(h_img, w_img) > g_cfg.get("tile_aspect", 2.0) * min(h_img, w_img):
            # A long strip: perspective smears the whole-frame comb; read it piece by piece (SD-059).
            tiled = estimate_grid_tiled(work, tiles=int(g_cfg.get("grid_tiles", 3)))
            if tiled is not None and tiled.confidence > raw.confidence:
                raw = tiled
        raw = without_four_for_five(img.bgr if raw is plain else work, raw)     # D450: on the image the scale was read from
        # D452: a scale that would have been used, but is not the same along x and y. The 5-mm lines may still give the right one;
        # failing them the refusal is final (GRID_NOT_SQUARE): the coarse search, or a reader of a smaller copy, makes the axes
        # agree by force and shows a tilted page with a rate of 54 for 63.
        not_square = raw.confidence >= q_cfg["min_grid_confidence"] and on_square_paper(raw) is not raw
        if not_square:
            raw = on_square_paper(raw)
        accepted = _weak_grid(raw, q_cfg)
        weak_grid, raw = accepted is not raw, accepted
        grid_net = g_cfg.get("grid_net") or {}
        if grid_net.get("enabled") and (raw.px_per_mm is None or raw.confidence < q_cfg["min_grid_confidence"]):
            # SD-194: the pixel channels did not find the grid; a learned map of its lines may. Accepted at the floor of
            # confidence, so such a page is never "ok" by itself (as a weak grid, SD-123).
            net = estimate_grid_from_net(work, grid_net)
            if net_accepts(net, grid_net, q_cfg["min_grid_confidence"]):
                raw, weak_grid = dataclasses.replace(net, confidence=q_cfg["min_grid_confidence"]), True
                warnings.append("GRID_FROM_NET")
        coarse = None if not_square else _coarse_grid(work, raw, cfg, original=img.bgr)
        if coarse is not None:
            # D170: below the floor, but the 5-mm grid gives the scale: read, never "ok".
            raw, weak_grid = coarse, False
            warnings.append("LOW_RESOLUTION_COARSE")
        gm = g_cfg.get("grid_major") or {}
        if coarse is None and gm.get("enabled") and (raw.px_per_mm is None or raw.confidence < q_cfg["min_grid_confidence"]):
            # SD-207: a dotted grid (or one whose 1-mm lines give no comb) read by its 5-mm lines at full size. At the floor
            # of confidence, as a weak grid (SD-123): never "ok" by itself, and its beats must repeat (SD-124).
            major = estimate_major_grid(img.bgr, min_px_per_mm=float(q_cfg["min_px_per_mm"]),
                                        max_px_per_mm=float(gm.get("max_px_per_mm", 30.0)), min_score=float(gm.get("min_score", 0.5)))
            if major is not None:
                raw, weak_grid = dataclasses.replace(major, confidence=q_cfg["min_grid_confidence"]), True
                warnings.append("GRID_FROM_MAJOR")
        t = tick("grid", t)
        raw_ppm = raw.px_per_mm
        if raw_ppm is None or (coarse is None and raw.confidence < q_cfg["min_grid_confidence"]):
            reasons.append("GRID_NOT_FOUND")
            return result("rejected", ppm=raw_ppm)
        if raw_ppm < q_cfg["min_px_per_mm"] and coarse is None:
            reasons.append("LOW_RESOLUTION")
            return result("rejected", ppm=raw_ppm)
        if raw_ppm < q_cfg["marginal_px_per_mm"] and coarse is None:
            warnings.append("LOW_RESOLUTION_MARGINAL")

        # 2. Rectify to the working scale.
        try:
            up = float((cfg.get("coarse") or {}).get("max_upscale", 4.0)) if coarse is not None else float(g_cfg["max_upscale"])
            rect = rectify(work, working_px_per_mm=float(g_cfg["working_px_per_mm"]), raw_grid=raw,
                           max_upscale=up, fit_px_per_mm=g_cfg.get("fit_px_per_mm"), coarse=coarse is not None,
                           shear_min_deg=g_cfg.get("shear_min_deg"),
                           reread_tolerance=float(g_cfg.get("reread_tolerance", 0.15)),
                           major_below=q_cfg["min_grid_confidence"] if gm.get("enabled") else None)
        except Exception:
            reasons.append("GRID_NOT_FOUND")
            return result("rejected", ppm=raw_ppm)
        dw_cfg = g_cfg.get("dewarp") or {}
        if dw_cfg.get("enabled") and coarse is None:
            # SD-204 step 2: a sheet whose grid drifts locally (crumpled, curved) is put back on its lattice.
            from ecgscan.geometry.dewarp import dewarp

            try:
                dw = dewarp(rect.bgr, rect.px_per_mm, min_drift_mm=float(dw_cfg.get("min_drift_mm", 1.5)),
                            min_valid=float(dw_cfg.get("min_valid", 0.5)), max_drift_mm=float(dw_cfg.get("max_drift_mm", 3.0)))
                if dw.applied:
                    rect = dataclasses.replace(rect, bgr=dw.bgr, gray=cv2.cvtColor(dw.bgr, cv2.COLOR_BGR2GRAY))
                    dbg.timings["dewarp_mm"] = round(dw.drift_mm, 2)
            except Exception:
                dbg.timings["dewarp_mm"] = -1.0     # the rectified page stands
        dbg.rectified = rect
        t = tick("rectify", t)
    ppm = rect.px_per_mm
    contrast = trace_contrast(rect.bgr, ppm)
    if contrast < q_cfg.get("min_trace_contrast", 0.0):
        reasons.append("LOW_CONTRAST")
        return result("rejected", ppm=raw_ppm, contrast=contrast)
    if contrast < q_cfg.get("faded_below", 0.0):
        # Pale but readable (faded thermal paper): read, flagged, and never "ok" by itself
        # (SD-064: 4 of 6 synthetic faded pages read at r 0.97-0.99; the 2 misread ones
        # were flagged by the limb / rhythm checks).
        warnings.append("FADED_PAPER")

    # 3. Segmentation (TZ §5.5) and the calibration sources: pulses, header OCR (§5.4).
    c_cfg = cfg["calibration"]
    mask = make_segmenter(cfg.get("segmentation", {})).segment(rect.bgr, ppm)
    seg_cfg = cfg.get("segmentation") or {}
    if seg_cfg.get("max_redness") is not None and rect.bgr.ndim == 3:
        # SD-101: a trace is black, a red grid line red. The segmenter let light-red grid lines
        # through next to the trace (ecgdig clean renders: half the mask); read as trace they
        # were thin "spikes" that doubled amplitudes and broke the limb-lead checks.
        kept = drop_red(mask.ink, rect.bgr, max_redness=int(seg_cfg["max_redness"]),
                        min_level=int(seg_cfg.get("red_min_level", 140)),
                        speckle_px=int(round(float(seg_cfg.get("red_speckle_mm", 0.0)) * ppm)),
                        pink_level=seg_cfg.get("pink_min_level"), pink_redness=int(seg_cfg.get("pink_redness", 20)))
        if kept is not mask.ink:
            mask = TraceMask(ink=kept, darkness=mask.darkness, method=mask.method)
    ink = mask.ink
    # The ink's darkness: the brightest channel. A black trace stays dark, a red grid line
    # stays light (the darkest channel turned Kit's red lines black, SD-084).
    gray = rect.bgr.max(axis=2) if rect.bgr.ndim == 3 else rect.bgr
    p_cfg = c_cfg.get("pulse", {})
    pulses = find_pulses(ink, ppm, gray=gray)
    if not pulses:
        # A coloured grid in the mask runs on along the pulse's legs (ECG-Image-Kit's red dashed
        # lines): the pulse is looked for again on the dark ink alone. Only when nothing was
        # found, so pages that already worked are unchanged (SD-086).
        pulses = find_pulses(dark_ink(ink, gray), ppm, gray=gray, top_search_mm=float(p_cfg.get("top_search_mm", 0.0)))
    if not pulses and p_cfg.get("retry_widen_px") and not grid_in_mask(ink, ppm):
        # A real strip's pulse: a thin line, slanted by the paper's curl, broken by the mask
        # into short pieces over two or three columns. Found again on a gap-tolerant copy;
        # only when nothing was found, so pages that already worked are unchanged (SD-059).
        # Not when the grid's lines are in the mask: widened, a tall T wave passes for a
        # pulse there (SD-079); no pulse is then the honest answer.
        pulses = find_pulses(widen_strokes(ink, int(p_cfg["retry_widen_px"]), int(p_cfg.get("retry_close_px", 5))), ppm,
                             gray=gray)
    stack = int(p_cfg.get("topless_min_stack") or 0)
    if stack > 0 and len(pulses) < stack:
        # SD-207: the legs are in the mask, the thin flat top is not. A column of three or more such pulses says more than
        # the one or two found above (on the widened copy a QRS passed for the only pulse of a twelve-row page).
        topless = find_topless_pulses(widen_strokes(ink, int(p_cfg.get("retry_widen_px", 5)), int(p_cfg.get("retry_close_px", 5))),
                                      gray, ppm, min_stack=stack)
    else:
        topless = []
    if topless:
        pulses = topless        # one height all down the column: nothing to extend (it ran on into the next row's pulse, 3.8 mm below)
    elif p_cfg.get("extend_max_gap_mm"):
        # D180: a pulse found as its top piece (edges broken further down) is extended while
        # both edges continue; the gain from a 5-mm piece of a 20-mm pulse was 4x off.
        pulses = extend_pulses(ink, pulses, ppm, max_gap_mm=float(p_cfg["extend_max_gap_mm"]))
    if p_cfg.get("edge_frac") and pulses:
        pulses = pulses_at_row_edges(ink, pulses, float(p_cfg["edge_frac"]))
    dbg.pulses = pulses
    t = tick("segment+pulse", t)

    # 4. Layout: trace rows + registry; the page frame (rows, time origin, ink extent).
    stroke_h = cfg["layout"].get("stroke_min_height_mm", 3.0)
    bridge = cfg["layout"].get("stroke_bridge_mm", 0.0)
    m2 = int(round(2.0 * ppm))       # a pulse's feet: about 1 mm on each side
    pulse_boxes = [(p.x_left - m2, p.top - m2, p.x_right + m2, p.bottom + m2) for p in pulses]
    guess = detect_layout(ink, ppm, pitch_tol=cfg["layout"]["pitch_tolerance"], pulse_bottoms=[p.bottom for p in pulses],
                          stroke_min_height_mm=stroke_h, stroke_bridge_mm=bridge, exclude_boxes=pulse_boxes,
                          min_gap_frac=cfg["layout"].get("min_row_gap_frac"),
                          drift_smooth_mm=cfg["layout"].get("drift_smooth_mm"))
    gl_cfg = (cfg.get("segmentation") or {}).get("drop_grid_lines") or {}
    if guess.name is None and not hints.layout and gl_cfg.get("enabled") and grid_in_mask(ink, ppm):
        # SD-099: a black grid (b/w scan) is in the mask as dark as the trace and its lines pass
        # for rows. Only then (no layout found) its straight 5-mm lines go and the rows are
        # looked for again; a page read without it is never touched (on clean renders the
        # removal took baseline pieces lying on a line: HR 64 -> 70).
        clean, dropped = drop_grid_lines(ink, ppm, keep_boxes=pulse_boxes, min_h_mm=float(gl_cfg.get("min_h_mm", 20)),
                                         min_v_mm=float(gl_cfg.get("min_v_mm", 8)), tile_mm=gl_cfg.get("tile_mm"))
        if dropped:
            again = detect_layout(clean, ppm, pitch_tol=cfg["layout"]["pitch_tolerance"],
                                  pulse_bottoms=[p.bottom for p in pulses], stroke_min_height_mm=stroke_h,
                                  stroke_bridge_mm=bridge, exclude_boxes=pulse_boxes,
                                  min_gap_frac=cfg["layout"].get("min_row_gap_frac"))
            if again.name is not None:
                ink, guess = clean, again
                mask = TraceMask(ink=ink, darkness=mask.darkness, method=mask.method + "+nogrid")
                warnings.append("GRID_IN_TRACE")
    strokes = long_stroke_mask(ink, ppm, min_height_mm=stroke_h, bridge_mm=bridge, exclude_boxes=pulse_boxes)
    # D423: a wave taken for a pulse does not say where the rows start; a noisy trace is in short pieces.
    before = pulses_before_rows(pulses, strokes, guess.baselines, ppm)
    pulse_right = [p.x_right for p in before]
    pieces = long_stroke_mask(ink, ppm, 4.0, 0.0, bridge_mm=1.0, min_piece_mm=1.0, exclude_boxes=pulse_boxes)
    strokes, pieces = without_feet(strokes, before, ppm), without_feet(pieces, before, ppm)
    # D423: 6x2 or 3x4 with three rhythm strips, and which leads the strips show: the rows' own curves say.
    six = None
    if guess.repeats_open:
        six = which_six(guess.baselines, strokes, pieces, ppm, pulse_right)
        if six.limbs_only:              # six limb leads for ten seconds: no layout of ours
            guess = dataclasses.replace(guess, name=None, repeats_open=False)
        elif six.name is not None:
            pitch = get_layout(six.name).row_pitch_mm
            near = abs(guess.pitch_mm - pitch) <= cfg["layout"]["pitch_tolerance"] * pitch
            guess = dataclasses.replace(guess, name=six.name, uncertain=guess.drift, repeats_open=False,
                                        confidence=0.4 if guess.drift else 0.9 if near else 0.8)
    elif guess.rows == 7 and is_six_and_strip(guess.baselines, strokes, pieces, ppm, pulse_right):      # D449
        pitch = get_layout(SIX_AND_STRIP).row_pitch_mm
        near = guess.pitch_mm is not None and abs(guess.pitch_mm - pitch) <= cfg["layout"]["pitch_tolerance"] * pitch
        guess = dataclasses.replace(guess, name=SIX_AND_STRIP, uncertain=guess.drift, confidence=0.4 if guess.drift else 0.9 if near else 0.8)
    dbg.rows = guess.rows
    profile = device_profile(hints.device_profile)
    profile_id = None
    if hints.layout:
        layout_name, layout_conf = registry_name(hints.layout), 1.0
    else:
        layout_name, layout_conf = guess.name, guess.confidence
        prior = profile.layouts[0] if profile is not None and len(profile.layouts) == 1 else None
        if prior is not None and (guess.name is None or guess.uncertain or guess.name == prior):
            # The machine's profile (S2): a prior when the rows leave the layout open, a
            # confirmation when they agree; it never overrides what the page shows.
            profile_id = profile.id
            if guess.name == prior and not guess.uncertain:
                layout_conf = max(layout_conf, 0.9)
            else:
                layout_name, layout_conf = prior, max(0.4, layout_conf if guess.name == prior else 0.4)
                warnings.append("LAYOUT_UNCERTAIN")
        elif guess.uncertain and guess.name:
            warnings.append("LAYOUT_UNCERTAIN")
            if guess.repeats_open:      # D423: the other layout with as many rows names the leads otherwise
                warnings.append("LAYOUT_TWO_WAYS")
    mine = {"confirmed_by_user": bool(hints.layout), "device_profile_id": profile_id}
    frame = None
    if layout_name is not None:
        spec = get_layout(layout_name)
        if six is not None and six.strips and layout_name == THREE_STRIPS:
            spec = dataclasses.replace(spec, rhythm=six.strips)
        frame = frame_page(spec, guess.baselines, strokes, ppm, pulse_right, pieces)
    dbg.frame = frame
    if (frame is not None and not hints.layout and "LAYOUT_UNCERTAIN" in warnings and not guess.repeats_open and not guess.drift
            and profile_id is None and abs(frame.pitch_px / ppm - spec.row_pitch_mm) <= cfg["layout"]["pitch_tolerance"] * spec.row_pitch_mm):
        # Rows filled/picked to the registry count at the registry pitch: the layout is settled.
        warnings.remove("LAYOUT_UNCERTAIN")
        layout_conf = max(layout_conf, 0.8)
    t = tick("layout", t)
    if (frame is not None and spec.start_pulse_required
            and (frame.column_x0 is None or not any(p.x_right <= frame.x0 + ppm for p in pulses))):
        # A strip names its groups by position from the start pulse: without the pulse, or
        # with groups missing, the photo does not show the whole strip (SD-059).
        reasons.append("PAGE_INCOMPLETE")
        return result("rejected", ppm=raw_ppm, contrast=contrast,
                      layout=Layout(name=layout_name, confidence=layout_conf, **mine))
    if layout_name is None or frame is None:
        reasons.append("LAYOUT_UNKNOWN")
        if six is not None and six.limbs_only:      # D423: known what it is; no other reader may name six rows V1-V6
            reasons.append("LIMB_LEADS_ONLY")
        return result("rejected", ppm=raw_ppm, contrast=contrast,
                      layout=Layout(name=layout_name, confidence=layout_conf, **mine))
    # Header / footer OCR only outside the trace rows (TZ §5.4: never on the trace).
    ocr_speeds: list[float] = []
    mixed: tuple[float, float] | None = None
    ocr_gains: list[float] = []
    h_img = rect.bgr.shape[0]
    o_cfg = c_cfg["ocr"]
    clear, near = o_cfg.get("row_clear_pitch", 0.6), o_cfg.get("row_near_pitch", 0.6)
    band = o_cfg.get("min_band_mm", 0.0) * ppm
    # A band at least ``min_band_mm`` tall at the page edge, but never nearer a row than
    # ``row_near_pitch``: ECG-Image-Kit prints "25mm/s 10mm/mV" ~6 mm under the rhythm
    # trace and 3 mm from the edge, where "0.6 pitch" left no band at all (SD-085).
    top = int(max(0.0, min(frame.baselines[0] - near * frame.pitch_px,
                           max(frame.baselines[0] - clear * frame.pitch_px, band))))
    bottom = int(min(h_img, max(frame.baselines[-1] + near * frame.pitch_px,
                                min(frame.baselines[-1] + clear * frame.pitch_px, h_img - band))))
    if c_cfg["ocr"]["enabled"]:
        rec = o_cfg.get("rec_model")
        ocr_kw = dict(min_band_px=int(4 * ppm), min_tile_px=int(o_cfg.get("tile_min_mm", 0) * ppm),
            overlap_px=int(o_cfg.get("tile_overlap_mm", 0) * ppm),
            colour_frac=float(o_cfg.get("colour_retry_frac", 0.0)),
            rec_model=str(repo_root() / rec) if rec else None, rec_sha256=o_cfg.get("rec_sha256"),
            whole_header=bool(o_cfg.get("whole_header", False)),
            tile_threads=int(o_cfg.get("tile_threads", 1)))
        reading = read_bands(rect.bgr, header_frac=top / h_img, footer_frac=(h_img - bottom) / h_img, **ocr_kw)
        close = int(frame.baselines[-1] + near * frame.pitch_px)
        if (o_cfg.get("footer_retry") and hints.paper_speed_mm_s is None and reading.available and not reading.speeds
                and close < bottom):
            # SD-207: the settings printed right under the last row were cut by the band's upper edge.
            # Blank paper is added below a low band up to a third of a tile: the detector enlarges a band's short side to
            # 736 px, and a 5-mm band as wide as a tile took it over the scan's deadline.
            strip = rect.bgr[close:]
            low = max(0, ocr_kw["min_tile_px"] // 3 - strip.shape[0])
            strip = cv2.copyMakeBorder(strip, 0, low, 0, 0, cv2.BORDER_REPLICATE)
            again = read_bands(strip, header_frac=0.0, footer_frac=1.0, **ocr_kw)
            if again.speeds:
                boxes = [dataclasses.replace(b, y0=b.y0 + close, y1=b.y1 + close) for b in again.boxes]
                reading = dataclasses.replace(reading, texts=[*reading.texts, *again.texts], boxes=[*reading.boxes, *boxes],
                                              speeds=again.speeds, gains=reading.gains or again.gains)
        dbg.ocr_texts = reading.texts            # in-process only: may hold a name; never stored or logged
        ocr_speeds, ocr_gains = reading.speeds, reading.gains
        mixed = mixed_gain(reading.texts, c_cfg["gains_mm_mv"])
        if mixed:                         # "10/5 mm/mV": the sheet's gain is the limb leads' (SD-153), not the 5
            ocr_gains = [mixed[0]]
        if reading.available and reading.boxes:
            header = header_ocr_fields(reading, o_cfg.get("device_models", []))
            if narrow_filter(header, q_cfg):
                warnings.append("NARROW_FILTER")
    t = tick("ocr", t)
    # SD-207: twelve rows of one lead each hold as long a record as was printed, not always ten seconds.
    one_column = not spec.rhythm and all(len(row) == 1 for row in spec.rows) and len(spec.rows) > 1
    layout_speed = frame.implied_speed_mm_s if layout_conf >= 0.7 else None
    if one_column and layout_speed and len(set(ocr_speeds)) == 1 and layout_speed < ocr_speeds[0]:
        layout_speed = None
    decision = resolve(px_per_mm=ppm, grid_residual_mm=rect.residual_mm, pulse=summarize_pulses(pulses),
                       ocr_speeds=ocr_speeds, ocr_gains=ocr_gains, cfg=c_cfg,
                       pulse_width_s=spec.pulse.width_s if spec.pulse.present else None,
                       layout_speed=layout_speed,
                       user_speed=hints.paper_speed_mm_s, user_gain=hints.gain_mm_mv)
    decision.calibration.px_per_mm_x = round(raw.px_per_mm_x, 4) if raw.px_per_mm_x else None
    decision.calibration.px_per_mm_y = round(raw.px_per_mm_y, 4) if raw.px_per_mm_y else None
    warnings += decision.warnings

    # 5. Traces: registry panels, vectorisation, validation (TZ §5.7-5.8).
    v_cfg = cfg.get("vectorize", {})
    if one_column and decision.calibration.paper_speed_mm_s and frame.ink_x1 is not None:
        shown_s = (frame.ink_x1 - frame.x0) / (decision.speed_for_traces * ppm)
        if float(cfg["layout"].get("min_record_s", 3.0)) <= shown_s < cfg.get("validate", {}).get("min_page_extent", 0.8) * spec.panel_s:
            spec = dataclasses.replace(spec, panel_s=round(shown_s, 2))
    plist = panels(spec, frame, ppm, decision.speed_for_traces)
    lab = v_cfg.get("labels") or {}
    if lab.get("enabled"):
        # SD-102: a lead's label ("II", "aVL", "V1") printed at the start of its row, in the
        # trace band: read as trace it began II with a 2-mm "S wave" (ecgdig 1004-v1: II r 0.60,
        # amplitude x1.6 while the other leads were at 0.99). At each panel's start only ink
        # belonging to a long stroke (the trace) is kept.
        mask = TraceMask(ink=drop_labels(mask.ink, long_stroke_mask(mask.ink, ppm, min_height_mm=stroke_h,
                                                                    bridge_mm=bridge, exclude_boxes=pulse_boxes),
                                         plist, ppm, window_mm=float(lab.get("window_mm", 8.0)),
                                         before_mm=float(lab.get("before_mm", 1.0)), band_px=0.5 * frame.pitch_px,
                                         far_mm=float(lab.get("far_mm", 0.0))),
                         darkness=mask.darkness, method=mask.method)
    try:
        readings = read_panels(mask, plist, px_per_mm=ppm,
                               speed_mm_s=decision.speed_for_traces, gain_mm_mv=decision.gain_for_traces,
                               pitch_px=frame.pitch_px, fs_out=fs_out, cfg=v_cfg)
    except Exception:
        reasons.append("PROCESSING_ERROR")
        return result("rejected", calibration=decision.calibration, ppm=raw_ppm, contrast=contrast)
    dbg.readings = readings
    t = tick("traces", t)
    if hints.piece and frame.ink_x1 is not None:
        # A sheet of a study on several pages (S2): its trace stops where its ink does; read
        # on over the blank paper it would run into the paper's edge (a 3-6 mV spike).
        end_s = (frame.ink_x1 - frame.x0) / (decision.speed_for_traces * ppm)
        for r in readings:
            tr = r.trace
            stop = max(0, int(round((end_s - tr.start_s) * fs_out)))
            if stop < len(tr.samples_mv):
                tr.samples_mv = tr.samples_mv[:stop] + [None] * (len(tr.samples_mv) - stop)
    chest = chest_gain(mixed, hints.gain_chest_mm_mv, decision.gain_for_traces)
    if chest is not None:
        rescale_chest(readings, decision.gain_for_traces / chest)
        decision.calibration.gain_chest_mm_mv = chest
        warnings.append("MIXED_GAIN")
    elif mixed and decision.gain_for_traces and abs(mixed[0] - decision.gain_for_traces) > 1e-6:
        warnings.append("GAIN_SOURCES_DISAGREE")      # the header's limb gain is not the sheet's: nothing rescaled
    al_cfg = v_cfg.get("align") or {}
    if al_cfg.get("enabled") and not hints.piece:
        # SD-168: the rows' windows put back in time by the beats of the rhythm strip (a residual skew of the sheet)
        from ecgscan.vectorize.align import align_readings

        dbg.alignment = align_readings(readings, fs_out, al_cfg)
    leads = {r.panel.lead: r.trace for r in readings if r.panel.kind == "panel"}
    rhythm = [r.trace for r in readings if r.panel.kind == "rhythm"]
    val = cfg.get("validate", {})
    cover = [r.trace.coverage or 0.0 for r in readings]
    if float(np.median(cover)) < val.get("min_median_coverage", 0.5) and not hints.piece:
        # The ink ends well before the layout's last column: the photo shows part of the
        # page (a piece of a strip), not broken traces. Only the reason differs; both refuse,
        # and a part of a page is a layout matter for the callers (SD-067).
        width_px = spec.record_s * decision.speed_for_traces * ppm
        shown = None if frame.ink_x1 is None or width_px <= 0 else (frame.ink_x1 - frame.x0) / width_px
        partial = shown is not None and shown < val.get("min_page_extent", 0.8)
        reasons.append("PAGE_INCOMPLETE" if partial else "TRACE_BROKEN")
        return result("rejected", calibration=decision.calibration, ppm=raw_ppm, contrast=contrast,
                      layout=Layout(name=layout_name, confidence=layout_conf, **mine))
    cons = limb_consistency([(r.panel.lead, r.trace) for r in readings], fs_out)
    if one_column and val.get("limb_drift_s") and cons.score is not None and cons.score < val.get("limb_warn", 0.7):
        # SD-207: rows as wide as the sheet: its bend, not the leads, may be what differs.
        cons = limb_consistency([(r.panel.lead, r.trace) for r in readings], fs_out, drift_s=float(val["limb_drift_s"]))
    dbg.consistency = cons
    if cons.score is not None and cons.score < val.get("limb_warn", 0.7):
        warnings.append("LIMB_LEADS_INCONSISTENT")
    # The rhythm strip against the panels recorded with it (SD-060). Disagreement means one
    # of them is misread: the doctor looks. A strip unrelated to every panel it overlaps
    # (glare, a stain on the strip) stays in the result for the doctor but is flagged and
    # left out of the measurements: it gave HR 49 for 64 and 56 for 78.
    # D423: which leads the three strips are is the user's choice on many machines, and the names here are only the two
    # usual orders. The page tells: the strip repeats the panel of its own lead. One that does so clearly better than any
    # other lead's is measured for its ten seconds; a strip II nearer to another lead's panel makes the page doubtful
    # (aVF for II gave a false axis with no gate).
    for rt in rhythm:
        checks = rhythm_check(leads, rt, fs_out)
        dbg.rhythm_checks[rt.lead] = checks
        if rhythm_inconsistent(checks, val.get("rhythm_warn", 0.5), val.get("rhythm_warn_rule", "any")):
            warnings.append("RHYTHM_INCONSISTENT")
        if checks and min(checks.values()) >= val.get("rhythm_unrelated", 0.9):
            rt.flags = sorted({*rt.flags, RHYTHM_MISMATCH})
            rt.quality = 0.0
        if len(spec.rhythm) > 1:
            misses = strip_misses(leads, rt, fs_out)
            dbg.strip_misses[rt.lead] = {m: round(v, 4) for m, v in misses.items()}
            if strip_is_its_lead(misses, rt.lead, val.get("strip_same", 0.15), val.get("strip_ratio", 0.7)):
                rt.flags = sorted({*rt.flags, RHYTHM_REPEATS_PANEL})
            if rt.lead == "II" and strip_is_another(misses, rt.lead, val.get("strip_other", 0.02)):
                warnings.append("RHYTHM_INCONSISTENT")
    if val.get("speed_hr_check") and header is not None and header.device_measurements is not None:
        ratio = speed_hr_ratio([*leads.values(), *rhythm], fs_out, header.device_measurements.hr_bpm,
                               min_beats=int(val.get("speed_hr_min_beats", 5)))
        if speed_suspect(ratio, tuple(tuple(b) for b in val.get("speed_hr_bands", ((0.45, 0.55), (1.8, 2.2))))):
            warnings.append("SPEED_HR_MISMATCH")
    if any("TRACE_GAPS" in r.trace.flags for r in readings):
        warnings.append("TRACE_GAPS")
    if any("LEAD_OVERLAP" in r.trace.flags for r in readings):
        warnings.append("LEAD_OVERLAP")
    if min(cover) < val.get("lead_min_coverage", 0.8) and not hints.piece:
        warnings.append("LEAD_INCOMPLETE")          # a lead is largely missing (glare, stain): the doctor looks
    if rhythm_strip_absent(spec, val.get("rhythm_min_s")) and not hints.piece:
        # SD-106: no lead long enough to judge the rhythm (a 3x4 page without a rhythm strip: 2-4
        # beats a lead). Atlas pages so read gave atrial fibrillation on sinus rhythm: the doctor looks.
        warnings.append("RHYTHM_STRIP_ABSENT")
    coh_floor = val.get("coherence_min")
    if weak_grid and val.get("weak_grid_guard", True) and coh_floor is not None:
        # SD-124: a read on a weak grid must repeat itself beat to beat on every lead that can be judged.
        verdicts = [c for c in coherence_by_lead(leads, rhythm, fs_out).values() if c is not None]
        if len(verdicts) < int(val.get("weak_grid_min_verdicts", 3)) or min(verdicts) < coh_floor:
            reasons.append("GRID_NOT_FOUND")
            return result("rejected", calibration=decision.calibration, ppm=raw_ppm, contrast=contrast,
                          layout=Layout(name=layout_name, confidence=layout_conf, **mine))
    lead_q = float(np.median([r.quality for r in readings]))
    cons_f = 1.0 if cons.score is None else float(np.clip(0.5 + cons.score, 0.0, 1.0))
    overall = lead_q * cons_f * raw.confidence ** 0.5 * (decision.calibration.confidence if decision.established else 0.5)
    trusted = (decision.established and overall >= val.get("ok_min_overall", 0.6)
               and not {"LAYOUT_UNCERTAIN", "LIMB_LEADS_INCONSISTENT", "LEAD_INCOMPLETE",
                        "RHYTHM_INCONSISTENT"} & set(warnings)
               # Light correction is verified on synthetic pages only: the doctor confirms (SD-062).
               and not ("LOW_LIGHT" in warnings and q_cfg.get("low_light_needs_confirmation", True))
               and "FADED_PAPER" not in warnings
               # SD-099: grid lines taken out of the mask may have taken trace pieces with them.
               and "GRID_IN_TRACE" not in warnings
               # SD-106: no lead long enough for the rhythm: never "ok" by itself.
               and "RHYTHM_STRIP_ABSENT" not in warnings
               # D170: a coarse read is never "ok" by itself: the doctor confirms.
               and "LOW_RESOLUTION_COARSE" not in warnings)
    status = "ok" if trusted else "needs_confirmation"
    layout = Layout(name=layout_name, registry_version=spec.registry_version, confidence=layout_conf, **mine)
    res = result(status, calibration=decision.calibration, layout=layout, leads=leads, rhythm=rhythm,
                 overall=overall, ppm=raw_ppm, contrast=contrast)
    res.quality.limb_lead_consistency = cons.score
    hump_scale = val.get("qrs_hump_scale")
    pr_ratio = val.get("pr_min_onset_ratio")
    if status == "ok" and (val.get("beat_check", True) or hump_scale or pr_ratio is not None):
        check = measurement_check(res, hump_scale=hump_scale)
        if val.get("beat_check", True) and check.beats_agree is False:
            # Accurate traces can still give a wrong rhythm downstream (CardioLens D130): the
            # beats the measurement keeps disagree with the beats the page columns show.
            res.warnings = sorted({*res.warnings, "BEATS_INCONSISTENT"})
            res.status = "needs_confirmation"
        if (check.qrs_ms is not None and check.qrs_ms_low_hump is not None
                and abs(check.qrs_ms_low_hump - check.qrs_ms) > val.get("qrs_unstable_ms", 20.0)):
            # The QRS end hinges on a small terminal R' (SD-057): exact traces, unstable width.
            res.warnings = sorted({*res.warnings, "QRS_UNSTABLE"})
            res.status = "needs_confirmation"
        if pr_unstable(check, pr_ratio):
            # SD-110: the PR rests on fallback P onsets: RR, QRS and QT right, PR off by 40-60 ms.
            res.warnings = sorted({*res.warnings, "PR_UNSTABLE"})
            res.status = "needs_confirmation"
    coh_min = val.get("coherence_min")
    if res.status == "ok" and coh_min is not None:
        # SD-117: a panel lead that does not repeat its own beat is a lead that may be misread.
        coh = coherence_by_lead(leads, rhythm, fs_out)
        if any(c is not None and c < coh_min for c in coh.values()):
            res.warnings = sorted({*res.warnings, "LEAD_INCOHERENT"})
            res.status = "needs_confirmation"
    st_cfg = val.get("st_reliability") or {}
    if st_cfg.get("enabled"):
        verdict = assess_st(res, st_cfg)            # SD-196: a warning only; the status and the numbers stay
        if verdict["reliable"] is False:
            res.warnings = sorted({*res.warnings, "ST_UNRELIABLE"})
    art_cfg = val.get("artifacts") or {}
    if art_cfg.get("enabled"):
        found = assess_artifacts(res, art_cfg)          # SD-198: warnings only; the status and the numbers stay
        if found["codes"]:
            res.warnings = sorted({*res.warnings, *found["codes"]})
    t = tick("validate", t)
    if artifacts_dir is not None:
        from ecgscan.artifacts import write_artifacts

        # The header and footer bands carry the patient's name, ID and date: blanked in every
        # image the service keeps or sends, whatever the client masked (D136).
        bands = (top, bottom) if cfg.get("artifacts", {}).get("mask_bands", True) else None
        res.artifacts = write_artifacts(artifacts_dir, rectified=rect.bgr, mask=mask.ink, readings=readings,
                                        keep_rows=bands)
        tick("artifacts", t)
    return res


def warm_up(config: dict | None = None) -> float:
    """Scan one synthetic page so the first real scan does not pay for loading the
    segmentation model, the OCR engine and the CardioLens modules (~5 s, SD-056).
    Returns the seconds spent; never raises (a broken install shows on the real scan)."""
    t = time.perf_counter()
    try:
        import cv2

        from ecgscan.bench.cases import bench_config
        from ecgscan.bench.render import RenderSpec, render_page
        from ecgscan.bench.sources import pick_preset, synthetic_signal

        rng = np.random.default_rng(0)
        sig = synthetic_signal(pick_preset(bench_config()["sources"]["synthetic"]["adult"], rng), rng, 0)
        img, _ = render_page(sig.leads_mv, sig.fs, get_layout("3x4+rhythm"), RenderSpec(px_per_mm=10.0))
        scan(cv2.imencode(".png", img)[1].tobytes(), config=config)
    except Exception as exc:  # warm-up only: a broken install shows on the real scan
        import logging

        logging.getLogger(__name__).warning("scanner warm-up failed: %s", type(exc).__name__)
    return time.perf_counter() - t
