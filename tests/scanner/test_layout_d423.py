"""D423: a 3x4 page with three rhythm strips read as 6x2, and the rows of a page starting late."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from ecgscan.bench.render import RenderSpec, render_page
from ecgscan.contract.cardiolens_adapter import to_signal_representation
from ecgscan.contract.models import RHYTHM_REPEATS_PANEL
from ecgscan.layout import available_layouts, get_layout
from ecgscan.layout import six_rows as S
from ecgscan.layout.detect import SAME_ROWS
from ecgscan.layout.panels import frame_page, pulses_before_rows, without_feet
from ecgscan.layout.rows import long_stroke_mask
from ecgscan.pipeline import ScanDebug, ScanHints, scan

cv2 = pytest.importorskip("cv2")
PPM = 10.0


_DRAWN: dict = {}


def _page(mv, layout):
    """(ink without the grid, truth) of a drawn page: the layout step alone, no photo in between."""
    layout = get_layout(layout) if isinstance(layout, str) else layout
    key = (layout.name, layout.rhythm, *(np.asarray(v).tobytes() for v in mv.values()))
    if key not in _DRAWN:
        img, gt = render_page(mv, 500.0, layout, RenderSpec(header=False, px_per_mm=PPM))
        _DRAWN[key] = img.max(axis=2) < 130, gt
    ink, gt = _DRAWN[key]
    return ink.copy(), gt


def _boxes(gt):
    """The box of each row's real pulse, as the pipeline cuts it (2 mm around)."""
    return [(int(7 * PPM), int(y - 12 * PPM), int(16 * PPM), int(y + 2 * PPM)) for y in sorted({t.baseline_px for t in gt.traces})]


def _pulse(x_mm, bottom, w_mm=5.0, h_mm=10.0):
    return SimpleNamespace(x_left=int(x_mm * PPM), x_right=int((x_mm + w_mm) * PPM), top=int(bottom - h_mm * PPM), bottom=int(bottom),
                           width_mm=w_mm, height_mm=h_mm)


def _deep(mv, leads=("V2", "V3"), factor=6.0):
    """The chest leads' waves reach into the neighbour rows, as on most real pages."""
    return {k: v * factor if k in leads else v for k, v in mv.items()}


def _png(mv, layout, **spec):
    img, gt = render_page(mv, 500.0, get_layout(layout) if isinstance(layout, str) else layout, RenderSpec(header=False, px_per_mm=PPM, **spec))
    return cv2.imencode(".png", img)[1].tobytes(), gt


# --- which layout -----------------------------------------------------------------------------------------

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
V1_FIRST, II_FIRST = ("V1", "II", "V5"), ("II", "V1", "V5")


def _with_strips(order):
    return dataclasses.replace(get_layout("3x4+3rhythm"), rhythm=order)


def _asked(ink, gt, pulses=None):
    """``which_six`` as the pipeline asks it."""
    base = sorted({int(t.baseline_px) for t in gt.traces})
    boxes = _boxes(gt)
    st = long_stroke_mask(ink, PPM, min_height_mm=2.0, bridge_mm=1.0, exclude_boxes=boxes)
    pieces = long_stroke_mask(ink, PPM, 4.0, 0.0, bridge_mm=1.0, min_piece_mm=1.0, exclude_boxes=boxes)
    return S.which_six(base, st, pieces, PPM, [int(14 * PPM)] * 6 if pulses is None else pulses)


@pytest.mark.parametrize(("layout", "strips"), [("6x2", None), ("3x4+3rhythm", V1_FIRST), ("3x4+3rhythm", II_FIRST)])
@pytest.mark.parametrize("factor", [1.0, 3.0, 5.0])
def test_the_rows_say_which_page_they_are(synth_mv, layout, strips, factor):
    """With deep chest waves in the neighbour rows, too: 27 of 33 drawn three-strip pages were "6x2, for sure", and all the
    real ones, whose strips are II, V1, V5 and not V1, II, V5."""
    ink, gt = _page(_deep(synth_mv, factor=factor), layout if strips is None else _with_strips(strips))
    got = _asked(ink, gt)
    assert (got.name, got.strips) == (layout, strips)
    assert min(got.miss_six, got.miss_strips) < 0.35 and max(got.miss_six, got.miss_strips) > 0.7


def test_no_third_layout_with_six_rows():
    """With a third one in the registry the rows' curves would no longer be asked, without a word (``detect_layout``)."""
    assert sorted(n for n in available_layouts() if get_layout(n).n_trace_rows == 6) == sorted(SAME_ROWS)


def _rows(mv, layout, strips=V1_FIRST):
    """The six rows' curves in mm, straight from the leads."""
    x = {k: np.asarray(v, float)[::5][:1000] * 10.0 for k, v in mv.items()}
    if layout == "6x2":
        rows = [np.r_[x[a][:500], x[b][500:]] for a, b in zip(LEADS[:6], LEADS[6:], strict=True)]
    else:
        cells = (("I", "aVR", "V1", "V4"), ("II", "aVL", "V2", "V5"), ("III", "aVF", "V3", "V6"))
        rows = [np.concatenate([x[m][250 * q:250 * (q + 1)] for q, m in enumerate(r)]) for r in cells] + [x[m] for m in strips]
    return np.array(rows)


PAGES = [("6x2", None), ("3x4+3rhythm", V1_FIRST), ("3x4+3rhythm", II_FIRST)]


@pytest.mark.parametrize(("layout", "strips"), PAGES)
def test_the_equalities_hold_for_their_own_page_only(synth_mv, layout, strips):
    got = S.six_rows(_rows(synth_mv, layout, strips))
    own, other = (got.miss_six, got.miss_strips) if layout == "6x2" else (got.miss_strips, got.miss_six)
    assert (got.name, got.strips) == (layout, strips) and own < 0.02 and other > 0.8


@pytest.mark.parametrize(("layout", "strips"), PAGES)
def test_rows_a_few_millimetres_apart_in_time_say_the_same(synth_mv, layout, strips):
    rows = _rows(synth_mv, layout, strips)
    moved = np.array([np.roll(r, d) for r, d in zip(rows, (0, 9, -9, 18, -14, 5), strict=True)])
    got = S.six_rows(moved)
    assert (got.name, got.strips) == (layout, strips)


@pytest.mark.parametrize(("layout", "strips"), PAGES)
@pytest.mark.parametrize("lost", [[(0, 0, 400)], [(3, 0, 1000)], [(1, 100, 300), (5, 600, 1000)]])
def test_a_page_with_a_piece_of_trace_lost_still_says(synth_mv, layout, strips, lost):
    rows = _rows(synth_mv, layout, strips)
    for r, a, b in lost:
        rows[r, a:b] = np.nan
    got = S.six_rows(rows)
    assert got.name in (layout, None)
    assert got.name == layout or lost != [(0, 0, 400)] or layout != "6x2"


def test_other_pages_with_six_rows_are_a_question(synth_mv):
    """aVL, I, -aVR, II, aVF, III (Cabrera) is no 6x2 page, and rows with nothing in common are no page."""
    x = _rows(synth_mv, "6x2")
    cabrera = np.array([x[4], x[0], -x[3], x[1], x[5], x[2]])
    cabrera[:, 500:] = x[:, 500:]
    noise = np.random.default_rng(1).normal(0, 2, (6, 1000))
    for rows in (cabrera, noise, np.zeros((6, 1000)), np.full((6, 1000), np.nan)):
        assert S.six_rows(rows).name is None


@pytest.mark.parametrize(("six", "strips", "name"), [
    (0.10, 0.90, "6x2"), (0.90, 0.10, "3x4+3rhythm"), (S.FITS + 0.01, 1.0, None), (1.0, S.FITS + 0.01, None),
    (0.30, 0.30 + S.MARGIN - 0.01, None), (0.30 + S.MARGIN - 0.01, 0.30, None), (0.30, 0.30 + S.MARGIN + 0.01, "6x2")])
def test_a_page_is_named_when_one_fits_and_the_other_does_not(monkeypatch, six, strips, name):
    monkeypatch.setattr(S, "_miss", lambda parts, e: six if e in S._SIX else strips)
    assert S.six_rows(np.zeros((6, 1000))).name == name


@pytest.mark.parametrize("strips", [V1_FIRST, II_FIRST])
def test_a_page_that_asks_still_says_its_strips(synth_mv, strips):
    """The doctor says it is a 3x4 page with three strips; which strip is lead II is then not guessed."""
    rows = _rows(synth_mv, "3x4+3rhythm", strips)
    rows[:3] += np.random.default_rng(3).normal(0, 1.6, (3, 1000))
    got = S.six_rows(rows)
    assert (got.name, got.strips) == (None, strips)
    assert S.six_rows(np.full((6, 1000), np.nan)).strips is None


def test_six_limb_leads_for_ten_seconds_are_not_a_6x2_page(synth_mv):
    """The right half was read as V1-V6: 10 of 11 such drawn sheets were shown to the doctor."""
    x = {k: np.asarray(v, float)[::5][:1000] * 10.0 for k, v in synth_mv.items()}
    got = S.six_rows(np.array([x[m] for m in LEADS[:6]]))
    assert got.name is None and got.limbs_only and got.strips is None
    assert not S.six_rows(_rows(synth_mv, "6x2")).limbs_only


def test_a_right_half_that_cannot_be_read_is_not_held_against_the_page(synth_mv):
    rows = np.array([np.asarray(synth_mv[m], float)[::5][:1000] * 10.0 for m in LEADS[:6]])
    rows[:, 500:] = np.nan
    got = S.six_rows(rows)
    assert got.name == "6x2" and not got.limbs_only


@pytest.mark.parametrize(("known", "miss", "limbs"), [(3, 0.1, False), (4, 0.1, True), (7, S.LIMBS - 0.01, True), (7, S.LIMBS + 0.01, False)])
def test_when_the_right_half_says_it_is_limb_leads(monkeypatch, known, miss, limbs):
    late = {str(e): miss if k < known else None for k, e in enumerate(S._LATE)}
    monkeypatch.setattr(S, "_miss", lambda parts, e: late.get(str(e), 0.1 if e in S._SIX else 0.9))
    got = S.six_rows(np.zeros((6, 1000)))
    assert got.limbs_only is limbs and got.name == (None if limbs else "6x2")


def test_the_equalities_that_fail_badly_are_counted(monkeypatch):
    """On a 3x4 page some of the 6x2 equalities hold by chance; the ones that miss by twice the curve say it is none."""
    six = dict(zip(map(str, S._SIX), (0.1, 0.1, 0.1, 0.2, 1.9, 1.9, 1.9), strict=True))
    monkeypatch.setattr(S, "_miss", lambda parts, e: six.get(str(e), 0.2))
    assert S.six_rows(np.zeros((6, 1000))).name == "3x4+3rhythm"


@pytest.mark.parametrize("known", [2, 3])
def test_two_equalities_are_not_enough_for_a_page(monkeypatch, known):
    left = iter([None] * 7 + [0.1] + ([0.1] * (known - 1) + [None] * (4 - known)) * 2)
    monkeypatch.setattr(S, "_miss", lambda parts, e: next(left, None))
    assert S.six_rows(np.zeros((6, 1000))).name == ("3x4+3rhythm" if known == 3 else None)
    left = iter([0.1] * (known + 1) + [None] * 20)
    assert S.six_rows(np.zeros((6, 1000))).name == ("6x2" if known == 3 else None)


def test_a_scrap_of_trace_says_nothing(synth_mv):
    """A third of a quarter read in both rows is not compared; half of it is."""
    parts = S._quarters(_rows(synth_mv, "6x2"))
    equality = (1, {1: 1.0}, {0: 1.0, 2: 1.0})
    assert S._miss(parts, equality) < 0.02
    parts[1, 1, 125:] = np.nan
    assert S._miss(parts, equality) < 0.02
    parts[1, 0, :42] = np.nan
    assert S._miss(parts, equality) is None


@pytest.mark.parametrize(("layout", "strips"), PAGES)
def test_a_wandering_line_does_not_hide_the_page(synth_mv, layout, strips):
    """Each lead breathes in its own time: half a millivolt, 3 to 6 s a wave."""
    t = np.arange(len(synth_mv["I"])) / 500.0
    mv = {m: v + 0.5 * np.sin(2 * np.pi * t / (3 + 0.27 * k) + k) for k, (m, v) in enumerate(synth_mv.items())}
    ink, gt = _page(mv, layout if strips is None else _with_strips(strips))
    got = _asked(ink, gt)
    assert (got.name, got.strips) == (layout, strips)


def test_a_trace_in_short_pieces_is_still_compared(synth_mv):
    """08016, 03479: the mask broke a noisy first column into pieces shorter than a long stroke."""
    ink, gt = _page(synth_mv, "6x2")
    got = _asked(_broken(ink, 16, 141), gt)
    assert got.name == "6x2" and got.miss_six < 0.35


def test_where_no_trace_is_there_is_no_curve(synth_mv):
    """A gap is not a flat line: it says nothing about the leads."""
    ink, gt = _page(synth_mv, "6x2")
    ink[:, int(60 * PPM):int(80 * PPM)] = False
    base = sorted({int(t.baseline_px) for t in gt.traces})
    curves = S.row_curves(ink, base, 16 * PPM, PPM, 250 * PPM)
    assert np.isnan(curves[:, 185:250]).all() and np.isfinite(curves[:, 10:170]).mean() > 0.95 and np.isfinite(curves[:, 265:980]).mean() > 0.95


@pytest.mark.parametrize(("width_mm", "speed"), [(250, 25.0), (225, 25.0), (500, 50.0), (125, 12.5), (190, 19.0)])
def test_the_curves_are_ten_seconds_whatever_the_speed(monkeypatch, width_mm, speed):
    """A trace that ends a little early is not another speed; far off, the rows are taken as long as they are."""
    asked = {}
    monkeypatch.setattr(S, "row_curves", lambda ink, base, x0, ppm, px: asked.update(px=px) or np.zeros((6, 1000)))
    ink = np.zeros((1700, 5400), bool)
    base = [200 + 270 * k for k in range(6)]
    for y in base:
        ink[y:y + 3, 160:160 + width_mm * 10] = True
        for x in range(170, 160 + width_mm * 10 - 10, 200):
            ink[y - 60:y, x:x + 3] = True
    S.which_six(base, ink, ink, PPM, [])
    assert asked["px"] == pytest.approx(speed * 100, rel=0.01)


@pytest.mark.parametrize("strips", [V1_FIRST, II_FIRST])
def test_a_three_strip_page_is_scanned_with_its_own_strips(synth_mv, strips):
    """The whole scan. Lead II's strip is what the rhythm is read from: on a page with II on top it was V1's."""
    png, _ = _png(_deep(synth_mv, factor=4.0), _with_strips(strips))
    res = scan(png)
    assert res.layout.name == "3x4+3rhythm" and not {"LAYOUT_UNCERTAIN", "LAYOUT_TWO_WAYS"} & set(res.warnings)
    assert tuple(r.lead for r in res.rhythm) == strips and res.layout.confidence >= 0.8
    assert res.leads["V1"].start_s == pytest.approx(5.0, abs=0.05)
    for r in res.rhythm:
        x = np.interp(np.arange(1000) / 100, np.linspace(0, 10, len(r.samples_mv), endpoint=False), np.nan_to_num(np.asarray(r.samples_mv, float)))
        assert np.corrcoef(x[20:980], np.asarray(synth_mv[r.lead])[::5][20:980])[0, 1] > 0.9, r.lead


@pytest.mark.parametrize(("order", "right"), [(("II", "V1", "V5"), True), (("II", "V3", "V2"), False)])
def test_a_strip_is_scanned_with_a_word_on_whether_it_is_its_lead(synth_mv, order, right):
    """The whole scan: aVF in the place of V1 was shown as V1 for ten seconds (31 of 47 drawn pages with other strips)."""
    res = scan(_png(synth_mv, _with_strips(order))[0])
    assert res.layout.name == "3x4+3rhythm" and [t.lead for t in res.rhythm] == ["II", "V1", "V5"]
    seen = {t.lead for t in res.rhythm if RHYTHM_REPEATS_PANEL in t.flags}
    assert "II" in seen
    seen -= {"II"}
    assert "V1" in seen if right else not seen
    assert "RHYTHM_INCONSISTENT" not in res.warnings            # V1 and V5 have their panels: no doubt about the page
    windows = to_signal_representation(res).provenance.lead_windows
    assert {m for m in ("V1", "V5") if windows[m] == (0.0, 10.0)} == seen and windows["II"] == (0.0, 10.0)


def test_the_limits_of_a_strip_are_those_accepted(synth_mv, monkeypatch):
    """The whole scan with the misses given: 0.15 of its own panel and 0.7 of the nearest other one (configs/scanner)."""
    near = {"II": {"II": 0.010, "I": 0.012}, "V1": {"V1": 0.16, "V2": 0.90}, "V5": {"V5": 0.14, "V4": 0.19}}
    monkeypatch.setattr("ecgscan.pipeline.strip_misses", lambda leads, strip, fs: near[strip.lead])
    png, _ = _png(synth_mv, _with_strips(II_FIRST))
    marked = lambda r: {t.lead for t in r.rhythm if RHYTHM_REPEATS_PANEL in t.flags}
    res = scan(png)
    assert marked(res) == set() and "RHYTHM_INCONSISTENT" not in res.warnings
    near |= {"II": {"II": 0.040, "I": 0.012}, "V1": {"V1": 0.14, "V2": 0.90}, "V5": {"V5": 0.14, "V4": 0.21}}
    res = scan(png)
    assert marked(res) == {"V1", "V5"} and "RHYTHM_INCONSISTENT" in res.warnings


def test_three_strips_without_lead_ii_are_not_trusted(synth_mv):
    """The whole scan: aVF stood in lead II for ten seconds, with a false extreme axis and WPW (06873). The site gives no
    conclusion on RHYTHM_INCONSISTENT (``leads_inconsistent``)."""
    mv = dict(synth_mv)
    mv["I"] = 1.2 * np.roll(mv["V5"], 20)                       # the synthetic limb leads are all alike: made to differ
    mv["III"] = mv["II"] - mv["I"]
    mv |= {"aVR": -(mv["I"] + mv["II"]) / 2, "aVL": mv["I"] - mv["II"] / 2, "aVF": mv["II"] - mv["I"] / 2}
    warned = {}
    for order in (("II", "V1", "V5"), ("aVF", "V1", "V5")):
        dbg = ScanDebug()
        res = scan(_png(mv, _with_strips(order))[0], debug=dbg)
        assert res.layout.name == "3x4+3rhythm" and [t.lead for t in res.rhythm] == ["II", "V1", "V5"]
        warned[order[0]] = "RHYTHM_INCONSISTENT" in res.warnings
        assert min(dbg.rhythm_checks["II"].values()) < 0.5       # the check of a single strip lets both pass
        assert set(dbg.strip_misses) == {"II", "V1", "V5"}
    assert warned == {"II": False, "aVF": True}


def test_a_page_of_one_strip_is_checked_as_before(synth_mv):
    dbg = ScanDebug()
    res = scan(_png(synth_mv, "3x4+rhythm")[0], debug=dbg)
    assert [t.lead for t in res.rhythm] == ["II"] and res.rhythm[0].flags == [] and dbg.strip_misses == {}


def test_the_doctors_layout_stands_and_its_strips_are_still_read_off(synth_mv):
    png, _ = _png(synth_mv, _with_strips(II_FIRST))
    res = scan(png, hints=ScanHints(layout="3x4+3rhythm"))
    assert res.layout.confirmed_by_user and tuple(r.lead for r in res.rhythm) == II_FIRST
    res = scan(png, hints=ScanHints(layout="6x2"))
    assert res.layout.name == "6x2" and not res.rhythm


# --- where the rows start ---------------------------------------------------------------------------------

def _frame(ink, gt, pulses, layout="6x2"):
    boxes = [(p.x_left - 20, p.top - 20, p.x_right + 20, p.bottom + 20) for p in pulses]
    st = long_stroke_mask(ink, PPM, min_height_mm=2.0, bridge_mm=1.0, exclude_boxes=boxes)
    pieces = long_stroke_mask(ink, PPM, 4.0, 0.0, bridge_mm=1.0, min_piece_mm=1.0, exclude_boxes=boxes)
    base = sorted({int(t.baseline_px) for t in gt.traces})
    before = pulses_before_rows(pulses, st, base, PPM)
    return frame_page(get_layout(layout), base, st, PPM, [p.x_right for p in before], pieces), before


def _real(gt, rows=range(6)):
    base = sorted({t.baseline_px for t in gt.traces})
    return [_pulse(9, base[r]) for r in rows]


@pytest.mark.parametrize("waves", [[(60, 4)], [(60, 0), (60, 4), (61, 5)], [(30, r) for r in range(6)], [(18, 2)], [(18, r) for r in range(6)]])
def test_a_wave_taken_for_a_pulse_does_not_start_the_rows(synth_mv, waves):
    """13620: a 3-mm wave 72 mm into the page was "the last pulse", and the page began at 75 mm instead of 16."""
    ink, gt = _page(synth_mv, "6x2")
    base = sorted({t.baseline_px for t in gt.traces})
    false = [_pulse(x, base[r], 2.0, 3.4) for x, r in waves]
    frame, before = _frame(ink, gt, _real(gt) + false)
    assert frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)
    assert len(before) == 6 and all(p.x_left == 90 for p in before)


def test_only_false_pulses_on_the_page_are_all_left_out(synth_mv):
    """No real pulse found: a wave in the middle has its own trace before it."""
    ink, gt = _page(synth_mv, "6x2")
    base = sorted({t.baseline_px for t in gt.traces})
    ink[:, :int(15.5 * PPM)] = False
    frame, before = _frame(ink, gt, [_pulse(60, base[1], 2.0, 3.4), _pulse(60, base[3], 2.0, 3.4)])
    assert before == [] and frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)


@pytest.mark.parametrize("rows", [range(6), (0, 3), (5,), ()])
def test_the_real_pulses_all_stay(synth_mv, rows):
    ink, gt = _page(synth_mv, "6x2")
    pulses = _real(gt, rows)
    st = long_stroke_mask(ink, PPM, min_height_mm=2.0, bridge_mm=1.0, exclude_boxes=_boxes(gt))
    assert pulses_before_rows(pulses, st, sorted({int(t.baseline_px) for t in gt.traces}), PPM) == pulses
    assert pulses_before_rows(pulses, st, [], PPM) == pulses


def test_one_mark_in_the_margin_does_not_stand_for_the_pulses(synth_mv):
    """A letter or a stain left of the pulses, alone: the pulses still say where the rows start."""
    ink, gt = _page(synth_mv, "6x2")
    base = sorted({t.baseline_px for t in gt.traces})
    frame, before = _frame(ink, gt, [_pulse(1, base[0], 2.5, 4.0), *_real(gt)])
    assert len(before) == 7 and frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)


def _lined(mv, layout, line_mm, rows=None):
    """A page whose printer draws a line before each pulse, joined to it: (ink, truth, pulses, their boxes)."""
    lay = dataclasses.replace(get_layout(layout), margin_mm=20.0)
    lay = dataclasses.replace(lay, pulse=dataclasses.replace(lay.pulse, every_n_rows=1))
    img, gt = render_page(mv, 500.0, lay, RenderSpec(header=False, px_per_mm=PPM))
    ink = img.max(axis=2) < 130
    base = sorted({int(round(t.baseline_px)) for t in gt.traces})
    for r, y in enumerate(base):
        if rows is None or r in rows:
            ink[y - 1:y + 2, int((21 - line_mm) * PPM):int(21 * PPM)] = True
    pulses = [_pulse(21, y) for y in base]
    return ink, gt, pulses, [(p.x_left - 20, p.top - 20, p.x_right + 20, p.bottom + 20) for p in pulses], base


def _start(ink, gt, pulses, boxes, base, layout):
    """x0 in mm from the true start, and how many pulses were taken, step by step as the pipeline goes."""
    st = long_stroke_mask(ink, PPM, min_height_mm=2.0, bridge_mm=1.0, exclude_boxes=boxes)
    pieces = long_stroke_mask(ink, PPM, 4.0, 0.0, bridge_mm=1.0, min_piece_mm=1.0, exclude_boxes=boxes)
    before = pulses_before_rows(pulses, st, base, PPM)
    st, pieces = without_feet(st, before, PPM), without_feet(pieces, before, PPM)
    x0 = frame_page(get_layout(layout), base, st, PPM, [p.x_right for p in before], pieces).x0
    return (x0 - gt.traces[0].x0_px) / PPM, len(before)


@pytest.mark.parametrize("layout", ["6x2", "12x1", "3x4", "3x4+rhythm", "3x4+3rhythm"])
@pytest.mark.parametrize("line_mm", [0, 6, 12, 16])
def test_a_line_printed_before_the_pulses_does_not_move_the_start(synth_mv, layout, line_mm):
    """The pulses with 10 mm of ink to their left were "waves", and the next beat's edge began the page (09216, 12627);
    on 12x1 it began at the pulse's foot, 3 mm early (04009)."""
    ink, gt, pulses, boxes, base = _lined(synth_mv, layout, line_mm)
    off, taken = _start(ink, gt, pulses, boxes, base, layout)
    assert abs(off) < 0.6 and taken == len(base)


def test_a_wave_after_a_flat_stretch_is_not_a_pulse(synth_mv):
    """Flat to its left like a printed line, but alone in its row."""
    t = np.arange(len(synth_mv["I"])) / 500.0
    ink, gt = _page({k: np.where(t < 2.4, 0.0, v) if k == "III" else v for k, v in synth_mv.items()}, "6x2")
    base = sorted({t.baseline_px for t in gt.traces})
    wave = _pulse(60, base[2], 2.0, 3.4)
    ink[:, :int(15.5 * PPM)] = False
    for real in (_real(gt), []):
        frame, before = _frame(ink, gt, [*real, wave])
        assert wave not in before and frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)


@pytest.mark.parametrize(("flat", "sizes"), [(False, [3.4] * 6), (True, [3.4, 5.0, 7.0, 9.0, 11.0, 13.0])])
def test_a_beat_in_every_row_is_not_the_pulses(synth_mv, flat, sizes):
    """No pulse was found, only waves, one above another: equal ones after a curve, or unequal ones after a flat line."""
    t = np.arange(len(synth_mv["I"])) / 500.0
    ink, gt = _page({k: np.where(t < 2.4, 0.0, v) if flat else v for k, v in synth_mv.items()}, "6x2")
    base = sorted({t.baseline_px for t in gt.traces})
    ink[:, :int(15.5 * PPM)] = False
    frame, before = _frame(ink, gt, [_pulse(60, y, 2.0, h) for y, h in zip(base, sizes, strict=True)])
    assert before == [] and frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)


@pytest.mark.parametrize(("rows", "x_mm", "wide", "real"), [
    ((0, 3), (10, 10), 5.0, True), ((2,), (10,), 5.0, False), ((0, 3), (10, 18), 5.0, False),
    ((0, 3), (10, 10), 2.9, False), ((0, 2, 3), (10, 10, 10), 2.9, True)])
def test_a_line_before_the_pulses_of_two_rows_only(synth_mv, rows, x_mm, wide, real):
    """A pulse in every third row, 9 mm of line and more before each: the same pulse at the same place in two rows is the
    machine's; one alone, two at different places, or two beats of a thick line (14467: 2-2.9 mm wide) are not."""
    ink, gt = _page(synth_mv, "6x2")
    base = sorted({int(t.baseline_px) for t in gt.traces})
    mask = np.zeros((ink.shape[0], 60 * int(PPM)), bool)
    for y in base:
        mask[y - 1:y + 2] = True
    pulses = [_pulse(20 + x, base[r], wide) for r, x in zip(rows, x_mm, strict=True)]
    assert pulses_before_rows(pulses, mask, base, PPM) == (pulses if real else [])


def test_a_trace_that_goes_on_from_the_pulse_is_not_cut():
    mask = np.zeros((60, 400), bool)
    mask[29:32, 50:350] = True
    p = _pulse(10, 30)
    assert without_feet(mask, [p], PPM) is mask
    gone = mask.copy()
    gone[:, 165:200] = False                                  # the foot ends 1.5 mm after the pulse
    cut = without_feet(gone, [p], PPM)
    assert not cut[:, 151:200].any() and (cut[:, :151] == gone[:, :151]).all() and (cut[:, 200:] == gone[:, 200:]).all()
    apart = gone.copy()
    apart[:, :151] = False                                    # the pulse itself is not in the mask: nothing of it is
    assert without_feet(apart, [p], PPM) is apart


def _off_line(mv, leads, mm, seconds=2.0):
    """The leads begin ``mm`` off their line and come back to it in ``seconds``."""
    t = np.arange(len(mv["I"])) / 500.0
    return {k: v + (mm / 10.0 * np.exp(-t / seconds) if k in leads else 0.0) for k, v in mv.items()}


def test_rows_that_begin_off_their_line_do_not_start_late(synth_mv):
    """01157: five rows of six begin 3-9 mm off the line; two late ones agreed with each other, 8 mm late."""
    ink, gt = _page(_off_line(synth_mv, ("I", "II", "III", "aVR", "aVL", "aVF"), 7.0), "6x2")
    frame, _ = _frame(ink, gt, _real(gt))
    assert frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)


def test_the_same_page_without_pulses(synth_mv):
    """No pulses found: the short pieces are not asked, the rows' whole height is."""
    ink, gt = _page(_off_line(synth_mv, ("I", "II", "III", "aVR", "aVL", "aVF"), 7.0), "6x2")
    ink[:, :int(15.5 * PPM)] = False
    frame, _ = _frame(ink, gt, [])
    assert frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)


def _broken(ink, x0_mm, x1_mm, on=0.8, off=0.35):
    """The mask lost a noisy trace between x0 and x1 but for pieces ``on`` cm long."""
    out = ink.copy()
    for k, a in enumerate(np.arange(x0_mm, x1_mm, (on + off) * 10)):
        out[:, int((a + on * 10) * PPM):int((a + (on + off) * 10) * PPM)] = False
    return out


def test_a_first_column_in_short_pieces_is_not_skipped(synth_mv):
    """19841: no long stroke in the first column, so the page began with its second, 125 mm late."""
    ink, gt = _page(synth_mv, "6x2")
    frame, _ = _frame(_broken(ink, 16, 141), gt, _real(gt))
    assert frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)


def test_without_the_pulses_short_pieces_do_not_move_the_start(synth_mv):
    """A piece at the left edge could be anything: the pulses are what says a trace follows."""
    ink, gt = _page(synth_mv, "6x2")
    ink[:, :int(15.5 * PPM)] = False
    for y in sorted({t.baseline_px for t in gt.traces}):
        ink[int(y):int(y) + 3, 20:80] = True
    frame, _ = _frame(ink, gt, [])
    assert frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)


def test_one_row_of_short_pieces_is_not_enough(synth_mv):
    ink, gt = _page(synth_mv, "6x2")
    base = sorted({t.baseline_px for t in gt.traces})
    ink[:, int(15.2 * PPM):int(30 * PPM)] = False
    ink[int(base[2]):int(base[2]) + 3, int(17 * PPM):int(23 * PPM)] = True
    frame, _ = _frame(ink, gt, _real(gt))
    assert frame.x0 == pytest.approx(30 * PPM, abs=0.6 * PPM)


def test_a_page_with_a_pulse_like_wave_is_read_in_time(synth_mv):
    """The whole scan: a flat-topped 3.4-mm wave in aVL and III 1.6 s into the page, found as a pulse."""
    t = np.arange(len(synth_mv["I"])) / 500.0
    bump = 0.34 * ((t > 1.6) & (t < 1.7))
    mv = {k: np.where((t > 1.45) & (t < 1.85), 0.0, v) + bump if k in ("III", "aVL") else v for k, v in synth_mv.items()}
    png, _ = _png(mv, "6x2")
    dbg = ScanDebug()
    res = scan(png, debug=dbg)
    assert any(p.x_left > 40 * PPM for p in dbg.pulses), "the wave must be found as a pulse for this test to say anything"
    assert res.layout.name == "6x2"
    assert dbg.frame.x0 == pytest.approx(16 * PPM, abs=0.6 * PPM)


@pytest.mark.parametrize(("layout", "every", "line_mm", "ppm"), [("6x2", 1, 16, 10), ("6x2", 3, 16, 10), ("12x1", 3, 12, 8)])
def test_a_page_with_lines_before_its_pulses_is_read_in_time(synth_mv, layout, every, line_mm, ppm):
    """The whole scan, a line before every row; pulses in every row or in every third one (09472). On 12x1 pages the pulse's
    foot, left among the short pieces, was the start: 3 mm early."""
    lay = get_layout(layout)
    lay = dataclasses.replace(lay, margin_mm=20.0, pulse=dataclasses.replace(lay.pulse, every_n_rows=every))
    img, gt = render_page(synth_mv, 500.0, lay, RenderSpec(header=False, px_per_mm=float(ppm)))
    for y in {int(round(t.baseline_px)) for t in gt.traces}:
        img[y - 1:y + 2, (20 - line_mm) * ppm:20 * ppm + 5] = 25
    dbg = ScanDebug()
    res = scan(cv2.imencode(".png", img)[1].tobytes(), debug=dbg)
    assert len(dbg.pulses) >= len(lay.rows) // every and (res.layout.name, res.layout.confidence) == (layout, 0.9)
    assert dbg.frame.x0 / PPM == pytest.approx(gt.traces[0].x0_px / ppm, abs=0.6)      # a flattened page has PPM px per mm


def test_an_undecided_page_carries_its_own_warning(synth_mv, monkeypatch):
    """The whole scan: the site gives no conclusion on LAYOUT_TWO_WAYS (tests/test_layout_open_d423.py)."""
    monkeypatch.setattr("ecgscan.pipeline.which_six", lambda *a: S.SixRows(None, None, 0.9, 0.9))
    res = scan(_png(synth_mv, "6x2")[0])
    assert {"LAYOUT_UNCERTAIN", "LAYOUT_TWO_WAYS"} <= set(res.warnings) and res.status == "needs_confirmation"
    assert res.layout.confidence == 0.4


def test_a_sheet_of_six_limb_leads_is_refused(synth_mv):
    """The whole scan: no layout of ours; the doctor who says 6x2 is still believed."""
    sheet = dataclasses.replace(get_layout("6x2"), rows=tuple((m,) for m in LEADS[:6]), panel_s=10.0)
    png, _ = _png(synth_mv, sheet)
    res = scan(png)
    assert res.status == "rejected" and res.reject_reasons == ["LAYOUT_UNKNOWN", "LIMB_LEADS_ONLY"]
    assert "LAYOUT_TWO_WAYS" not in res.warnings
    assert scan(png, hints=ScanHints(layout="6x2")).layout.name == "6x2"


def test_a_page_of_twelve_leads_that_cannot_be_framed_is_not_called_six_limb_leads(synth_mv, monkeypatch):
    """Six rows of a 6x2 page and no frame: an unknown layout, which the other readers may still read."""
    monkeypatch.setattr("ecgscan.pipeline.frame_page", lambda *a, **k: None)
    res = scan(_png(synth_mv, "6x2")[0])
    assert res.status == "rejected" and res.reject_reasons == ["LAYOUT_UNKNOWN"]
