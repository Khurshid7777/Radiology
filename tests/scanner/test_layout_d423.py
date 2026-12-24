"""D423: a 3x4 page with three rhythm strips read as 6x2, and the rows of a page starting late."""

from types import SimpleNamespace

import numpy as np
import pytest

from ecgscan.bench.render import RenderSpec, render_page
from ecgscan.layout import detect as D
from ecgscan.layout import get_layout
from ecgscan.layout.detect import detect_layout, rhythm_repeats
from ecgscan.layout.panels import frame_page, pulses_before_rows
from ecgscan.layout.rows import long_stroke_mask
from ecgscan.pipeline import ScanDebug, scan

cv2 = pytest.importorskip("cv2")
PPM = 10.0


_DRAWN: dict = {}


def _page(mv, layout):
    """(ink without the grid, truth) of a drawn page: the layout step alone, no photo in between."""
    key = (layout, *(np.asarray(v).tobytes() for v in mv.values()))
    if key not in _DRAWN:
        img, gt = render_page(mv, 500.0, get_layout(layout), RenderSpec(header=False, px_per_mm=PPM))
        _DRAWN[key] = img.max(axis=2) < 130, gt
    ink, gt = _DRAWN[key]
    return ink.copy(), gt


def _boxes(gt):
    """The box of each row's real pulse, as the pipeline cuts it (2 mm around)."""
    return [(int(7 * PPM), int(y - 12 * PPM), int(16 * PPM), int(y + 2 * PPM)) for y in sorted({t.baseline_px for t in gt.traces})]


def _pulse(x_mm, bottom, w_mm=5.0, h_mm=10.0):
    return SimpleNamespace(x_left=int(x_mm * PPM), x_right=int((x_mm + w_mm) * PPM), top=int(bottom - h_mm * PPM), bottom=int(bottom))


def _deep(mv, leads=("V2", "V3"), factor=6.0):
    """The chest leads' waves reach into the neighbour rows, as on most real pages."""
    return {k: v * factor if k in leads else v for k, v in mv.items()}


def _png(mv, layout, **spec):
    img, gt = render_page(mv, 500.0, get_layout(layout), RenderSpec(header=False, px_per_mm=PPM, **spec))
    return cv2.imencode(".png", img)[1].tobytes(), gt


# --- which layout -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("layout", ["3x4+3rhythm", "6x2"])
@pytest.mark.parametrize("factor", [1.0, 3.0, 5.0])
def test_a_neighbours_deep_wave_does_not_change_the_layout(synth_mv, layout, factor):
    """V3's S wave in the band of the V1 strip below it made the strip look like another lead: 6x2, for sure."""
    ink, gt = _page(_deep(synth_mv, factor=factor), layout)
    g = detect_layout(ink, PPM, stroke_min_height_mm=2.0, stroke_bridge_mm=1.0, exclude_boxes=_boxes(gt))
    assert (g.name, g.uncertain, g.rows) == (layout, False, 6)


def test_a_wave_through_the_whole_strip_is_a_question_not_a_6x2(synth_mv):
    """V2's R through the tiny QRS of V1: one strip lost, two repeat theirs."""
    ink, gt = _page(_deep(synth_mv, factor=6.0), "3x4+3rhythm")
    g = detect_layout(ink, PPM, stroke_min_height_mm=2.0, stroke_bridge_mm=1.0, exclude_boxes=_boxes(gt))
    assert g.repeats_open and g.uncertain


def test_a_three_strip_page_with_deep_waves_is_scanned_as_one(synth_mv):
    png, _ = _png(_deep(synth_mv, factor=4.0), "3x4+3rhythm")
    res = scan(png)
    assert res.layout.name == "3x4+3rhythm" and "LAYOUT_UNCERTAIN" not in res.warnings
    assert res.leads["V1"].start_s == pytest.approx(5.0, abs=0.05)


def _bands(mv, lead, other, foreign=None, dx=0, dy=0):
    """Two bands 27 mm tall with one lead each; ``foreign``: a neighbour's wave drawn into the first."""
    def band(x, shift=(0, 0)):
        im = np.zeros((270, 620), np.uint8)
        pts = np.stack([np.arange(620) + shift[0], 135 + shift[1] - np.interp(np.arange(620) * 2, np.arange(1250), x[:1250]) * 100], 1)
        cv2.polylines(im, [pts.round().astype(np.int32).reshape(-1, 1, 2)], False, 1, 2)
        return im
    a, b = band(mv[lead]), band(mv[other], (dx, dy))
    if foreign:
        a |= np.roll(band(mv[foreign] * 6), -120, axis=0)
    small = lambda m: m[:268].reshape(134, 2, 310, 2).any(axis=(1, 3))
    return small(a), small(b)


def _score(*a):
    return 0.5 * sum(D._shared_ink(*a))


def test_common_ink_is_whole_for_one_lead_whatever_else_is_there(synth_mv):
    same = _score(*_bands(synth_mv, "V1", "V1"), 5.0, 4.0)
    with_neighbour = _score(*_bands(synth_mv, "V1", "V1", foreign="V3"), 5.0, 4.0)
    assert same > 0.99 and with_neighbour >= D.REPEAT_SAME
    assert _score(*_bands(synth_mv, "V1", "V5"), 5.0, 4.0) < D.REPEAT_NONE


@pytest.mark.parametrize(("dx", "dy"), [(35, 0), (-35, 0), (0, 40), (0, -40), (30, 30)])
def test_rows_apart_by_a_few_millimetres_are_still_compared(synth_mv, dx, dy):
    assert _score(*_bands(synth_mv, "II", "II", dx=dx, dy=dy), 5.0, D.REPEAT_SHIFT_MM) >= D.REPEAT_SAME


def test_a_strip_whose_line_is_mistaken_is_still_compared(synth_mv):
    """06572: the trace steps 3 mm down half-way; a scrap of a neighbour's line makes the strip's line the first half's
    level and the cell's the second's."""
    step = {"II": synth_mv["II"] - 0.3 * (np.arange(len(synth_mv["II"])) > 500)}
    a, b = _bands(step, "II", "II")
    a[66:69, 200:260] = True
    lines = [int(np.argmax(m.sum(axis=1))) for m in (a, b)]
    assert abs(lines[0] - lines[1]) >= 2 * 5, "the two lines must differ for this test to say anything"
    assert _score(a, b, 5.0, D.REPEAT_SHIFT_MM) >= D.REPEAT_SAME


def test_a_wave_down_is_not_a_wave_up_moved_by_its_height():
    """02734, a 6x2 page: V1's S lay on V4's R once the rows were moved by 4 mm; the flat line must lie on itself too."""
    def band(sign):
        im = np.zeros((130, 300), bool)
        im[64:67] = True
        for x in range(20, 300, 50):
            im[(66 if sign > 0 else 40):(92 if sign > 0 else 66), x:x + 4] = True
        return im
    assert 0.5 * sum(D._shared_ink(band(1), band(1), 4.0, 4.0)) == 1.0
    assert 0.5 * sum(D._shared_ink(band(1), band(-1), 4.0, 4.0)) < D.REPEAT_NONE


def test_narrow_waves_are_compared_where_they_lie_on_each_other():
    """A few columns off the line: the right shift must not be left out as "too little" while the wrong ones are scored."""
    im = np.zeros((130, 300), bool)
    im[64:67] = True
    for x in range(20, 300, 50):
        im[66:92, x:x + 3] = True
    assert D._shared_ink(im, im, 4.0, 4.0) == (1.0, 1.0)


def test_two_flat_lines_say_nothing(synth_mv):
    flat = {**synth_mv, "I": synth_mv["I"] * 0.0, "II": synth_mv["II"] * 0.0}
    assert D._shared_ink(*_bands(flat, "I", "II"), 5.0, 4.0) is None


def _repeats(monkeypatch, shares, mv, layout="3x4+3rhythm"):
    ink, gt = _page(mv, layout)
    left = list(shares)
    monkeypatch.setattr(D, "_shared_ink", lambda *a: left.pop(0))
    return detect_layout(ink, PPM, stroke_min_height_mm=2.0, stroke_bridge_mm=1.0, exclude_boxes=_boxes(gt))


ALL, LESS, NOT = (1.0, 0.95), (0.96, 0.80), (0.96, 0.76)


@pytest.mark.parametrize(("shares", "name", "sure"), [
    ((ALL, ALL, (0.98, 0.83)), "3x4+3rhythm", True),
    ((ALL, NOT, ALL), "6x2", True),             # one strip that repeats nothing is enough
    ((None, NOT, ALL), "6x2", True),
    ((ALL, LESS, ALL), "6x2", False),           # between the two: the doctor says
    ((ALL, (0.98, 0.5), ALL), "6x2", False),    # the curve is there, a tall wave through it took its strokes
    ((ALL, None, ALL), "6x2", False),           # a strip that shows nothing to compare: all three must repeat
    ((None, None, None), "6x2", False),
])
def test_the_layout_is_sure_only_when_every_strip_says_so(monkeypatch, synth_mv, shares, name, sure):
    g = _repeats(monkeypatch, shares, synth_mv)
    assert (g.name, not g.uncertain, g.repeats_open) == (name, sure, not sure)


def test_rows_that_do_not_fit_are_not_compared(synth_mv):
    ink, gt = _page(synth_mv, "3x4+3rhythm")
    st = long_stroke_mask(ink, PPM, min_height_mm=2.0, bridge_mm=1.0, exclude_boxes=_boxes(gt))
    base = sorted({int(t.baseline_px) for t in gt.traces})
    assert rhythm_repeats(st, base[:5], PPM, get_layout("3x4+3rhythm")) is None
    assert rhythm_repeats(st, base, PPM, get_layout("6x2")) is None
    assert rhythm_repeats(st, base, PPM, get_layout("3x4+3rhythm")) is True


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


def test_an_undecided_page_carries_its_own_warning(synth_mv, monkeypatch):
    """The whole scan: the site gives no conclusion on LAYOUT_TWO_WAYS (tests/test_layout_open_d423.py)."""
    monkeypatch.setattr(D, "rhythm_repeats", lambda *a: None)
    res = scan(_png(synth_mv, "6x2")[0])
    assert {"LAYOUT_UNCERTAIN", "LAYOUT_TWO_WAYS"} <= set(res.warnings) and res.status == "needs_confirmation"
