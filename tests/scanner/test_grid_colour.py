"""SD-180: a coloured trace is taken out of the chroma channel before the grid is searched; black traces and plain grids are not touched."""

import numpy as np
import pytest

from ecgscan.bench.render import RenderSpec, render_page
from ecgscan.geometry import grid as G
from ecgscan.layout import get_layout

cv2 = pytest.importorskip("cv2")
PPM = 10.0


def page(synth_mv, grid="red", trace=None):
    """A rendered sheet through a JPEG at 4:2:0 (a phone's), the way colour bleeds."""
    img, _ = render_page(synth_mv, 500.0, get_layout("3x4+rhythm"),
                         RenderSpec(px_per_mm=PPM, grid=grid, trace_bgr=trace, header=False, labels=False))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def lines_of(img):
    return G._channels(G._sampled(img, 1))


@pytest.mark.parametrize("trace", [(150, 50, 20), (40, 110, 30), (30, 30, 190)], ids=["blue", "green", "red"])
def test_the_grid_is_found_under_a_coloured_trace(synth_mv, trace):
    est = G.estimate_grid(page(synth_mv, "red", trace), mask_trace=True)
    assert est.px_per_mm == pytest.approx(PPM, rel=0.03) and est.confidence >= 0.5


@pytest.mark.parametrize("grid", ["red", "pink", "orange", "green", "dark_red", "brown"])
def test_plain_grids_and_a_black_trace_are_left_exactly_as_they_were(synth_mv, grid):
    img = page(synth_mv, grid)
    lines = lines_of(img)
    before = lines["chroma"].copy()
    assert G.mask_coloured_trace(lines) is False
    assert np.array_equal(lines["chroma"], before)


def test_a_coloured_trace_is_masked_once_and_nothing_coloured_and_dark_is_left(synth_mv):
    lines = lines_of(page(synth_mv, "red", (150, 50, 20)))
    assert G.mask_coloured_trace(lines) is True
    assert G.mask_coloured_trace(lines) is False                    # its saturated dark pixels are gone


def test_a_clean_scans_saturated_five_mm_lines_are_not_a_trace(synth_mv):
    """The major lines of a clean orange / red grid have 2x the chroma of the minor ones, but they are light."""
    for grid in ("orange", "red"):
        img, _ = render_page(synth_mv, 500.0, get_layout("3x4+rhythm"),
                             RenderSpec(px_per_mm=PPM, grid=grid, header=False, labels=False))     # no JPEG, no photo
        assert G.mask_coloured_trace(lines_of(img)) is False


def test_a_grey_page_is_not_masked(synth_mv):
    gray = cv2.cvtColor(cv2.cvtColor(page(synth_mv, "black"), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    lines = lines_of(gray)
    assert G.mask_coloured_trace(lines) is False                    # no chroma at all: no tail


def test_a_big_dark_coloured_area_is_not_a_trace_and_the_setting_is_off_by_default(synth_mv):
    """SD-181: a desk-sized dark coloured area (and a stroke too small to be a trace) leave the chroma alone."""
    img = page(synth_mv, "red")
    img[: img.shape[0] // 3] = (30, 60, 150)                         # a dark brown-red third of the frame
    assert G.mask_coloured_trace(lines_of(img)) is False
    tiny = page(synth_mv, "red")
    tiny[10:14, 10:400] = (150, 50, 20)                              # a few coloured pixels: under the share floor
    assert G.mask_coloured_trace(lines_of(tiny)) is False
    assert G._mask_enabled() is False                                # the setting waits for the control
