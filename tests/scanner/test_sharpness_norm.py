"""SD-183: sharpness with the frame's scale and light put in: blur in mm is judged the same near and far, a dark frame is not blur."""

import numpy as np
import pytest

from ecgscan.bench.render import RenderSpec, render_page
from ecgscan.capture_qc import check_frame
from ecgscan.layout import get_layout

cv2 = pytest.importorskip("cv2")
PPM = 12.0


@pytest.fixture(scope="module")
def sheet(synth_mv):
    img, _ = render_page(synth_mv, 500.0, get_layout("3x4+rhythm"),
                         RenderSpec(px_per_mm=PPM, grid="red", header=False, labels=False))
    return img


def frame(img, sigma_mm: float, zoom: int = 1, light: float = 1.0):
    """A 1600-px frame of the sheet (or its middle 1/zoom, as a part of a strip shot close), blurred by ``sigma_mm``."""
    b = cv2.GaussianBlur(img, (0, 0), sigma_mm * PPM) if sigma_mm > 0 else img
    h, w = b.shape[:2]
    cw, ch = w // zoom, h // zoom
    b = b[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw]
    k = 1600 / b.shape[1]
    s = cv2.resize(b, (1600, round(b.shape[0] * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    s = np.clip(s.astype(np.float32) * light, 0, 255).astype(np.uint8)
    return check_frame(cv2.cvtColor(s, cv2.COLOR_BGR2RGB), scale_to_capture=1.0)


def test_blur_that_breaks_the_reading_is_named_on_a_whole_sheet_and_a_sharp_frame_is_not(sheet):
    sharp, ok, bad = frame(sheet, 0.07), frame(sheet, 0.17), frame(sheet, 0.25)
    assert "steady" not in sharp.hints and "steady" not in ok.hints
    assert "steady" in bad.hints
    assert bad.sharpness_norm < 80 <= ok.sharpness_norm < sharp.sharpness_norm


def test_a_close_frame_is_judged_by_the_old_absolute_threshold(sheet):
    """Past norm_max_px_per_mm noise bends the normalised measure: no norm there, the old threshold stands."""
    from ecgscan.capture_qc import config

    floor = config()["thresholds"]["min_sharpness"]
    for sigma in (0.07, 0.17, 0.6):
        near = frame(sheet, sigma, zoom=2)
        assert near.sharpness_norm is None
        assert ("steady" in near.hints) == (near.sharpness < floor)       # exactly the old rule
    assert "steady" in frame(sheet, 0.6, zoom=2).hints                  # a gross blur is still caught


def test_a_dark_sharp_frame_is_not_blur(sheet):
    dark = frame(sheet, 0.07, 1, light=0.3)
    assert "light" in dark.hints and "steady" not in dark.hints


def test_without_a_sure_period_the_old_absolute_threshold_stands():
    blank = np.full((800, 1200, 3), 200, np.uint8)
    q = check_frame(blank, scale_to_capture=1.0)
    assert q.sharpness_norm is None and "steady" in q.hints           # a flat frame: sharpness 0 < 15, no scale to judge by
    textured = np.random.default_rng(0).integers(0, 255, (800, 1200, 3), dtype=np.uint8)
    q = check_frame(textured, scale_to_capture=1.0)
    assert q.sharpness_norm is None and "steady" not in q.hints       # noise has no grid: judged by the absolute threshold (sharp)
