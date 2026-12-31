"""SD-207: twelve rows on a dotted grid: the 5-mm scale, pulses whose top the mask lost, blotted units, a short record."""

import dataclasses

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from ecgscan.calibration.header_ocr import parse_settings
from ecgscan.calibration.pulse import find_pulses, find_topless_pulses
from ecgscan.contract.models import WARNING_CODES
from ecgscan.geometry.grid import estimate_major_grid


def _dotted(ppm: float, w_mm: int = 280, h_mm: int = 200) -> np.ndarray:
    from ecgscan.bench.render import PAPER_BGR, _draw_grid

    img = np.empty((int(h_mm * ppm), int(w_mm * ppm), 3), np.uint8)
    img[:] = PAPER_BGR
    _draw_grid(img, ppm, "dark_red", 0.0, "dotted")
    return img


@pytest.mark.parametrize("ppm", [8.6, 12.0])
def test_a_dotted_grid_is_read_by_its_5_mm_lines(ppm):
    g = estimate_major_grid(_dotted(ppm))
    assert g is not None and abs(g.px_per_mm_x / ppm - 1) < 0.01 and abs(g.px_per_mm_y / ppm - 1) < 0.01


def test_no_major_grid_on_plain_paper_or_noise():
    rng = np.random.default_rng(1)
    assert estimate_major_grid(np.full((1500, 2200, 3), 240, np.uint8)) is None
    assert estimate_major_grid(rng.integers(0, 255, (1500, 2200, 3), dtype=np.uint8)) is None


def _legs(rows: int, *, top: bool = True):
    """Pulses 10 x 3 mm at 10 px/mm whose legs are in the mask and whose flat top is only on the page."""
    gray, mask = np.full((200 * rows + 200, 600), 210, np.uint8), np.zeros((200 * rows + 200, 600), bool)
    for r in range(rows):
        y = 100 + 200 * r
        for x in (100, 130):
            gray[y:y + 100, x - 1:x + 2] = 60
            mask[y:y + 100, x - 1:x + 2] = True
        if top:
            gray[y - 1:y + 2, 100:131] = 70
    return mask, gray


def test_pulses_without_a_top_in_the_mask_count_only_in_a_column():
    mask, gray = _legs(4)
    assert find_pulses(mask, 10.0, gray=gray) == []
    got = find_topless_pulses(mask, gray, 10.0)
    assert len(got) == 4 and all(abs(p.height_mm - 10) < 0.5 and abs(p.width_mm - 3) < 0.5 for p in got)
    assert find_topless_pulses(*_legs(2), 10.0) == []                # two are not a column
    assert find_topless_pulses(*_legs(4, top=False), 10.0) == []     # two legs without a line between them are no pulse


def test_a_blotted_unit_is_a_speed_only_when_nothing_else_is():
    assert parse_settings(["50ma/c", "10B", "50H"])[0] == [50.0]
    assert parse_settings(["25 mm/s", "50ma/c"])[0] == [25.0]
    for t in ("50 Hz", "50H2", "150ma/c", "50 уд/мин", "20 ma", "712805203"):
        assert parse_settings([t])[0] == []


def test_the_new_warning_has_its_texts():
    from ecgscan.i18n import strings

    assert "GRID_FROM_MAJOR" in WARNING_CODES
    assert all(strings(lang)["warning.GRID_FROM_MAJOR"].strip() for lang in ("ru", "uz"))


def test_a_short_50_mm_s_record_on_twelve_rows_is_read_at_its_own_length():
    from ecgscan.bench.cases import _source, bench_config
    from ecgscan.bench.render import RenderSpec, render_page
    from ecgscan.layout import get_layout
    from ecgscan.pipeline import scan

    base = get_layout("12x1")
    lay = dataclasses.replace(base, panel_s=4.5, row_pitch_mm=16.0, pulse=dataclasses.replace(base.pulse, every_n_rows=1))
    src = _source(bench_config(), "clean", np.random.default_rng(5), 5, 0)
    page, _ = render_page(src.leads_mv, src.fs, lay, RenderSpec(px_per_mm=10.0, speed_mm_s=50, grid="dark_red", grid_style="dotted"))
    r = scan(cv2.imencode(".png", page)[1].tobytes())
    assert r.status != "rejected" and r.layout.name == "12x1" and r.calibration.paper_speed_mm_s == 50
    assert all(4.0 <= t.duration_s <= 5.0 for t in r.leads.values())


def test_the_slow_drift_of_the_paper_can_be_left_out_of_the_limb_check_and_a_swap_cannot(synth_mv):
    from ecgscan.contract.models import Trace
    from ecgscan.pipeline import pipeline_config
    from ecgscan.validate import limb_consistency

    bend = 0.3 * np.sin(np.linspace(0, 2.5, 5000))
    names = ("I", "II", "III", "aVR", "aVL", "aVF")
    traces = [(n, Trace.from_array(synth_mv[n][:5000] + (bend if n == "aVR" else 0), start_s=0.0, fs=500.0, quality=1.0)) for n in names]
    plain, second = limb_consistency(traces, 500.0).score, limb_consistency(traces, 500.0, drift_s=1.0).score
    assert plain < 0.7 < second
    swapped = [({"I": "II", "II": "I"}.get(n, n), t) for n, t in traces]
    assert limb_consistency(swapped, 500.0, drift_s=1.0).score < 0.7
    assert pipeline_config()["validate"]["limb_drift_s"] is None          # measured and not adopted (SD-207)
