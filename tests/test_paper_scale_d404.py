"""D404: the speed and gain a photo was read at, and their source, for the confirm-before-result question."""
from types import SimpleNamespace

from cardiolens.paper_scale import scale_info


def _prov(*notes, digitized=True):
    return SimpleNamespace(digitized=digitized, notes=list(notes))


def test_read_from_the_strip_and_the_pulse():
    p = _prov("calibration: speed=50 (header_ocr) gain=10 (calibration_pulse) px/mm=9.1 conf=0.8")
    s = scale_info(p, None, None)
    assert (s["paper_speed_mm_s"], s["speed_source"]) == (50.0, "header_ocr")
    assert (s["gain_mm_mv"], s["gain_source"]) == (10.0, "calibration_pulse")
    assert s["photo"] is True


def test_not_found_is_none_not_the_default():
    s = scale_info(_prov("calibration: speed=None (None) gain=None (None) px/mm=9.1 conf=0.0"), None, None)
    assert s["paper_speed_mm_s"] is None and s["speed_source"] is None
    assert s["gain_mm_mv"] is None and s["gain_source"] is None
    s = scale_info(_prov("readers: paper"), None, None)       # the CardioLens readers' path: no scanner note
    assert s["paper_speed_mm_s"] is None and s["gain_mm_mv"] is None


def test_the_users_values_win():
    p = _prov("calibration: speed=25 (header_ocr) gain=10 (calibration_pulse) px/mm=9.1 conf=0.8")
    s = scale_info(p, 50, 20, 10)
    assert (s["paper_speed_mm_s"], s["speed_source"]) == (50.0, "user")
    assert (s["gain_mm_mv"], s["gain_source"]) == (20.0, "user")
    assert s["gain_chest_mm_mv"] == 10.0


def test_a_signal_file_is_not_a_photo():
    s = scale_info(_prov(digitized=False), None, None)
    assert s["photo"] is False and s["paper_speed_mm_s"] is None


def test_the_site_holds_a_photos_result_behind_the_question():
    """The page renders a photo's result only through the scale question (checked in a browser by hand, D404)."""
    src = (__import__("pathlib").Path(__file__).parents[1] / "src/cardiolens/api/static/index.html").read_text()
    assert 'id="scalebox"' in src
    assert "if (needsScale(d)) askScale(d);" in src
