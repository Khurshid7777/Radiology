"""M5: frame checks of the camera screen (TZ §6.1, SD-014, SD-046).

The reference frames in ``fixtures/capture_qc`` (1280-px previews of synthetic photos,
JPEG) carry the metrics and hints the checks must give. The Dart implementation in
the app runs the same frames against the same JSON (mobile/ecg_scanner/test).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ecgscan.capture_qc import check_frame, config

cv2 = pytest.importorskip("cv2")
FIX = Path(__file__).parent / "fixtures" / "capture_qc"
CASES = sorted(p.stem for p in FIX.glob("*.json") if p.stem != "config")
# JPEG frames: another decoder (the app's package:image vs libjpeg) shifts pixels by
# ~0.4 grey levels, which moves the sheet share of a tilted frame by up to 0.23 and the
# tilt by 0.35 deg. The hints must still agree; the numbers are checked exactly on the
# lossless frame in exact/ (Dart and Python agree there to the last digit).
TOL = {"px_per_mm": 0.02, "sharpness": 0.10, "brightness": 0.01}
ABS = {"tilt_deg": 0.5, "sheet": 0.25, "glare": 0.005, "shadow": 0.10}
DECIMALS = {"brightness": 3, "glare": 5, "sharpness": 3, "tilt_deg": 3, "period_px": 3, "px_per_mm": 3, "sheet": 4}


def test_fixture_config_is_the_live_config():
    """The Dart tests read the thresholds from fixtures/capture_qc/config.json."""
    assert json.loads((FIX / "config.json").read_text()) == config()


def test_reference_frames_exist():
    assert {"clean_12", "far_6", "glare", "blur_6", "dark", "far_small_on_desk", "rotated_9",
            "grey_grid"} <= set(CASES)


@pytest.mark.parametrize("name", CASES)
def test_reference_frame(name):
    ref = json.loads((FIX / f"{name}.json").read_text())
    rgb = cv2.imread(str(FIX / f"{name}.jpg"))[..., ::-1]
    q = check_frame(rgb, scale_to_capture=ref["scale_to_capture"])
    assert set(q.hints) == set(ref["expected_hints"]), q
    m = ref["metrics"]
    for key, rel in TOL.items():
        assert q.to_dict()[key] == pytest.approx(m[key], rel=rel), key
    for key, tol in ABS.items():
        assert q.to_dict()[key] == pytest.approx(m[key], abs=tol), key


def test_exact_frame():
    ref = json.loads((FIX / "exact" / "parity.json").read_text())
    rgb = cv2.imread(str(FIX / "exact" / "parity.png"))[..., ::-1]
    got = check_frame(rgb, scale_to_capture=ref["scale_to_capture"]).to_dict()
    assert got["hints"] == ref["metrics"]["hints"]
    for key, dec in DECIMALS.items():
        assert got[key] == pytest.approx(ref["metrics"][key], abs=0.6 * 10 ** -dec), key


def test_px_per_mm_scales_to_the_captured_photo():
    rgb = cv2.imread(str(FIX / "clean_12.jpg"))[..., ::-1]
    a = check_frame(rgb, scale_to_capture=1.0).px_per_mm
    b = check_frame(rgb, scale_to_capture=3.0).px_per_mm
    assert b == pytest.approx(3 * a, rel=1e-6)


def test_blank_frame_finds_no_grid():
    import numpy as np

    q = check_frame(np.full((720, 1280, 3), 200, np.uint8))
    assert q.px_per_mm is None and q.tilt_deg is None and q.sheet == 0.0
    assert {"closer", "frame"} <= set(q.hints)


def test_config_endpoint_serves_thresholds_and_hints(monkeypatch):
    from fastapi.testclient import TestClient

    from ecgscan_service.app import app
    from ecgscan_service.router import KEYS_ENV

    monkeypatch.setenv(KEYS_ENV, "app:k1")
    body = TestClient(app).get("/scans/config/capture-qc", headers={"X-API-Key": "k1"}).json()
    assert body["config"] == config()
    assert body["hints"]["ru"]["closer"].startswith("Приблизьтесь")
    assert set(body["hints"]["uz"]) == {"closer", "glare", "steady", "level", "light", "bright", "shadow", "frame", "ready"}


def test_scan_records_the_server_side_frame_check(synth_mv):
    from ecgscan.bench.render import RenderSpec, render_page
    from ecgscan.layout import get_layout
    from ecgscan.pipeline import ScanHints, scan

    img, _ = render_page(synth_mv, 500.0, get_layout("3x4+rhythm"), RenderSpec(px_per_mm=10.0, header=False))
    res = scan(cv2.imencode(".png", img)[1].tobytes(), hints=ScanHints(paper_speed_mm_s=25, gain_mm_mv=10))
    assert res.quality.sharpness > 15 and res.quality.glare_fraction == 0.0


def test_server_path_gives_the_same_light_metrics():
    """grid=False (the server's record of each photo) reduces the bytes first: same numbers."""
    rgb = cv2.imread(str(FIX / "glare.jpg"))[..., ::-1]
    full, light = check_frame(rgb), check_frame(rgb, grid=False)
    assert (light.width, light.height) == (full.width, full.height)
    for key in ("brightness", "glare", "sharpness"):
        assert getattr(light, key) == pytest.approx(getattr(full, key), rel=1e-4, abs=1e-5), key
    assert light.period_px is None and light.tilt_deg is None


def test_frame_advice_rule_table():
    """SD-133: top, bottom, left, right sheet blocks on the frame's outer lines against the edge threshold (the same
    table as mobile/ecg_scanner/test/frame_advice_test.dart)."""
    from ecgscan.capture_qc import frame_advice

    assert frame_advice([0, 0, 0, 0], 3) is None and frame_advice([2, 2, 2, 2], 3) is None
    assert frame_advice([5, 0, 0, 0], 3) == "up" and frame_advice([0, 4, 0, 0], 3) == "down"
    assert frame_advice([0, 0, 2, 9], 3) == "right" and frame_advice([4, 0, 7, 0], 3) == "left"
    assert frame_advice([5, 4, 0, 0], 3) == "farther" and frame_advice([0, 0, 3, 3], 3) == "farther"


def test_a_sheet_leaving_the_frame_says_where_to_move_the_phone():
    """SD-133: the whole sheet gives no advice; cut at an edge, the advice names that side; cut at two opposite edges,
    "farther". The hint list keeps its one "frame" entry (older clients)."""
    from ecgscan.bench.qc_frames import make_frame

    f = make_frame("good", 500)
    rgb, k = f.rgb, f.scale_to_capture
    h, w = rgb.shape[:2]
    q = check_frame(rgb, scale_to_capture=k)
    assert q.hints == [] and q.sheet_whole is True and q.frame_advice is None
    cuts = {"left": rgb[:, int(0.3 * w):], "right": rgb[:, :int(0.7 * w)], "up": rgb[int(0.3 * h):], "down": rgb[:int(0.7 * h)],
            "farther": rgb[:, int(0.3 * w):int(0.7 * w)]}
    for want, part in cuts.items():
        q = check_frame(np.ascontiguousarray(part), scale_to_capture=k)
        assert q.frame_advice == want and q.hints == ["frame"] and q.sheet_whole is False, want
    assert check_frame(np.ascontiguousarray(rgb[int(0.3 * h):int(0.7 * h)]), scale_to_capture=k).frame_advice == "farther"


def test_config_endpoint_serves_the_frame_advice_texts(monkeypatch):
    from fastapi.testclient import TestClient

    from ecgscan_service.app import app
    from ecgscan_service.router import KEYS_ENV

    monkeypatch.setenv(KEYS_ENV, "app:k1")
    body = TestClient(app).get("/scans/config/capture-qc", headers={"X-API-Key": "k1"}).json()
    for lang in ("ru", "uz"):
        assert set(body["frame_advice"][lang]) == {"farther", "up", "down", "left", "right"}
        assert all(body["frame_advice"][lang].values())
    assert body["frame_advice"]["ru"]["left"].startswith("Сдвиньте телефон влево")


def test_a_sheet_standing_on_end_is_told_by_its_corners():
    """SD-138: geometry of the sheet, not of the photo; which way to turn it the check does not say."""
    import cv2

    from ecgscan.capture_qc import sheet_sideways

    assert sheet_sideways(None, 1.15) is None and sheet_sideways([(0, 0), (10, 0), (10, 20), (0, 20)], None) is None
    assert sheet_sideways([(0, 0), (100, 0), (100, 70), (0, 70)], 1.15) is False       # a landscape sheet
    assert sheet_sideways([(0, 0), (70, 0), (70, 100), (0, 100)], 1.15) is True        # the same sheet on end
    assert sheet_sideways([(0, 0), (100, 0), (100, 110), (0, 110)], 1.15) is False     # nearly square: not asked
    assert sheet_sideways([(0, 0), (100, 0), (100, 115), (0, 115)], 1.15) is True
    assert config()["thresholds"]["sideways_ratio"] == 1.15                            # the core's portrait check (D171)
    rgb = cv2.cvtColor(cv2.imread(str(FIX / "clean_12.jpg")), cv2.COLOR_BGR2RGB)
    upright = check_frame(rgb)
    assert upright.sideways is False
    for k in (1, 3):
        turned = check_frame(np.ascontiguousarray(np.rot90(rgb, k)))
        assert turned.sideways is True and turned.px_per_mm is not None, k             # the grid is found either way
        assert "sideways" not in turned.hints                                          # a question, not a hint


def test_period_strength_says_how_clearly_the_grid_repeats():
    """SD-141: autocorrelation at the period over the one at zero; the same number as SD-140's p_over_a0."""
    import importlib.util

    from ecgscan.capture_qc import period_strength

    rgb = cv2.cvtColor(cv2.imread(str(FIX / "clean_12.jpg")), cv2.COLOR_BGR2RGB)
    clean = check_frame(rgb)
    assert clean.period_strength is not None and 0.15 <= clean.period_strength <= 1.0
    assert check_frame(np.full((720, 1280, 3), 200, np.uint8)).period_strength is None
    assert period_strength(np.zeros((1, 50)), 10.0) is None and period_strength(np.ones((1, 50)), None) is None
    spec = importlib.util.spec_from_file_location("period_diag", Path(__file__).parents[2] / "tools" / "scanner" / "period_diag.py")
    pd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pd)
    x = np.arange(1500)
    prof = (np.cos(2 * np.pi * x / 20.0) + 0.6 * np.cos(2 * np.pi * x / 4.0))[None, :]
    a = pd.acorr(prof, 600)
    for period in (20.0, 40.0):
        assert period_strength(prof, period) == pytest.approx(pd.features(a, period)["p_over_a0"], abs=1e-4)


# --- SD-205: one distance advice ------------------------------------------------------------------------------
def _dist(ppm, whole, area=0.5, advice=None, width=4000):
    from ecgscan.capture_qc import config, distance_hint
    return distance_hint(px_per_mm=ppm, sheet_whole=whole, sheet_area=area, frame_advice=advice,
                         captured_width_px=width, cfg=config())


@pytest.mark.parametrize(("ppm", "whole", "area", "advice", "code"), [
    (None, True, 0.5, None, "unknown"), (None, None, 0.0, None, "unknown"),
    (12.0, None, 0.0, None, "no_sheet"),
    (12.0, True, 0.5, None, "ok"), (10.0, True, 0.95, None, "ok"),
    (9.0, True, 0.5, None, "near_limit"), (9.0, True, 0.9, None, "ok"),              # no room to come closer: fine
    (7.0, True, 0.5, None, "closer"), (7.0, True, 0.9, None, "parts"),
    (12.0, False, 0.9, "farther", "farther"), (12.0, False, 0.9, None, "farther"),
    (6.0, False, 0.9, "farther", "farther"),                                         # never "closer" with a sheet leaving the frame
    (12.0, False, 0.6, "left", "frame_left"), (12.0, False, 0.6, "right", "frame_right"),
    (12.0, False, 0.6, "up", "frame_up"), (12.0, False, 0.6, "down", "frame_down"),
])
def test_distance_decision_table(ppm, whole, area, advice, code):
    assert _dist(ppm, whole, area, advice)["code"] == code


def test_distance_never_closer_and_farther_and_every_cell_has_one_text():
    from ecgscan.capture_qc import DISTANCE_CODES
    from ecgscan.i18n import strings
    seen = set()
    for ppm in (None, 3.0, 7.9, 8.0, 9.9, 10.0, 15.0):
        for whole in (None, True, False):
            for area in (0.2, 0.8, 0.81, 0.99):
                for adv in (None, "farther", "left", "right", "up", "down"):
                    c = _dist(ppm, whole, area, adv)["code"]
                    assert c in DISTANCE_CODES
                    seen.add(c)
    assert seen == set(DISTANCE_CODES)
    for lang in ("ru", "uz"):
        for c in DISTANCE_CODES:
            assert strings(lang)[f"qc.dist_{c}"].format(ppm=9.5, good=10, min=8, fit_good_mm=400, fit_min_mm=500)


def test_fit_widths_are_the_photo_width_over_the_scale():
    d = _dist(9.0, True, 0.5, width=4000)
    assert d["fit_good_mm"] == 400 and d["fit_min_mm"] == 500


def test_frame_check_carries_the_distance_and_the_hints_are_unchanged():
    rgb = cv2.imread(str(FIX / f"{CASES[0]}.jpg"))[..., ::-1]
    ref = json.loads((FIX / f"{CASES[0]}.json").read_text())
    q = check_frame(rgb, scale_to_capture=ref["scale_to_capture"])
    assert q.distance is not None and q.distance["code"] in __import__("ecgscan.capture_qc", fromlist=["x"]).DISTANCE_CODES
    assert set(q.hints) == set(ref["expected_hints"])
