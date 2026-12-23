"""D420: a photo of a page whose empty form is known. Everything is drawn here: invented beats, an invented form."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from cardiolens.layer1_ingestion import known_page as kp
from cardiolens.pipeline import run_pipeline

pytest.importorskip("ecgscan")
from ecgscan.bench.degrade import DegradeSpec, degrade
from ecgscan.bench.render import RenderSpec, render_page
from ecgscan.layout import get_layout

FS = 500
# P, Q, R, S, T of every lead, mV; III, aVR, aVL, aVF follow from I and II
WAVES = {"I": (.10, -.05, .70, -.10, .20), "II": (.15, -.05, 1.0, -.15, .30), "V1": (.05, 0, .20, -.80, -.05),
         "V2": (.06, 0, .30, -.90, .30), "V3": (.06, 0, .60, -.60, .35), "V4": (.08, -.05, .90, -.40, .35),
         "V5": (.08, -.08, .90, -.20, .30), "V6": (.08, -.08, .80, -.10, .25)}
PHOTO = DegradeSpec(background=.08, perspective=.05, rotation_deg=4, shadow=.35, vignette=.2, noise=4, blur_px=.8, jpeg_quality=85)


def _beats(rate: float, tall: float = 1.0, wide: float = 1.0) -> dict:
    t, out = np.arange(10 * FS) / FS, {}
    for lead, w in WAVES.items():
        x = np.zeros(len(t))
        for r in np.arange(0.2 + rate % 7 / 10, 10, 60 / rate):       # no two sheets start alike
            for a, at, s in zip(w, (-.16, -.025 * wide, 0, .025 * wide, .27), (.02, .008 * wide, .010 * wide, .010 * wide, .045),
                                strict=True):
                x += a * tall * np.exp(-0.5 * ((t - r - at) / s) ** 2)
        out[lead] = x + 0.08 * np.sin(2 * np.pi * (0.13 + rate / 1000) * t + rate + len(out))      # no baseline is flat
    out["III"], out["aVR"] = out["II"] - out["I"], -(out["I"] + out["II"]) / 2
    out["aVL"], out["aVF"] = out["I"] - out["II"] / 2, out["II"] - out["I"] / 2
    return out


def _sheet(rate: float, name: str, ppm: float, layout="3x4+rhythm", **spec):
    im, gt = render_page(_beats(rate, spec.pop("tall", 1.0), spec.pop("wide", 1.0)), FS, get_layout(layout),
                         RenderSpec(px_per_mm=ppm, column_markers=True, **spec))
    x0, y0, x1, _ = gt.header_box_px
    im[int(y0):int(y0 + 7 * ppm), int(x0):int(x1)] = 255
    cv2.putText(im, name, (int(x0), int(y0 + 5 * ppm)), cv2.FONT_HERSHEY_SIMPLEX, .1 * ppm, (25,) * 3, int(.25 * ppm), cv2.LINE_AA)
    return im, gt, (int(x0), int(y0), int(x1), int(y0 + 7 * ppm))


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("build_page", Path(__file__).parents[1] / "tools" / "known_page" / "build.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    d, files = tmp_path_factory.mktemp("page"), []
    for i, (rate, name) in enumerate([(52, "ANNA"), (61, "BORISOV 77"), (74, "VERA K"), (83, "GLEB 9912"), (97, "DINA"),
                                      (68, "EGOR 5"), (110, "ZOYA LONG NAME")]):
        im, gt, personal = _sheet(rate, name, 8.0)
        files.append(d / f"{i}.png")
        cv2.imwrite(str(files[-1]), im)
    cv2.imwrite(str(d / "drawn.png"), tool.build(files, [personal], 8.0))
    windows = [dict(lead=t.lead, y=round(t.baseline_px), x0=round(t.x0_px), x1=round(t.x0_px + len(t.samples_mv) / gt.fs * 200),
                    t0=float(t.start_s)) for t in sorted(gt.traces, key=lambda t: t.kind != "panel")]
    (d / "drawn.yaml").write_text(yaml.safe_dump(dict(
        id="drawn", px_per_mm=8.0, speed_mm_s=25, gain_mm_mv=10, windows=windows, personal=[list(personal)],
        settings=[[64, 95, 106, 124], [224, 95, 266, 124]])))
    return kp.load_page(d / "drawn.yaml")


def _photo(rate, name="PHOTO P", **kw):
    im, _, _ = _sheet(rate, name, 10.0, **kw)
    return degrade(im, PHOTO, seed=3, px_per_mm=10.0)[0]


@pytest.fixture(scope="module")
def photo():
    return _photo(72)


@pytest.fixture(scope="module")
def record(photo, page):
    return kp.read_known_page(photo, (page,))


def test_the_passport_keeps_neither_names_nor_traces(page):
    x0, y0, x1, y1 = page.personal[0]
    assert (page.image[y0:y1, x0:x1] == 255).all()
    for w in page.windows[:12]:                      # between the label and the next column: the bare grid
        band = page.marks[w["y"] - 6:w["y"] + 6, w["x0"] + 80:w["x1"] - 40]
        assert (band > 0).mean() < 0.02, w["lead"]


def test_a_tilted_photo_is_read_by_its_form(record):
    truth = _beats(72)
    assert record is not None and record.provenance.digitized
    assert record.provenance.notes[0] == "known page: drawn"
    fs = record.sampling_rate_hz
    for i, lead in enumerate(record.lead_names):
        a, b = record.provenance.lead_windows[lead]
        got = record.signal[i][int(a * fs) + 20:int(b * fs) - 20] / 1000
        want = np.interp(a + (20 + np.arange(len(got))) / fs, np.arange(10 * FS) / FS, truth[lead])
        assert np.corrcoef(got, want)[0, 1] > 0.93, lead
        assert np.ptp(got) == pytest.approx(np.ptp(want), rel=0.12), lead


def test_its_rate_is_shown(record):
    res = run_pipeline(record.model_copy(deep=True), mode="A")
    assert res.measurements.heart_rate_bpm == pytest.approx(72, abs=1.5)
    assert "photo_unreliable" not in res.findings.codes()


def test_nothing_personal_on_the_overlay(record, page):
    im = cv2.imdecode(np.frombuffer(record.provenance.overlay_jpeg, np.uint8), cv2.IMREAD_COLOR)
    x0, y0, x1, y1 = page.personal[0]
    assert im[y0 + 4:y1 - 4, x0 + 4:x1 - 4].min() > 240


@pytest.mark.parametrize("kw", [dict(speed_mm_s=50.0), dict(gain_mm_mv=20.0), dict(gain_mm_mv=5.0), dict(layout="6x2+rhythm")])
def test_the_same_recorder_with_another_setting_is_not_this_form(page, kw):
    assert kp.read_known_page(_photo(72, **kw), (page,)) is None


def test_a_wrong_digit_alone_is_enough(photo, page, monkeypatch):
    """The marks and the grid agree, one printed digit does not: 20 mm/mV on the same form."""
    im = photo
    first = kp.match(im, page, kp.photo_features(im))
    placed = kp.locate(im, page, first[0], first[2])
    flat = kp._lay(im, placed.hom, placed.field, page.image.shape[:2], kp.SCALE)
    assert kp.settings_likeness(kp.trace_ink(flat, page)[2], page) > 0.9
    x0, y0, x1, y1 = (v * kp.SCALE for v in page.settings[1])
    flat[y0 - 10:y1 + 10, x0 - 6:x1 + 6] = np.median(flat[y0 - 10:y1 + 10, x0 - 6:x1 + 6], axis=(0, 1))
    cv2.putText(flat, "20", (x0, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (25,) * 3, 7, cv2.LINE_AA)
    assert kp.settings_likeness(kp.trace_ink(flat, page)[2], page) < kp.MIN_SETTINGS


def test_waves_that_reach_the_next_row_are_not_shown(page):
    rec = kp.read_known_page(_photo(72, tall=3.2), (page,))
    assert rec is not None and kp.ROWS_CROSS_NOTE in rec.provenance.notes
    res = run_pipeline(rec, mode="A")
    gate = next(f for f in res.findings.findings if f.code == "photo_unreliable")
    assert "соседних рядов" in gate.label_ru


def test_a_passport_must_name_its_boxes(page, tmp_path):
    cv2.imwrite(str(tmp_path / "x.png"), page.image)
    whole = dict(id="x", px_per_mm=8, speed_mm_s=25, gain_mm_mv=10, windows=list(page.windows),
                 personal=[list(page.personal[0])], settings=[list(b) for b in page.settings])
    for key in ("personal", "settings"):
        (tmp_path / "x.yaml").write_text(yaml.safe_dump({k: v for k, v in whole.items() if k != key}))
        with pytest.raises(KeyError):
            kp.load_page(tmp_path / "x.yaml")
    (tmp_path / "x.yaml").write_text(yaml.safe_dump({**whole, "settings": whole["settings"][:1]}))
    with pytest.raises(ValueError, match="speed and gain"):
        kp.load_page(tmp_path / "x.yaml")


def test_the_photo_route_asks_the_form_first(photo, record, page, tmp_path, monkeypatch):
    from cardiolens.feedback.quality import quality_row
    from cardiolens.telegram import analyze

    f = tmp_path / "p.jpg"
    cv2.imwrite(str(f), photo)
    monkeypatch.setattr(kp, "pages", lambda: (page,))
    sig = analyze.digitize_photo(f)
    assert sig.provenance.notes[0] == "known page: drawn"
    assert quality_row(run_pipeline(sig, mode="A"))["route"] == "known_page"
    assert analyze._known_page(f, 50.0, None, None) is None         # the doctor says another speed or gain
    assert analyze._known_page(f, None, 5.0, None) is None
    assert analyze._known_page(f, None, None, 5.0) is None

    monkeypatch.setattr(kp, "read_known_page", lambda *a: 1 / 0)    # its own fault costs no analysis
    assert analyze._known_page(f, None, None, None) is None


def test_no_passport_means_the_old_route_untouched(tmp_path, monkeypatch):
    from cardiolens.telegram import analyze

    monkeypatch.setattr(kp, "pages", lambda: ())
    monkeypatch.setattr(cv2, "imread", lambda *a: pytest.fail("the photo was opened"))
    assert analyze._known_page(tmp_path / "none.jpg", None, None, None) is None
