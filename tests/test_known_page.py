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
from ecgscan.bench import render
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


def _label(im: np.ndarray, x0: int, y: int) -> list[int]:
    """The box of the printed name of the lead whose row starts at (x0, y) of a page drawn at 8 px/mm."""
    ys, xs = np.nonzero(kp._ink(im[y - 60:y - 20, x0 + 9:x0 + 80]) > 0.45)
    return [int(v) for v in (x0 + 9 + xs.min(), y - 60 + ys.min(), x0 + 10 + xs.max(), y - 59 + ys.max())]


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("build_page", Path(__file__).parents[1] / "tools" / "known_page" / "build.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


@pytest.fixture(scope="module")
def page(tool, tmp_path_factory):
    d, files = tmp_path_factory.mktemp("page"), []
    for i, (rate, name) in enumerate([(52, "ANNA"), (61, "BORISOV 77"), (74, "VERA K"), (83, "GLEB 9912"), (97, "DINA"),
                                      (68, "EGOR 5"), (110, "ZOYA LONG NAME")]):
        im, gt, personal = _sheet(rate, name, 8.0)
        files.append(d / f"{i}.png")
        cv2.imwrite(str(files[-1]), im)
    cv2.imwrite(str(d / "drawn.png"), tool.build(files, [personal], 8.0))
    windows = [dict(lead=t.lead, y=round(t.baseline_px), x0=round(t.x0_px), x1=round(t.x0_px + len(t.samples_mv) / gt.fs * 200),
                    t0=float(t.start_s)) for t in sorted(gt.traces, key=lambda t: t.kind != "panel")]
    empty = cv2.imread(str(d / "drawn.png"))
    for w in windows:
        w["label"] = _label(empty, w["x0"], w["y"])
    (d / "drawn.yaml").write_text(yaml.safe_dump(dict(
        id="drawn", px_per_mm=8.0, speed_mm_s=25, gain_mm_mv=10, windows=windows, personal=[list(personal)],
        settings=[[64, 95, 106, 124], [224, 95, 266, 124]])))
    return kp.load_page(d / "drawn.yaml")


def _photo(rate, name="PHOTO P", cover=None, **kw):
    im, _, _ = _sheet(rate, name, 10.0, **kw)
    if cover:
        cover(im)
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


def test_a_name_written_outside_its_box_is_not_on_the_overlay(page):
    def write(im):
        cv2.putText(im, "IVANOV I I", (1300, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (25,) * 3, 4, cv2.LINE_AA)
        cv2.putText(im, "IVANOV I I", (700, im.shape[0] - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (25,) * 3, 4, cv2.LINE_AA)

    rec = kp.read_known_page(_photo(72, cover=write), (page,))
    im = cv2.imdecode(np.frombuffer(rec.provenance.overlay_jpeg, np.uint8), cv2.IMREAD_COLOR)
    top, bottom = min(w["label"][1] for w in page.windows), max(w["y"] for w in page.windows)
    assert im[:top - 60].min() > 240 and im[bottom + 80:].min() > 240


@pytest.mark.parametrize("kw", [dict(speed_mm_s=50.0), dict(gain_mm_mv=20.0), dict(gain_mm_mv=5.0), dict(layout="6x2+rhythm")])
def test_the_same_recorder_with_another_setting_is_not_this_form(page, kw):
    assert kp.read_known_page(_photo(72, **kw), (page,)) is None


def _printed(monkeypatch, swap):
    """The same recorder prints ``swap(text)`` where it prints ``text``."""
    was = render._text
    monkeypatch.setattr(render, "_text", lambda img, text, *a: was(img, swap(text), *a))


def _why_not(img, page):
    """(likeness of the printed speed and gain, leads named otherwise) of a photo laid on the form."""
    first = kp.match(img, page, kp.photo_features(img))
    placed = kp.locate(img, page, first[0], first[2])
    assert placed.found >= kp.MIN_FOUND * placed.total and placed.laid >= kp.MIN_LAID       # the marks alone would let it in
    return kp.printed_text(kp.trace_ink(kp._lay(img, placed.hom, placed.field, page.image.shape[:2], kp.SCALE), page)[2], page)


def test_its_own_print_is_recognised(photo, page):
    alike, wrong = _why_not(photo, page)
    assert alike > 0.9 and wrong == ()


def test_limbs_and_chest_at_two_gains_are_not_this_form(page, monkeypatch):
    _printed(monkeypatch, lambda t: t.replace("10 mm/mV   ", "10/5mm/mV  "))         # the print after it stays in place
    img = _photo(72)
    assert _why_not(img, page)[0] < kp.MIN_SETTINGS
    assert kp.read_known_page(img, (page,)) is None


@pytest.mark.parametrize("names", [{"V4": "V7", "V5": "V8", "V6": "V9"}, {"V3": "V3R", "V4": "V4R", "V5": "V5R", "V6": "V6R"}])
def test_other_leads_in_their_places_are_not_this_form(page, names, monkeypatch):
    _printed(monkeypatch, lambda t: names.get(t, t))
    img = _photo(72)
    assert set(_why_not(img, page)[1]) & set(names)
    assert kp.read_known_page(img, (page,)) is None


def _gate(rec) -> str:
    return next(f.label_ru for f in run_pipeline(rec, mode="A").findings.findings if f.code == "photo_unreliable")


def test_a_lead_under_a_slip_of_paper_is_not_shown(page):
    w = next(w for w in page.windows if w["lead"] == "V5")
    x, y = int(w["x0"] * 1.25), int(w["y"] * 1.25)

    def slip(im):
        im[y - 90:y + 90, x + 250:x + 400] = 235

    rec = kp.read_known_page(_photo(72, cover=slip), (page,))
    assert rec is not None and any(n.startswith(kp.HIDDEN_NOTE) and "V5" in n for n in rec.provenance.notes)
    assert "видна не полностью: V5" in _gate(rec)


def test_a_strip_of_another_lead_is_not_lead_two(record):
    """The strip is V1 and its label is lost under a wave: the same lead above does not look like it."""
    x = _beats(72)
    fs, start = 500, int(2.5 * FS)
    assert kp.twice_gap(x["II"], x["II"][start:], start, (0.0, 10.0), fs) < 0.1
    assert kp.twice_gap(x["II"], x["V1"][start:], start, (0.0, 10.0), fs) > kp.MAX_TWICE_GAP
    rec = record.model_copy(deep=True)
    rec.provenance.notes.append(kp.TWICE_NOTE)
    res = run_pipeline(rec, mode="A")
    gate = next(f for f in res.findings.findings if f.code == "photo_unreliable")
    assert "ЧСС" not in gate.label_ru                       # the strip itself is in doubt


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


    def fault(**kw):
        (tmp_path / "x.yaml").write_text(yaml.safe_dump({**whole, **kw}))
        with pytest.raises(ValueError) as e:
            kp.load_page(tmp_path / "x.yaml")
        return str(e.value)

    (tmp_path / "x.yaml").write_text(yaml.safe_dump(whole))
    assert kp.load_page(tmp_path / "x.yaml").id == "x"
    assert "speed" in fault(settings=whole["settings"][:1])
    assert "speed" in fault(settings=[[1500, 95, 1540, 124], [1600, 95, 1640, 124]])      # bare paper
    assert "12 leads" in fault(windows=[w for w in whole["windows"] if w["lead"] != "V6"])
    assert "px_per_mm" in fault(px_per_mm=10) and "px_per_mm" in fault(px_per_mm=8.2)
    swap = {"I": "III", "III": "I"}
    assert "label" in fault(windows=[{**w, "lead": swap.get(w["lead"], w["lead"])} for w in whole["windows"]])


def test_the_drawing_to_look_at(page, tool, tmp_path):
    cv2.imwrite(str(tmp_path / "x.png"), page.image)
    (tmp_path / "x.yaml").write_text(yaml.safe_dump(dict(
        id="x", px_per_mm=8, speed_mm_s=25, gain_mm_mv=10, windows=list(page.windows),
        personal=[list(page.personal[0])], settings=[list(b) for b in page.settings])))
    assert cv2.imread(str(tool.check(tmp_path / "x.yaml"))).shape == page.image.shape


def test_every_passport_of_the_repository_loads():
    from cardiolens.config import configs_dir

    kp.pages.cache_clear()
    assert len(kp.pages()) == len(list((configs_dir() / "pages").glob("*.yaml")))


def test_the_report_explains_the_one_colour_it_shows(record, tmp_path):
    pypdf = pytest.importorskip("pypdf")
    from cardiolens.outputs.pdf_report import write_pdf

    out = tmp_path / "r.pdf"
    write_pdf(run_pipeline(record.model_copy(deep=True), mode="A"), str(out))
    text = " ".join(" ".join(p.extract_text() for p in pypdf.PdfReader(str(out)).pages).split())
    assert "Синие линии" in text and "оранжевый" not in text


def test_the_speed_of_a_known_page_counts_as_read(record):
    from cardiolens.paper_scale import paper_speed_assumed

    assert not paper_speed_assumed(record.provenance)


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
