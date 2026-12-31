"""FastAPI service tests (TZ §14)."""

import os

import pytest
from fastapi.testclient import TestClient

from cardiolens.api.app import app

client = TestClient(app, headers={"X-API-Key": "test-key"})
_SAMPLES = os.path.join(os.path.dirname(__file__), "..", "data", "samples")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    # D167: the owner sees whether the learnable layer's model is on this server.
    assert r.json()["ml"]["model"] in ("loaded", "absent") and "path" in r.json()["ml"]


def test_json_never_carries_nan():
    """D165: a 6x2 screen photo gave sokolow_lyon_uv = NaN and /api/analyze a 500."""
    from cardiolens.outputs.json_out import finite

    assert finite({"a": float("nan"), "b": [1.0, float("inf"), {"c": -float("inf")}], "d": 2}) == \
        {"a": None, "b": [1.0, None, {"c": None}], "d": 2}


def test_cases_listed():
    r = client.get("/api/cases")
    assert r.status_code == 200
    assert {"normal", "hyperk", "stemi"} <= set(r.json()["cases"])


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200 and "CardioVision" in r.text


def test_analyze_synthetic_hyperk_mode_b_escalates():
    r = client.post("/api/analyze", data={"case": "hyperk", "mode": "B"})
    assert r.status_code == 200
    d = r.json()
    assert d["mode"] == "escalate"
    assert d["escalation_reason"]
    assert any(a["code"] == "peaked_t_waves" for a in d["critical_alerts"])
    assert d["conclusion_ru"] and d["conclusion_uz"]
    assert "analysis_id" in d


def test_analyze_stemi_critical():
    r = client.post("/api/analyze", data={"case": "stemi", "mode": "A"})
    d = r.json()
    assert d["mode"] == "A"
    assert any(a["code"] == "st_elevation" for a in d["critical_alerts"])


def test_analyze_requires_input():
    r = client.post("/api/analyze", data={"mode": "A"})
    assert r.status_code == 400


def test_analyze_csv_upload_and_artifacts():
    with open(os.path.join(_SAMPLES, "sample_ecg.csv"), "rb") as f:
        r = client.post(
            "/api/analyze",
            data={"mode": "A", "sampling_rate_hz": "500", "unit": "uv"},
            files={"files": ("sample_ecg.csv", f, "text/csv")},
        )
    assert r.status_code == 200
    d = r.json()
    assert d["measurements"]["heart_rate_bpm"] == pytest.approx(75, abs=4)
    aid = d["analysis_id"]
    # All downstream artifacts are retrievable.
    assert client.get(f"/api/analysis/{aid}/report.pdf").status_code == 200
    assert client.get(f"/api/analysis/{aid}/waveform.svg").status_code == 200
    assert client.get(f"/api/analysis/{aid}/graph.png").status_code == 200
    assert client.get(f"/api/analysis/{aid}/conclusion?lang=uz").status_code == 200


def test_csv_upload_without_rate_rejected():
    with open(os.path.join(_SAMPLES, "sample_ecg.csv"), "rb") as f:
        r = client.post("/api/analyze", data={"mode": "A"},
                        files={"files": ("x.csv", f, "text/csv")})
    assert r.status_code == 400


def test_missing_analysis_404():
    assert client.get("/api/analysis/deadbeef/report.pdf").status_code == 404


def test_feedback_and_calibration_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("CARDIOLENS_FEEDBACK_PATH", str(tmp_path / "fb.jsonl"))
    r = client.post("/api/analyze", data={"case": "stemi", "mode": "A"})
    aid = r.json()["analysis_id"]
    fb = {
        "analysis_id": aid,
        "reviewer": "dr. Y",
        "findings": [
            {"code": "st_elevation", "verdict": "confirmed", "confidence": 0.8},
            {"code": "short_qt", "verdict": "rejected", "confidence": 0.7},
        ],
        "overall_agreement": True,
    }
    rf = client.post(f"/api/analysis/{aid}/feedback", json=fb)
    assert rf.status_code == 200 and rf.json()["status"] == "recorded"
    # Calibration endpoint runs (too few samples -> stays identity).
    rc = client.post("/api/calibration/fit")
    assert rc.status_code == 200
    assert "temperature" in rc.json() and "ece_before" in rc.json()


# --- photos on the web page (D155) and the analysis thread (D156) ---------------------------

def _page_png(tmp_path, px_per_mm=10):
    from cardiolens.layer1_ingestion import generate_synthetic_ecg
    from cardiolens.layer1_ingestion.digitize import render_ecg_page

    png = tmp_path / "page.png"
    render_ecg_page(generate_synthetic_ecg(heart_rate_bpm=72, seed=5), png,
                    px_per_mm=px_per_mm, calibration_pulse=True)
    return png


def _large_coarse_png(tmp_path, px_per_mm=6, pad=400):
    """A camera-sized photo (long side > 2000 px) whose grid is still under 8 px/mm: this is
    what the scanner keeps refusing (LOW_RESOLUTION); a small copy is read coarse (D170)."""
    import cv2

    png = _page_png(tmp_path, px_per_mm=px_per_mm)
    img = cv2.imread(str(png))
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    out = tmp_path / "big.png"
    cv2.imwrite(str(out), big)
    return out


def test_photo_upload_is_read_like_the_bot_does(tmp_path):
    with open(_page_png(tmp_path), "rb") as f:
        r = client.post("/api/analyze", data={"mode": "A"},
                        files={"files": ("page.png", f, "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["measurements"]["heart_rate_bpm"] == pytest.approx(72, abs=4)
    assert d["conclusion_ru"]
    # D163: what was read, drawn over the page — for the doctor's eye, the bot and the PDF.
    assert d["overlay_available"] is True
    ov = client.get(f"/api/analysis/{d['analysis_id']}/overlay.jpg")
    assert ov.status_code == 200 and ov.headers["content-type"] == "image/jpeg"
    assert ov.content[:3] == b"\xff\xd8\xff"
    pdf = client.get(f"/api/analysis/{d['analysis_id']}/report.pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"


def test_a_synthetic_case_has_no_overlay_and_the_overlay_never_reaches_json():
    from cardiolens.contracts.signal import Provenance

    r = client.post("/api/analyze", data={"case": "normal", "mode": "A"})
    d = r.json()
    assert d["overlay_available"] is False
    assert client.get(f"/api/analysis/{d['analysis_id']}/overlay.jpg").status_code == 404
    assert "overlay_jpeg" not in Provenance(overlay_jpeg=b"\xff").model_dump()


def test_photo_without_an_ecg_is_refused_in_words(tmp_path):
    import cv2
    import numpy as np

    wall = tmp_path / "wall.jpg"
    cv2.imwrite(str(wall), np.full((900, 1200, 3), 230, np.uint8))
    with open(wall, "rb") as f:
        r = client.post("/api/analyze", data={"mode": "A"},
                        files={"files": ("wall.jpg", f, "image/jpeg")})
    assert r.status_code == 400
    assert any("а" <= ch <= "я" for ch in r.json()["detail"].lower()), r.text


def test_photo_and_signal_file_cannot_be_mixed(tmp_path):
    png = _page_png(tmp_path)
    with open(png, "rb") as f, open(os.path.join(_SAMPLES, "sample_ecg.csv"), "rb") as g:
        r = client.post("/api/analyze", data={"mode": "A", "sampling_rate_hz": "500"},
                        files=[("files", ("page.png", f, "image/png")),
                               ("files", ("sample_ecg.csv", g, "text/csv"))])
    assert r.status_code == 400 and "mixed" in r.json()["detail"]


def test_health_answers_while_an_analysis_runs(monkeypatch):
    import threading
    import time

    from cardiolens.api import service as svc

    real = svc.run_and_store

    def slow(*a, **k):
        time.sleep(1.5)
        return real(*a, **k)

    monkeypatch.setattr(svc, "run_and_store", slow)
    done = {}
    t = threading.Thread(target=lambda: done.setdefault(
        "r", client.post("/api/analyze", data={"case": "normal", "mode": "A"})))
    t.start()
    time.sleep(0.4)
    t0 = time.monotonic()
    h = client.get("/health")
    dt = time.monotonic() - t0
    t.join()
    assert h.status_code == 200 and dt < 1.0, dt
    assert done["r"].status_code == 200


# --- HEIC and PDF photos (D158) ---------------------------------------------------------------

def test_heic_and_pdf_photos_are_read(tmp_path):
    import pillow_heif
    import pymupdf
    from PIL import Image

    png = _page_png(tmp_path)
    pillow_heif.register_heif_opener()
    heic = tmp_path / "page.heic"
    Image.open(png).save(heic, quality=92)
    pdf = tmp_path / "page.pdf"
    with pymupdf.open() as doc:
        w, h = Image.open(png).size
        page = doc.new_page(width=w * 72 / 254, height=h * 72 / 254)   # 10 px/mm -> true size
        page.insert_image(page.rect, filename=str(png))
        doc.save(pdf)
    for name, mime in (("page.heic", "image/heic"), ("page.pdf", "application/pdf")):
        with open(tmp_path / name, "rb") as f:
            r = client.post("/api/analyze", data={"mode": "A"}, files={"files": (name, f, mime)})
        assert r.status_code == 200, (name, r.text)
        assert r.json()["measurements"]["heart_rate_bpm"] == pytest.approx(72, abs=4), name


# --- a messenger-sized photo is refused with the web page's wording (D159) --------------------

def test_small_photo_refusal_speaks_of_the_gallery_not_telegram(tmp_path):
    with open(_large_coarse_png(tmp_path), "rb") as f:
        r = client.post("/api/analyze", data={"mode": "A"},
                        files={"files": ("page.png", f, "image/png")})
    assert r.status_code == 400, r.text
    detail = r.json()["detail"]
    assert "файлом" not in detail and "оригинал" in detail, detail


def test_messenger_sized_photo_is_read_enlarged(tmp_path):
    """D219 (was D170 coarse mode): a small copy (4 px/mm, ~1000 px) is enlarged x2 and read in full,
    with the photo_low_resolution descriptor (intervals, ST, voltage approximate); never a refusal."""
    with open(_page_png(tmp_path, px_per_mm=4), "rb") as f:
        r = client.post("/api/analyze", data={"mode": "A"},
                        files={"files": ("page.png", f, "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert "photo_low_resolution" in {f["code"] for f in d["findings"]}
    assert d["measurements"]["heart_rate_bpm"] == pytest.approx(72, abs=5)


# --- D175: the web camera's live frame check -------------------------------------------------

def test_capture_check_says_closer_on_a_small_frame_and_reads_the_capture_scale(tmp_path):
    import cv2

    page = cv2.imread(str(_page_png(tmp_path, px_per_mm=4)))
    _ok, buf = cv2.imencode(".jpg", page)
    small = client.post("/api/capture/check", data={"capture_width": str(page.shape[1])},
                        files={"frame": ("f.jpg", buf.tobytes(), "image/jpeg")})
    assert small.status_code == 200, small.text
    d = small.json()
    # D177: the page already fills the frame, so "come closer" would cut it: parts instead.
    assert d["ok"] is False and {"closer", "parts"} & {h["code"] for h in d["hints"]}
    assert all(h["ru"] for h in d["hints"]) and d["frame"] == [page.shape[1], page.shape[0]]
    # D200: the Uzbek hint beside the Russian one, in Latin script.
    import re

    assert all(h.get("uz") and not re.search("[А-Яа-яЁё]", h["uz"]) for h in d["hints"]) and "ready_uz" in d
    # The same frame, but the camera's photo is 3x wider: the grid is fine there.
    big = client.post("/api/capture/check", data={"capture_width": str(3 * page.shape[1])},
                      files={"frame": ("f.jpg", buf.tobytes(), "image/jpeg")}).json()
    assert big["px_per_mm"] and big["px_per_mm"] > d["px_per_mm"] * 2.5
    assert "closer" not in {h["code"] for h in big["hints"]}


def test_capture_check_sees_the_capture_board_and_refuses_garbage():
    import cv2

    from ecgscan.board.render import render_board
    from ecgscan.board.spec import load_boards

    board = render_board(load_boards(["a4"])[0], px_per_mm=4)
    if board.ndim == 2:
        board = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
    buf = cv2.imencode(".jpg", board)[1].tobytes()
    d = client.post("/api/capture/check", files={"frame": ("b.jpg", buf, "image/jpeg")}).json()
    assert d["board"] is True
    bad = client.post("/api/capture/check", files={"frame": ("x.jpg", b"not an image", "image/jpeg")})
    assert bad.status_code == 400


# --- D177: the camera tells a screen, a sheet and a strip apart, and a big sheet goes in parts ---

def _frame(img):
    import cv2

    return {"frame": ("f.jpg", cv2.imencode(".jpg", img)[1].tobytes(), "image/jpeg")}


def test_capture_check_tells_a_device_screen_from_paper(tmp_path):
    import cv2

    from cardiolens.layer1_ingestion import generate_synthetic_ecg
    from cardiolens.layer1_ingestion.screen import CHEST_6, render_device_screen

    scr = cv2.imread(str(render_device_screen(generate_synthetic_ecg(heart_rate_bpm=72, seed=5),
                                              tmp_path / "s.png", leads=CHEST_6)))
    d = client.post("/api/capture/check", files=_frame(scr)).json()
    assert d["mode"] == "screen" and "closer" not in {h["code"] for h in d["hints"]}
    page = cv2.imread(str(_page_png(tmp_path, px_per_mm=10)))
    p = client.post("/api/capture/check", data={"capture_width": str(page.shape[1])}, files=_frame(page)).json()
    assert p["mode"] in ("sheet", "strip", "paper")


def test_capture_check_sizes_a_sheet_and_sends_a_big_one_to_parts(tmp_path):
    import cv2

    page = cv2.imread(str(_page_png(tmp_path, px_per_mm=10)))
    h, w = page.shape[:2]
    pad = cv2.copyMakeBorder(page, h // 6, h // 6, w // 6, w // 6, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    small = cv2.resize(pad, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    d = client.post("/api/capture/check", data={"capture_width": str(small.shape[1] * 2)}, files=_frame(small)).json()
    if d["sheet_mm"]:                                   # the whole page in view: its size in mm
        assert abs(d["sheet_mm"][0] - w / 10) < 0.15 * w / 10
    # Only the middle of a page at a coarse scale: it fills the frame and runs off it.
    mid = page[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    coarse = cv2.resize(mid, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA)
    c = client.post("/api/capture/check", data={"capture_width": str(coarse.shape[1])}, files=_frame(coarse)).json()
    assert c["suggest_parts"] is True and "parts" in {x["code"] for x in c["hints"]}


def test_capture_check_measures_paper_on_the_board_and_names_a_board_that_fits():
    """D177: on the owner's a4 board a 148-mm strip read as 161 x 77 mm from the preview grid;
    the board's markers measure it. Since SD-077 tinted paper is read up to the markers, so a
    235 x 148 strip fits the a4 board; a 280-mm sheet does not, and the advice names a3x2."""
    import cv2
    import numpy as np

    from ecgscan.board.render import render_board
    from ecgscan.board.spec import load_boards

    ppm = 4.0
    a4 = load_boards(["a4"])[0]

    def board_with_paper(x_mm, y_mm, w_mm, h_mm):
        img = cv2.cvtColor(render_board(a4, ppm), cv2.COLOR_GRAY2BGR)
        x0, y0 = int(x_mm * ppm), int(y_mm * ppm)
        x1, y1 = x0 + int(w_mm * ppm), y0 + int(h_mm * ppm)
        img[y0:y1, x0:x1] = (200, 205, 250)
        for x in range(x0, x1, int(5 * ppm)):
            img[y0:y1, x] = (120, 120, 230)
        big = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(60, 60, 60))
        return client.post("/api/capture/check", files=_frame(big)).json()

    d = board_with_paper(31, 31, 235, 148)                    # the owner's strip, 2 mm past the frame
    assert d["board_name"] == "a4" and d["sheet_mm"] is not None
    assert abs(d["sheet_mm"][0] - 235) <= 4 and abs(d["sheet_mm"][1] - 148) <= 4
    assert "board_small" not in {h["code"] for h in d["hints"]}
    assert np.isclose(d["px_per_mm"], ppm, rtol=0.1)
    w = board_with_paper(9, 30, 280, 150)                     # covers the middle markers, 6 left in view
    advice = [h["ru"] for h in w["hints"] if h["code"] == "board_small"]
    assert w["board_name"] == "a4" and advice and "A3x2" in advice[0]


# --- D179: the paper speed and gain printed on the strip, given by the user ---------------------

def test_paper_speed_given_by_the_user_reaches_the_scanner(tmp_path):
    """A page read at 25 mm/s: HR 72. The same page said to be 50 mm/s: the time axis halves
    and the rate doubles (the owner's CardioTouch strip read 61 for ~120)."""
    def hr(**form):
        with open(_page_png(tmp_path), "rb") as f:
            r = client.post("/api/analyze", data={"mode": "A", **form}, files={"files": ("page.png", f, "image/png")})
        assert r.status_code == 200, r.text
        return r.json()["measurements"]["heart_rate_bpm"]

    base = hr()
    fast = hr(paper_speed_mm_s="50")
    assert base == pytest.approx(72, abs=5) and fast == pytest.approx(2 * base, rel=0.08)
    bad = client.post("/api/analyze", data={"mode": "A", "paper_speed_mm_s": "33"},
                      files={"files": ("page.png", _page_png(tmp_path).read_bytes(), "image/png")})
    assert bad.status_code == 400 and "33" in bad.json()["detail"]


# --- D180: a phone photo stored on its side (EXIF); the camera says to turn the phone ------------

def test_exif_turned_jpeg_is_read_upright(tmp_path):
    """A landscape page stored as a portrait JPEG with EXIF Orientation 6 (the phone held
    sideways): the portrait check used the stored size and refused it with "turn the photo"."""
    import io

    from PIL import Image

    img = Image.open(_page_png(tmp_path)).convert("RGB").rotate(90, expand=True)   # stored on its side
    exif = Image.Exif()
    exif[0x0112] = 6                                                                 # display: turn 90° CW
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95, exif=exif)
    r = client.post("/api/analyze", data={"mode": "A"}, files={"files": ("phone.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200, r.text
    assert r.json()["measurements"]["heart_rate_bpm"] == pytest.approx(72, abs=6)


def test_capture_check_says_turn_the_phone_for_a_page_on_end(tmp_path):
    import cv2

    page = cv2.imread(str(_page_png(tmp_path, px_per_mm=10)))
    upright = cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
    pad = cv2.copyMakeBorder(upright, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    d = client.post("/api/capture/check", data={"capture_width": str(pad.shape[1])}, files=_frame(pad)).json()
    assert "turn" in {h["code"] for h in d["hints"]}, d["hints"]
    flat = cv2.copyMakeBorder(page, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    e = client.post("/api/capture/check", data={"capture_width": str(flat.shape[1])}, files=_frame(flat)).json()
    assert "turn" not in {h["code"] for h in e["hints"]}


def test_assumed_paper_speed_is_said_and_a_given_one_is_not(tmp_path):
    """D180: a photo whose speed was not read from the strip says 25 mm/s was assumed; with
    the user's speed it does not."""
    def note(**form):
        r = client.post("/api/analyze", data={"mode": "A", **form},
                        files={"files": ("page.png", _page_png(tmp_path).read_bytes(), "image/png")})
        assert r.status_code == 200, r.text
        return r.json().get("speed_note_ru")

    assumed = note()
    assert assumed is None or "25 мм/с" in assumed
    assert note(paper_speed_mm_s="25") is None


# --- D344: how far from the sheet, the sheet's outline, where to move the phone -------------------------------------

def test_capture_check_says_how_much_closer_only_when_the_scale_is_sure_d344(tmp_path, monkeypatch):
    import cv2

    from ecgscan import capture_qc as cq
    page = cv2.imread(str(_page_png(tmp_path, px_per_mm=4)))
    page = cv2.copyMakeBorder(page, 60, 60, 80, 80, cv2.BORDER_CONSTANT, value=(60, 50, 40))   # the sheet on a desk, whole
    buf = cv2.imencode(".jpg", page)[1].tobytes()
    real = cq.check_frame

    def with_strength(strength):
        def fake(*a, **k):
            qc = real(*a, **k)
            qc.period_strength = strength
            return qc
        return fake
    # a clearly repeating grid at 4 px/mm, the parts mode off: the number and the percentage are said
    monkeypatch.setattr(cq, "check_frame", with_strength(0.4))
    d = client.post("/api/capture/check", data={"capture_width": str(page.shape[1]), "parts": "true"},
                    files={"frame": ("f.jpg", buf, "image/jpeg")}).json()
    dist = d["distance"]
    assert dist["sure"] and dist["need"] == 8.0 and 40 <= dist["closer_pct"] <= 60 and "ближе" in dist["ru"].lower()
    assert "%" in dist["uz"] and d["ok"] is False and "sheet_whole" in d
    assert "closer" not in {h["code"] for h in d["hints"]}           # review: no «Приблизьтесь» beside the numbered line
    # a weak grid: no number, no auto-capture, a plain advice
    monkeypatch.setattr(cq, "check_frame", with_strength(0.05))
    d = client.post("/api/capture/check", data={"capture_width": str(page.shape[1]), "parts": "true"},
                    files={"frame": ("f.jpg", buf, "image/jpeg")}).json()
    assert d["distance"]["sure"] is False and d["distance"]["px_per_mm"] is None and d["ok"] is False
    assert "нечётко" in d["distance"]["ru"]
    # the same frame 3x wider on the photo: the distance is good
    monkeypatch.setattr(cq, "check_frame", with_strength(0.4))
    d = client.post("/api/capture/check", data={"capture_width": str(3 * page.shape[1]), "parts": "true"},
                    files={"frame": ("f.jpg", buf, "image/jpeg")}).json()
    assert d["distance"]["closer_pct"] == 0 and "хорошее" in d["distance"]["ru"]


def test_the_sheet_outline_only_when_whole_and_frame_advice_d344():
    from pathlib import Path

    page = (Path(__file__).resolve().parents[1] / "src" / "cardiolens" / "api" / "static" / "index.html").read_text()
    assert "d.corners && d.sheet_whole !== false" in page
    src = (Path(__file__).resolve().parents[1] / "src" / "cardiolens" / "api" / "app.py").read_text()
    assert 'f"qc.frame_{qc.frame_advice}"' in src


def test_the_grid_overlay_is_returned_only_when_one_sure_grid_fits_the_frame_d344(tmp_path):
    """D344 part 2: the server's grid (SD-143) for the page to draw — on a flat sheet it matches the true 5-mm grid;
    under a strong perspective it is not given and the phone is asked to be held parallel."""
    import cv2
    import numpy as np

    page = cv2.imread(str(_page_png(tmp_path, px_per_mm=6)))
    flat = cv2.copyMakeBorder(page, 60, 60, 80, 80, cv2.BORDER_CONSTANT, value=(60, 50, 40))
    d = client.post("/api/capture/check", data={"capture_width": str(flat.shape[1]), "parts": "true"},
                    files={"frame": ("f.jpg", cv2.imencode(".jpg", flat)[1].tobytes(), "image/jpeg")}).json()
    if d["grid"] is not None:                                        # a sure grid: its period is the true 5 mm
        assert abs(d["grid"]["period_px"] - 30) < 1.5 and d["grid"]["agree"] >= 0.9
        # the page's grid starts at the sheet's corner (80, 60) on a 6-px/mm grid: phase within 0.1 of a step
        for got, edge in zip(d["grid"]["phase_px"], (80, 60)):
            off = (got - edge) % d["grid"]["period_px"]
            assert min(off, d["grid"]["period_px"] - off) <= 0.1 * d["grid"]["period_px"] + 1
    else:                                                            # unsure on this synthetic page: nothing drawn
        assert "parallel" not in {h["code"] for h in d["hints"]} or d["ok"] is False
    h, w = flat.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0.18 * w, 0], [0.82 * w, 0], [w, h], [0, h]])              # a strong tilt of the phone
    tilted = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (w, h))
    t = client.post("/api/capture/check", data={"capture_width": str(w), "parts": "true"},
                    files={"frame": ("t.jpg", cv2.imencode(".jpg", tilted)[1].tobytes(), "image/jpeg")}).json()
    assert t["grid"] is None
    assert "grid" in t and "grid" in d


def test_a_flat_good_frame_keeps_its_auto_capture_with_the_grid_overlay_d344():
    """Review of D344 part 2: the scanner's flat grey-grid fixture was ok before and must stay ok (no «parallel»)."""
    from pathlib import Path

    f = Path(__file__).resolve().parent / "scanner" / "fixtures" / "capture_qc" / "grey_grid.jpg"
    d = client.post("/api/capture/check", files={"frame": ("g.jpg", f.read_bytes(), "image/jpeg")}).json()
    assert "parallel" not in {h["code"] for h in d["hints"]}


# --- D355: the chest leads' own gain from the bot's button (SD-154) reaches the scanner ------------

def test_chest_gain_given_by_the_bot_reaches_the_scanner(tmp_path, monkeypatch):
    import cardiolens.telegram.analyze as an

    seen = []

    def fake(scan, path, hints):
        seen.append(hints.gain_chest_mm_mv)
        raise ValueError("stop here")

    monkeypatch.setattr(an, "scan_keeping_overlay", fake)

    def post(**form):
        with open(_page_png(tmp_path), "rb") as f:
            return client.post("/api/analyze", data={"mode": "A", **form}, files={"files": ("page.png", f, "image/png")})

    seen.clear()
    post(gain_chest_mm_mv="5")
    assert seen and set(seen) == {5.0}
    seen.clear()
    post()
    assert seen and set(seen) == {None}
    seen.clear()
    bad = post(gain_chest_mm_mv="20")
    assert bad.status_code == 400 and "20" in bad.json()["detail"] and not seen


def test_analyze_says_the_scale_and_its_source_d404(tmp_path):
    """D404: a photo's response names the speed and gain it was read at and where each came from."""
    def scale(**form):
        r = client.post("/api/analyze", data={"mode": "A", **form},
                        files={"files": ("page.png", _page_png(tmp_path).read_bytes(), "image/png")})
        assert r.status_code == 200, r.text
        return r.json()["scale"]

    s = scale()
    assert s["photo"] is True
    assert s["speed_source"] in (None, "header_ocr", "calibration_pulse", "format_registry")
    g = scale(paper_speed_mm_s="50", gain_mm_mv="20")
    assert (g["paper_speed_mm_s"], g["speed_source"]) == (50.0, "user")
    assert (g["gain_mm_mv"], g["gain_source"]) == (20.0, "user")
