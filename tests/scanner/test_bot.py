"""M4: the Telegram client's behaviour without Telegram (TZ §6.5, SD-009)."""

import numpy as np
import pytest

from ecgscan_bot.logic import BotConfig, ScanApi, allowed, handle_file, intake, lang_of, verdict

cv2 = pytest.importorskip("cv2")
pytest.importorskip("cryptography")
from fastapi.testclient import TestClient

from ecgscan_service.app import app
from ecgscan_service.router import KEYS_ENV, get_service
from ecgscan_service.service import ScanService, Settings

PNG = cv2.imencode(".png", np.full((40, 60, 3), 255, np.uint8))[1].tobytes()


def _cfg(**over):
    c = dict(api_url="http://test", max_mb=20, poll_interval_s=0.05, poll_timeout_s=10, send_overlay=False,
             public_url="https://clinic.example/", allowed={111}, api_key="bot-key")
    c.update(over)
    return BotConfig(**c)


def test_whitelist_and_language():
    cfg = _cfg()
    assert allowed(cfg, 111) and not allowed(cfg, 222) and not allowed(cfg, None)
    assert lang_of("uz") == "uz" and lang_of("uz-Latn") == "uz" and lang_of("ru") == "ru" and lang_of(None) == "ru"


def test_compressed_photo_is_refused_with_advice():
    # D209: the analyze mode reads Telegram's photo in the coarse mode (D170); the scan mode still asks
    # for the file.
    cfg = _cfg()
    assert intake(cfg, kind="photo", mime=None, size=None, lang="ru") is None
    scan = _cfg(mode="scan")
    assert "файлом" in intake(scan, kind="photo", mime=None, size=None, lang="ru")
    assert "fayl" in intake(scan, kind="photo", mime=None, size=None, lang="uz")
    assert intake(_cfg(mode="scan"), kind="document", mime="application/pdf", size=10, lang="ru").startswith("Нужен файл")
    assert intake(cfg, kind="document", mime="application/pdf", size=10, lang="ru") is None   # analyze mode reads PDF (D158)
    assert "20" in intake(cfg, kind="document", mime="image/jpeg", size=30 * 1024 * 1024, lang="ru")
    assert intake(cfg, kind="document", mime="image/jpeg", size=1000, lang="ru") is None


@pytest.fixture
def api(tmp_path, monkeypatch, result_factory):
    monkeypatch.setenv(KEYS_ENV, "bot:bot-key")
    results = {}

    def fake_scan(data, *, hints, artifacts_dir):
        return results["next"].model_copy(deep=True)

    svc = ScanService(Settings(root=tmp_path / "svc", keep_originals=False, retention_days=30, max_bytes=10**6,
                               mime=("image/png",), workers=1, feedback_path=tmp_path / "fb.jsonl",
                               public_url=None), scan_fn=fake_scan, vault=None)
    app.dependency_overrides[get_service] = lambda: svc
    yield ScanApi(_cfg(), http=TestClient(app)), results, result_factory
    app.dependency_overrides.clear()
    svc.close()


def test_ok_verdict_in_uzbek_with_link(api):
    client, results, make = api
    results["next"] = make(status="ok")
    text, sid = handle_file(_cfg(), client, PNG, "ecg.png", "uz")
    assert text.startswith("Tayyor") and "25 mm/s" in text and "10 mm/mV" in text
    assert f"https://clinic.example/scans/{sid}" in text and "fotosuratidan" in text


def test_rejection_explains_what_to_do(api):
    client, results, make = api
    results["next"] = make(status="rejected", reject_reasons=["GLARE", "LOW_RESOLUTION"], leads={})
    text, _ = handle_file(_cfg(), client, PNG, "ecg.png", "ru")
    assert text.startswith("Снимок не обработан") and "Блик" in text and "файлом" in text
    assert "clinic.example" not in text                  # nothing to open for a rejected photo


def test_needs_confirmation_lists_the_warnings(api):
    client, results, make = api
    results["next"] = make(status="needs_confirmation", warnings=["BEATS_INCONSISTENT"])
    text, _ = handle_file(_cfg(), client, PNG, "ecg.png", "ru")
    assert text.startswith("Нужно подтверждение") and "ЧСС" in text


def test_server_trouble_is_answered_not_raised(api):
    client, _, _ = api
    client.headers = {"X-API-Key": "wrong"}
    text, sid = handle_file(_cfg(), client, PNG, "ecg.png", "ru")
    assert sid is None and "недоступен" in text


def test_verdict_without_public_url_shows_the_id(result_factory):
    body = {"scan_id": "abc", "status": "ok", "result": result_factory(status="ok").model_dump(mode="json"),
            "messages": {"ru": {"status": "Готово", "reasons": [], "warnings": []}}}
    assert "scan_id: abc" in verdict(_cfg(public_url=None), body, "ru")


# --- analyze mode: the CardioVision conclusion and the PDF (D161) ---------------------------

def test_caption_gives_age_and_sex():
    from ecgscan_bot.logic import Patient, parse_caption

    assert parse_caption("54 м") == Patient(age_years=54.0, sex="male")
    assert parse_caption("ж, 7 лет") == Patient(age_years=7.0, sex="female")
    assert parse_caption("erkak 63") == Patient(age_years=63.0, sex="male")
    assert parse_caption("ayol") == Patient(sex="female")
    assert parse_caption("3 мес м") == Patient(age_days=pytest.approx(91.2), sex="male")   # an infant: days
    assert parse_caption("10 kun a") == Patient(age_days=10.0, sex="female")
    assert parse_caption("ЭКГ 2026") == Patient()                      # a year is not an age
    assert parse_caption(None) == Patient() and not Patient(age_years=5).given
    assert Patient(age_years=5, sex="male").given


def _page_png(tmp_path, px_per_mm=10):
    from cardiolens.layer1_ingestion import generate_synthetic_ecg
    from cardiolens.layer1_ingestion.digitize import render_ecg_page

    png = tmp_path / f"page{px_per_mm}.png"
    render_ecg_page(generate_synthetic_ecg(heart_rate_bpm=72, seed=5), png,
                    px_per_mm=px_per_mm, calibration_pulse=True)
    return png.read_bytes()


@pytest.fixture
def analyze_api():
    from cardiolens.api.app import app as cardiolens_app
    from ecgscan_bot.logic import AnalyzeApi

    return AnalyzeApi(_cfg(api_key="test-key", mode="analyze"), http=TestClient(cardiolens_app))


def test_analyze_mode_answers_with_the_conclusion_and_a_pdf(analyze_api, tmp_path):
    from ecgscan_bot.logic import handle_analysis

    page = _page_png(tmp_path)
    text, aid = handle_analysis(_cfg(), analyze_api, [("page.png", page)], "ru", "54 м")
    assert aid and "Не заменяет врача" in text and "Критические" not in text, text
    assert "Возраст и пол не указаны" not in text
    assert analyze_api.pdf(aid)[:4] == b"%PDF"
    assert analyze_api.overlay(aid)[:3] == b"\xff\xd8\xff"      # the traces over the page (D163)
    uz, _ = handle_analysis(_cfg(), analyze_api, [("page.png", page)], "uz", "54 e")
    assert "Shifokor" in uz
    # No caption: the analysis still runs, the reply says the norms were an adult's.
    bare, aid2 = handle_analysis(_cfg(), analyze_api, [("page.png", page)], "ru", None)
    assert aid2 and "Возраст и пол не указаны" in bare


def test_analyze_mode_takes_an_album_as_one_record(analyze_api, tmp_path):
    from ecgscan_bot.logic import handle_analysis

    page = _page_png(tmp_path)
    text, aid = handle_analysis(_cfg(), analyze_api, [("a.png", page), ("b.png", page)], "ru", "40 ж")
    assert aid and "Не заменяет врача" in text, text


def test_analyze_mode_refusal_keeps_the_telegram_wording(analyze_api, tmp_path):
    # D170: a camera-sized photo with a coarse grid is still refused (a small copy is read coarse).
    import cv2

    from ecgscan_bot.logic import handle_analysis

    page = cv2.imdecode(np.frombuffer(_page_png(tmp_path, px_per_mm=6), np.uint8), cv2.IMREAD_COLOR)
    big = cv2.copyMakeBorder(page, 400, 400, 400, 400, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    data = cv2.imencode(".png", big)[1].tobytes()
    text, aid = handle_analysis(_cfg(), analyze_api, [("page.png", data)], "ru")
    assert aid is None and "файлом" in text and "галере" not in text, text
    small, aid2 = handle_analysis(_cfg(), analyze_api, [("page.png", _page_png(tmp_path, px_per_mm=4))], "ru", "54 м")
    assert aid2 and "сжат" in small.lower(), small


# --- paper speed and gain from the doctor (SD-080) ---------------------------------------

def test_caption_gives_speed_and_gain_and_they_are_not_the_age():
    from ecgscan_bot.logic import PaperScale, Patient, parse_caption, parse_scale

    assert parse_scale("54 м 50 мм/с 20 мм/мВ") == PaperScale(50.0, 20.0)
    assert parse_caption("54 м 50 мм/с 20 мм/мВ") == Patient(age_years=54.0, sex="male")
    assert parse_caption("50 мм/с 20 мм/мВ ж 7") == Patient(age_years=7.0, sex="female")
    assert parse_scale("25mm/s 10 mm/mV") == PaperScale(25.0, 10.0)
    assert parse_scale("12,5 мм/сек") == PaperScale(12.5, None)
    assert parse_scale("54 м") == PaperScale() and parse_scale(None) == PaperScale()
    assert parse_scale("30 мм/с 15 мм/мВ") == PaperScale()                # not a standard value
    assert parse_scale("50 мм") == PaperScale()                           # a number needs its unit


def test_buttons_mark_the_choice_and_apply_it():
    from ecgscan_bot.logic import PaperScale, apply_choice, scale_buttons

    speed_row, gain_row, _ = scale_buttons(PaperScale(50.0, None))     # the third row: SD-154, chest leads
    assert [c for _, c in speed_row] == ["s=", "s=25", "s=50"] and speed_row[2][0].startswith("✓")
    assert gain_row[0][0].startswith("✓") and [c for _, c in gain_row] == ["g=", "g=10", "g=20"]
    s = apply_choice(PaperScale(), "s=50")
    assert s == PaperScale(50.0, None)
    assert apply_choice(s, "g=20") == PaperScale(50.0, 20.0)
    assert apply_choice(PaperScale(50.0, 20.0), "s=") == PaperScale(None, 20.0)
    assert apply_choice(s, "s=33") == s and apply_choice(s, "x=1") == s       # nothing else is taken
    assert all(len(f"re:{'a' * 12}:{c}") <= 64 for row in scale_buttons(PaperScale()) for _, c in row)
    assert scale_buttons(PaperScale(), "uz")[0][2][0] == "50 mm/s"


def test_the_scale_reaches_the_api_and_the_reply_says_so(tmp_path):
    from ecgscan_bot.logic import PaperScale, handle_analysis

    class Fake:
        def __init__(self, body):
            self.body, self.calls = body, []

        def analyze(self, files, *, patient, scale):
            self.calls.append(scale)
            return self.body

    body = {"conclusion_ru": "Заключение.", "conclusion_uz": "Xulosa.", "analysis_id": "a1", "speed_note_ru": "принята 25"}
    api = Fake(body)
    text, _ = handle_analysis(_cfg(), api, [("p.png", b"x")], "ru", "54 м 50 мм/с")
    assert api.calls == [PaperScale(50.0, None)] and "скорость 50 мм/с" in text and "принята 25" not in text
    text, _ = handle_analysis(_cfg(), api, [("p.png", b"x")], "ru", "54 м")
    assert api.calls[-1] == PaperScale() and "принята 25 мм/с" in text and "«50 мм/с»" in text
    text, _ = handle_analysis(_cfg(), api, [("p.png", b"x")], "uz", "54 e", PaperScale(25.0, 20.0))
    assert api.calls[-1] == PaperScale(25.0, 20.0) and "kuchaytirish 20 mm/mV" in text      # a button wins


def test_a_given_speed_changes_the_analysis(analyze_api, tmp_path):
    """A 25 mm/s page declared 50 mm/s (a doctor's button) doubles the heart rate the
    CardioLens readers see: the value reaches /api/analyze."""
    from ecgscan_bot.logic import AnalyzeApi, PaperScale, Patient

    page = _page_png(tmp_path)
    assert isinstance(analyze_api, AnalyzeApi)
    hr = [analyze_api.analyze([("p.png", page)], patient=Patient(54.0, None, "male"), scale=s)["measurements"]["heart_rate_bpm"]
          for s in (PaperScale(25.0, 10.0), PaperScale(50.0, 10.0))]
    assert hr[1] == pytest.approx(2 * hr[0], rel=0.1), hr


def test_the_chest_leads_own_gain_by_caption_and_button():
    """SD-154: "10/5 мм/мВ" in a caption, a third row of buttons, the form field to the analysis."""
    from ecgscan.i18n import t
    from ecgscan_bot.logic import (
        PaperScale,
        apply_choice,
        parse_caption,
        parse_scale,
        scale_buttons,
        scale_line,
    )

    assert parse_scale("54 м 10/5 мм/мВ") == PaperScale(None, 10.0, 5.0)
    assert parse_scale("25 mm/s 20/10 mm/mV") == PaperScale(25.0, 20.0, 10.0)
    assert parse_scale("10/4 мм/мВ").gain_chest_mm_mv is None and parse_scale("5/10 мм/мВ").gain_chest_mm_mv is None
    assert parse_scale("10 мм/мВ") == PaperScale(None, 10.0, None)
    assert parse_caption("54 м 10/5 мм/мВ").age_years == 54                # the fraction is no age
    rows = scale_buttons(PaperScale(None, 10.0, 5.0))
    assert [c for _, c in rows[2]] == ["c=", "c=5", "c=10"] and rows[2][1][0].startswith("✓")
    assert scale_buttons(PaperScale())[2][0][0].startswith("✓ ")
    assert apply_choice(PaperScale(25.0, 10.0), "c=5") == PaperScale(25.0, 10.0, 5.0)
    assert apply_choice(PaperScale(25.0, 10.0, 5.0), "c=") == PaperScale(25.0, 10.0, None)
    assert apply_choice(PaperScale(), "c=20") == PaperScale()             # not a chest gain of the contract
    assert t("bot.scale_chest", "ru", gain="5") in scale_line({}, PaperScale(None, 10.0, 5.0), "ru")


def test_the_chest_gain_goes_to_the_analysis_as_a_form_field():
    import contextlib

    from ecgscan_bot.logic import AnalyzeApi, BotConfig, PaperScale

    sent = {}

    class Http:
        def post(self, path, files=None, data=None, headers=None):
            sent.update(data or {})

            class R:
                status_code = 400
                text = "{}"

                def json(self):
                    return {"detail": "x"}
            return R()

    api = AnalyzeApi(BotConfig(api_url="http://x", max_mb=25, poll_interval_s=1, poll_timeout_s=1, send_overlay=False,
                               public_url=None), http=Http())
    with contextlib.suppress(Exception):                                  # the answer is a refusal; the form is what counts
        api.analyze([("ecg.jpg", b"\xff\xd8\xff")], scale=PaperScale(25.0, 10.0, 5.0))
    assert sent.get("gain_chest_mm_mv") == "5" and sent.get("gain_mm_mv") == "10"
    sent.clear()
    with contextlib.suppress(Exception):                                  # the answer is a refusal; the form is what counts
        api.analyze([("ecg.jpg", b"\xff\xd8\xff")], scale=PaperScale(25.0, 10.0))
    assert "gain_chest_mm_mv" not in sent


def test_the_capture_path_and_a_rerun_go_to_the_analysis_as_derived_fields():
    """SD-173: the form carries ``capture`` (JSON, known keys only, a re-run inside it); without it the form is as before."""
    import contextlib
    import json

    from ecgscan_bot.logic import AnalyzeApi, BotConfig, PaperScale, miniapp_capture, recalc_of

    sent = {}

    class Http:
        def post(self, path, files=None, data=None, headers=None):
            sent.clear()
            sent.update(data or {})

            class R:
                status_code = 400
                text = "{}"

                def json(self):
                    return {"detail": "x"}
            return R()

    api = AnalyzeApi(BotConfig(api_url="http://x", max_mb=25, poll_interval_s=1, poll_timeout_s=1, send_overlay=False,
                               public_url=None), http=Http())
    with contextlib.suppress(Exception):
        api.analyze([("ecg.jpg", b"\xff\xd8\xff")], capture={"via": "miniapp_live", "parts": 2, "file": "a.jpg"},
                    recalc={"changed": "gain", "from": 10, "to": 5})
    assert json.loads(sent["capture"]) == {"via": "miniapp_live", "parts": 2,
                                           "recalc": {"changed": "gain", "from": 10.0, "to": 5.0}}
    assert "recalc" not in sent                                          # the core's schema: inside capture (D369)
    with contextlib.suppress(Exception):
        api.analyze([("ecg.jpg", b"\xff\xd8\xff")], capture={"via": "fax"})
    assert "capture" not in sent and "recalc" not in sent
    assert miniapp_capture({"via": ["live", "live"], "turned": True}, 2) == {"via": "miniapp_live", "parts": 2, "turned": True}
    assert miniapp_capture({"via": ["live", "gallery"]}, 2)["via"] == "miniapp_mixed"
    assert miniapp_capture({"via": ["-"]}, 1)["via"] == "miniapp" and miniapp_capture(None, 1)["via"] == "miniapp"
    assert recalc_of(PaperScale(25.0, 10.0), PaperScale(25.0, 5.0)) == {"changed": "gain", "from": 10.0, "to": 5.0}
    assert recalc_of(PaperScale(None, 10.0), PaperScale(50.0, 10.0)) == {"changed": "speed", "from": None, "to": 50.0}
    assert recalc_of(PaperScale(25.0, 10.0, 5.0), PaperScale(25.0, 10.0)) == {"changed": "gain_chest", "from": 5.0, "to": None}
    assert recalc_of(PaperScale(25.0, 10.0), PaperScale(25.0, 10.0)) is None


def test_the_mini_app_headers_tell_the_bot_the_capture_path():
    from types import SimpleNamespace

    from ecgscan_bot.logic import miniapp_take

    r = SimpleNamespace(status_code=200, content=b"ab",
                        headers={"X-Miniapp-Sizes": "1,1", "X-Miniapp-Via": "live,camera", "X-Miniapp-Turned": "0,1"})
    api = SimpleNamespace(headers={}, http=SimpleNamespace(get=lambda *a, **k: r))
    meta = {}
    assert miniapp_take(api, "t", meta) == [b"a", b"b"]
    assert meta == {"via": ["live", "camera"], "turned": True, "hints": []}
    assert miniapp_take(api, "t") == [b"a", b"b"]                       # without meta, as before


def test_the_frame_check_codes_go_into_the_capture_path():
    """SD-175: the headers' codes become ``capture.hints`` (once each, in order); none when there are none."""
    from types import SimpleNamespace

    from ecgscan_bot.logic import miniapp_capture, miniapp_take

    r = SimpleNamespace(status_code=200, content=b"abc",
                        headers={"X-Miniapp-Sizes": "1,1,1", "X-Miniapp-Via": "live,live,live", "X-Miniapp-Turned": "0,0,0",
                                 "X-Miniapp-Hints": "closer+grid,-,grid+frame"})
    api = SimpleNamespace(headers={}, http=SimpleNamespace(get=lambda *a, **k: r))
    meta = {}
    miniapp_take(api, "t", meta)
    assert meta["hints"] == ["closer", "grid", "frame"]
    assert miniapp_capture(meta, 3) == {"via": "miniapp_live", "parts": 3, "turned": False, "hints": ["closer", "grid", "frame"]}
    assert "hints" not in miniapp_capture({"via": ["live"], "hints": []}, 1)
