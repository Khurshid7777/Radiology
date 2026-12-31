"""D369: the scanner's codes in the quality log (also on a refusal and when the readers read after it), the capture
field, the summary's ``scanner`` section and the weekly text — all through the allow-list, never names or words."""

import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from cardiolens.api.app import app
from cardiolens.feedback import quality
from cardiolens.layer1_ingestion import generate_synthetic_ecg
from cardiolens.pipeline import run_pipeline
from cardiovision_agents.logic import weekly_scanner_text

client = TestClient(app, headers={"X-API-Key": "test-key"})


def test_the_allow_list_keeps_codes_and_numbers_only():
    raw = {"scanner_status": "rejected", "scanner_reasons": ["LAYOUT_UNKNOWN", "Иванов И.И.", "a b"],
           "scan_px_per_mm": 11.94, "layout": "3x4+rhythm", "layout_conf": True, "scan_id": "abc123",
           "megapixels": float("nan"), "file": "ecg.jpg", "seconds": 8}
    got = quality.clean_fields(raw, quality.SCAN_SCHEMA)
    assert got == {"scanner_status": "rejected", "scanner_reasons": ["LAYOUT_UNKNOWN"], "scan_px_per_mm": 11.94,
                   "layout": "3x4+rhythm", "seconds": 8.0}


def test_the_capture_field_is_allow_listed_and_bad_json_is_dropped():
    cap = quality.capture_fields(json.dumps({"via": "miniapp_live", "parts": 2, "turned": False, "chat_id": 42,
                                             "hints": ["closer", "Фамилия"],
                                             "recalc": {"changed": "gain", "from": 10, "to": 5, "user": "x"}}))
    assert cap == {"via": "miniapp_live", "parts": 2, "turned": False, "hints": ["closer"],
                   "recalc": {"changed": "gain", "from": 10.0, "to": 5.0}}
    assert quality.capture_fields("{not json") == {}
    assert quality.capture_fields(json.dumps({"via": "живая камера"})) == {}
    # review D369: closed vocabularies — no file name or id passes as a "code"; a huge number is not a 500
    assert quality.capture_fields(json.dumps({"via": "IMG_2024.jpg", "hints": ["998901234567", "IMG_1.jpg"],
                                              "recalc": {"changed": "Ivanov", "from": 7, "to": 1e300}})) == {}
    assert quality.capture_fields('{"parts": ' + "9" * 400 + ', "via": "web"}') == {"via": "web"}


def test_a_refusal_keeps_the_scanner_codes_through_re_raised_errors():
    inner = ValueError("сетка не найдена")
    inner.scan_journal = {"scanner_status": "rejected", "scanner_reasons": ["GRID_NOT_FOUND"]}
    try:
        try:
            raise inner
        except ValueError as e:
            raise ValueError("другие слова") from e
    except ValueError as outer:
        row = quality.refusal_row(str(outer), "telegram", quality.journal_of(outer))
    assert row["refused"] == "other" and row["scanner_reasons"] == ["GRID_NOT_FOUND"]
    assert "сетка" not in json.dumps(row, ensure_ascii=False)


def test_the_scanner_route_takes_the_pictures_own_scale():
    sig = generate_synthetic_ecg(heart_rate_bpm=70)
    sig.provenance.digitized = True
    sig.provenance.notes.append("ecgscan scan_id=x status=ok")
    sig.provenance.scan_journal = {"scanner_status": "ok", "scan_px_per_mm": 11.9, "scanner_warnings": []}
    row = quality.quality_row(run_pipeline(sig, mode="A"), "telegram", {"via": "telegram_photo"})
    assert row["route"] == "scanner" and row["px_per_mm"] == 11.9 and row["capture"] == {"via": "telegram_photo"}
    assert "x" not in (row.get("scanner_reasons") or []) and "scan_id" not in row
    assert "scan_journal" not in sig.model_dump()          # never serialised with the record


def test_a_picture_the_scanner_refuses_writes_its_codes(monkeypatch, tmp_path):
    path = tmp_path / "quality.jsonl"
    monkeypatch.setenv("CARDIOLENS_QUALITY_PATH", str(path))
    buf = io.BytesIO()
    Image.new("RGB", (1600, 1200), "white").save(buf, "PNG")
    r = client.post("/api/analyze", data={"mode": "A", "client": "telegram",
                                          "capture": json.dumps({"via": "telegram_file"})},
                    files={"files": ("Иванов.png", buf.getvalue(), "image/png")})
    assert r.status_code == 400
    row = json.loads(path.read_text().splitlines()[-1])
    assert row["scanner_status"] == "rejected" and row["scanner_reasons"]
    assert row["capture"] == {"via": "telegram_file"}
    assert "Иванов" not in json.dumps(row, ensure_ascii=False)


def test_the_summary_has_a_scanner_section():
    rows = [{"ts": 10, "route": "scanner", "scanner_status": "ok", "scan_px_per_mm": 11.0, "gates": [],
             "capture": {"via": "miniapp_live", "recalc": {"changed": "gain", "from": 10, "to": 5}}, "seconds": 7},
            {"ts": 10, "route": "readers", "scanner_status": "rejected", "scanner_reasons": ["LAYOUT_UNKNOWN"],
             "scan_px_per_mm": 5.0, "gates": []},
            {"ts": 10, "refused": "other", "scanner_status": "rejected", "scanner_reasons": ["LAYOUT_UNKNOWN"],
             "scanner_warnings": ["SPEED_UNCERTAIN"], "capture": {"via": "telegram_photo"}},
            {"ts": 10, "route": "file", "gates": []}]
    s = quality.summarize(rows)["scanner"]
    assert s["photos"] == 3 and s["read"] == 2 and s["readers_after_scanner"] == 1
    assert s["reasons"] == {"LAYOUT_UNKNOWN": 2} and s["warnings_top"] == [("SPEED_UNCERTAIN", 1)]
    assert s["by_scale"] == {"8-12": {"n": 1, "read": 1}, "<6": {"n": 1, "read": 1}}
    assert s["by_capture"]["telegram_photo"] == {"n": 1, "read": 0} and s["recalc"] == {"gain:10>5": 1}


def test_the_weekly_text_says_too_little_data_and_folds_small_categories():
    week = {"scanner": {"photos": 12, "read": 9, "reasons": {"LAYOUT_UNKNOWN": 3, "GRID_NOT_FOUND": 1, "BLUR": 1},
                        "by_capture": {"miniapp_live": {"n": 10, "read": 8}, "telegram_photo": {"n": 2, "read": 1}}}}
    text = weekly_scanner_text(week, {"scanner": {"photos": 20, "read": 14}})
    assert "снимков 12, прочитано 9 (75 %)" in text and "Мало данных" in text
    assert "LAYOUT_UNKNOWN — 3, прочее — 2" in text and "GRID_NOT_FOUND" not in text
    assert "Неделей раньше: снимков 8, прочитано 5" in text
    assert "живая камера — 8 из 10" in text and "прочее — 1 из 2" in text and text.count("прочее — 1 из 2") == 1
    cap = weekly_scanner_text({"scanner": {"photos": 30, "read": 20, "recalc": {"gain:10.0>5.0": 4},
                                           "by_capture": {"web": {"n": 2, "read": 1}, "x": {"n": 1, "read": 1},
                                                          "miniapp_live": {"n": 27, "read": 18}}}})
    assert "прочее — 2 из 3" in cap and cap.count("прочее") == 1 and "усиление 10 → 5 — 4" in cap
    many = weekly_scanner_text({"scanner": {"photos": 25, "read": 20}})
    assert "Мало данных" not in many


def test_an_upload_with_a_hostile_capture_field_is_still_analysed(monkeypatch, tmp_path):
    import os
    monkeypatch.setenv("CARDIOLENS_QUALITY_PATH", str(tmp_path / "quality.jsonl"))
    with open(os.path.join(os.path.dirname(__file__), "..", "data", "samples", "sample_ecg.csv"), "rb") as f:
        r = client.post("/api/analyze", data={"mode": "A", "sampling_rate_hz": "500", "unit": "uv",
                                              "capture": '{"parts": ' + "9" * 400 + "}"},
                        files={"files": ("sample_ecg.csv", f, "text/csv")})
    assert r.status_code == 200


def test_sd173_codes_auto_and_layout_by_doctor():
    cap = quality.capture_fields(json.dumps({"via": "miniapp_mixed", "recalc": {"changed": "gain", "from": None, "to": 5}}))
    assert cap == {"via": "miniapp_mixed", "recalc": {"changed": "gain", "from": "auto", "to": 5.0}}
    assert quality.capture_fields(json.dumps({"via": "miniapp"})) == {"via": "miniapp"}
    assert quality.clean_fields({"layout_by_doctor": True, "layout": None}, quality.SCAN_SCHEMA) == {"layout_by_doctor": True}
    s = quality.scanner_section([{"ts": 1, "scanner_status": "ok", "capture": cap}])
    assert s["recalc"] == {"gain:auto>5.0": 1}
    text = weekly_scanner_text({"scanner": {"photos": 30, "read": 30, "recalc": {"gain:auto>5.0": 3, "gain:auto>10.0": 4},
                                            "by_capture": {"miniapp_mixed": {"n": 30, "read": 30}}}})
    assert "Mini App: разные способы — 30 из 30" in text and "усиление авто → 5" in text
