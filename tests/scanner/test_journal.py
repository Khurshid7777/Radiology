"""SD-173: the scanner's part of the core's real-use quality log: derived values only, and the summary section."""

import json

from conftest import make_result
from ecgscan.contract import Calibration, Layout, QualitySummary, Source
from ecgscan.contract.journal import (
    VIA,
    capture_fields,
    ppm_bucket,
    recalc_fields,
    scan_fields,
    scanner_section,
)
from ecgscan.contract.models import HeaderOcr

SHA = "b" * 64
SCAN_ID = "12345678-1234-1234-1234-123456789abc"


def _results():
    src = Source(original_sha256=SHA, width_px=4032, height_px=3024, device="Pixel 7 of Dr Ivanov", mime_type="image/jpeg")
    head = HeaderOcr(device_model="Edan SE-1200 Express", recorded_at="2026-11-29T08:00:00")
    ok = make_result(scan_id=SCAN_ID, source=src, header_ocr=head,
                     calibration=Calibration(px_per_mm_x=11.94, paper_speed_mm_s=25, gain_mm_mv=10,
                                             speed_source="header_ocr", gain_source="calibration_pulse", confidence=0.9),
                     quality=QualitySummary(overall=0.9, processing_ms=7600), warnings=["SPEED_UNCERTAIN"])
    confirm = make_result(scan_id=SCAN_ID, source=src, status="needs_confirmation",
                          layout=Layout(name="6x2", confidence=0.734, confirmed_by_user=True))
    refused = make_result(scan_id=SCAN_ID, source=src, status="rejected", reject_reasons=["LAYOUT_UNKNOWN"],
                          layout=Layout(confidence=0.0), calibration=Calibration(confidence=0.0),
                          quality=QualitySummary(overall=0.0, px_per_mm=5.37), leads={})
    return ok, confirm, refused


def test_the_fields_of_every_status():
    ok, confirm, refused = _results()
    f = scan_fields(ok, {"via": "miniapp_live", "parts": 2, "turned": True})
    assert f == {"scanner_status": "ok", "scanner_reasons": [], "scanner_warnings": ["SPEED_UNCERTAIN"],
                 "scan_px_per_mm": 11.9, "speed_source": "header_ocr", "gain_source": "calibration_pulse",
                 "layout": "3x4+rhythm", "layout_conf": 1.0, "layout_by_doctor": False, "megapixels": 12, "seconds": 8,
                 "capture": {"via": "miniapp_live", "parts": 2, "turned": True},
                 "scanner_build": None, "config_sha": None}
    c = scan_fields(confirm)
    assert c["layout"] == "6x2" and c["layout_conf"] == 0.73 and c["layout_by_doctor"] and c["capture"] is None
    r = scan_fields(refused, {"via": "telegram_photo", "parts": 1})
    assert r["scanner_status"] == "rejected" and r["scanner_reasons"] == ["LAYOUT_UNKNOWN"]
    assert r["scan_px_per_mm"] == 5.4 and r["layout"] is None and r["layout_conf"] is None


def test_nothing_of_the_photo_or_the_person_goes_into_the_log():
    for res in _results():
        line = json.dumps(scan_fields(res, {"via": "telegram_file", "parts": 1, "name": "IVANOV.jpg", "chat": 123,
                                            "user": "dr_kim", "path": "/tmp/x.jpg"}), ensure_ascii=False)
        for secret in (SHA, SCAN_ID, "4032", "3024", "Pixel", "Ivanov", "Edan", "2026-11-29", "image/jpeg",
                       "IVANOV", "123", "dr_kim", "/tmp"):
            assert secret not in line, secret


def test_capture_and_recalc_keep_only_known_keys_and_values():
    assert capture_fields({"via": "miniapp_camera", "parts": 3, "turned": False, "file": "a.jpg"}) == \
        {"via": "miniapp_camera", "parts": 3, "turned": False}
    assert capture_fields({"via": "whatsapp"}) is None and capture_fields("miniapp_live") is None
    assert capture_fields({"via": "miniapp_live", "parts": 99, "turned": "yes"}) == {"via": "miniapp_live"}
    assert capture_fields({"via": "miniapp_live", "parts": True}) == {"via": "miniapp_live"}
    assert capture_fields({"via": "telegram_photo", "recalc": {"changed": "speed", "from": 25, "to": 50, "x": 1}}) == \
        {"via": "telegram_photo", "recalc": {"changed": "speed", "from": 25.0, "to": 50.0}}
    assert capture_fields({"via": "telegram_photo", "recalc": {"changed": "name"}}) == {"via": "telegram_photo"}
    assert set(VIA) >= {"miniapp", "miniapp_live", "miniapp_camera", "miniapp_gallery", "telegram_photo", "telegram_file"}
    assert recalc_fields({"changed": "gain", "from": 10, "to": "5", "who": "x"}) == {"changed": "gain", "from": 10.0, "to": 5.0}
    assert recalc_fields({"changed": "speed", "from": None, "to": 50}) == {"changed": "speed", "from": None, "to": 50.0}
    assert recalc_fields({"changed": "gain", "from": 7, "to": "drop table"}) == {"changed": "gain", "from": None, "to": None}
    assert recalc_fields({"changed": "patient"}) is None and recalc_fields(None) is None


def _rows():
    rows = []
    for i in range(10):
        rows.append({"ts": i, "route": "scanner", "scanner_status": "ok", "scanner_reasons": [],
                     "scanner_warnings": ["SPEED_UNCERTAIN"], "scan_px_per_mm": 12.3, "speed_source": "header_ocr",
                     "gain_source": "calibration_pulse", "layout": "3x4+rhythm", "seconds": 8,
                     "capture": {"via": "miniapp_live", "parts": 1}})
    for i in range(6):
        rows.append({"ts": 20 + i, "route": "readers" if i < 2 else "scanner", "scanner_status": "rejected",
                     "scanner_reasons": ["LAYOUT_UNKNOWN"] if i < 5 else ["GRID_NOT_FOUND"], "scanner_warnings": [],
                     "scan_px_per_mm": 5.2, "speed_source": None, "gain_source": None, "layout": None, "seconds": 6,
                     "capture": {"via": "telegram_photo", "parts": 1}})
    rows.append({"ts": 40, "refused": "low_resolution"})                    # a core line without scanner fields
    rows.append({"ts": 41, "action": "recalc", "changed": "gain", "from": 10.0, "to": 5.0})
    rows.append({"ts": 42, "action": "recalc", "changed": "speed", "from": None, "to": 50.0})
    return rows


def test_the_scanner_section_of_the_summary():
    s = scanner_section(_rows())
    assert s["photos"] == 16 and s["statuses"] == {"ok": 10, "rejected": 6} and s["to_readers"] == 2
    assert s["reasons"] == {"LAYOUT_UNKNOWN": 5, "GRID_NOT_FOUND": 1}
    assert s["warnings_top"] == {"SPEED_UNCERTAIN": 10}
    assert s["by_capture"] == {"miniapp_live": {"n": 10, "read_share": 1.0}, "telegram_photo": {"n": 6, "read_share": 0.0}}
    assert s["by_scale"] == {">=12": {"n": 10, "read_share": 1.0}, "<6": {"n": 6, "read_share": 0.0}}
    assert s["recalc"] == {"gain: 10 -> 5": 1, "speed: авто -> 50": 1}
    assert s["seconds_median"] == 8.0 and s["layouts"] == {"3x4+rhythm": 10}
    owner = scanner_section(_rows(), small=3)                               # the owner's copy: rare ones merged
    assert owner["reasons"] == {"LAYOUT_UNKNOWN": 5, "прочее": 1}
    assert owner["recalc"] == {"прочее": 2}
    assert scanner_section([])["photos"] == 0


def test_scale_buckets():
    assert [ppm_bucket(v) for v in (None, 4.0, 6.0, 7.9, 8.0, 11.99, 12.0, 30.0)] == \
        [None, "<6", "6-8", "6-8", "8-12", "8-12", ">=12", ">=12"]


def test_the_frame_check_codes_pass_only_as_codes():
    f = capture_fields({"via": "miniapp_live", "hints": ["closer", "closer", "frame", "Bad Code", "x" * 30, 5, "a;b"]})
    assert f == {"via": "miniapp_live", "hints": ["closer", "frame"]}
    assert len(capture_fields({"via": "web", "hints": [f"c{chr(97 + i)}" for i in range(12)]})["hints"]) == 8
    assert capture_fields({"via": "web", "hints": "closer"}) == {"via": "web"}
