"""The phone probe page for the Telegram Mini App capture (SD-134) must not send or load anything."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "src/ecgscan_service/static/miniapp_probe.html"

# Anything that could move a photo or a number off the phone, or pull code in.
FORBIDDEN = ("fetch(", "XMLHttpRequest", "FormData", "sendBeacon", "WebSocket", "EventSource", "<form", "<iframe",
             "<link", "import(", "localStorage", "sessionStorage", "document.cookie", "tgWebAppData", "initData")


def test_probe_page_has_no_network_code():
    src = PAGE.read_text(encoding="utf-8")
    for word in FORBIDDEN:
        assert word not in src, word
    # No address of any kind: nothing is loaded from outside, nothing can be posted to it.
    assert src.count("https://web.telegram.org") == 1 and src.count("postMessage(") == 1   # Telegram Web's frame only
    assert not re.search(r"https?://|\bsrc\s*=\s*[\"'](?!\")", src.replace("https://web.telegram.org", ""))
    assert "<script src" not in src


def test_probe_page_measures_the_three_capture_paths():
    src = PAGE.read_text(encoding="utf-8")
    assert "getUserMedia" in src and "takePhoto" in src                      # the camera inside the page
    assert 'capture="environment"' in src                                    # the phone's own camera
    assert src.count('type="file"') == 2                                     # ... and the gallery
    # The page's "enough for a full reading" line is the scanner's own threshold.
    cfg = yaml.safe_load((ROOT / "configs/scanner/pipeline.yaml").read_text(encoding="utf-8"))
    full = float(re.search(r"FULL_READ_PX_MM = ([0-9.]+)", src).group(1))
    assert full == cfg["quality"]["min_px_per_mm"]


def test_the_page_is_served_open_with_headers_that_forbid_any_network(monkeypatch):
    """SD-136: Telegram has no clinic key; the page is static and the browser itself is told to block every connection."""
    from fastapi.testclient import TestClient

    from ecgscan_service.app import app

    monkeypatch.setenv("ECGSCAN_API_KEYS", "clinic:k1")
    client = TestClient(app)
    r = client.get("/miniapp/probe")
    assert r.status_code == 200 and r.text == PAGE.read_text(encoding="utf-8")
    assert r.headers["content-type"].startswith("text/html")
    csp = r.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "connect-src 'none'" in csp and "form-action 'none'" in csp
    assert csp.endswith("frame-ancestors https://web.telegram.org")  # only Telegram Web may frame the page
    assert "http" not in csp.replace("https://web.telegram.org", "") and "*" not in csp   # no outside source of any kind
    assert "img-src" not in csp and "media-src" not in csp           # nothing the page does not use
    head = client.head("/miniapp/probe")
    assert head.status_code == 200 and head.headers["content-security-policy"] == csp
    assert r.headers["cache-control"] == "no-store" and r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["x-content-type-options"] == "nosniff"
    # The scanner's own routes stay behind the key, and nothing else lives under /miniapp.
    assert client.get("/scans/config/capture-qc").status_code == 401
    assert client.get("/miniapp/").status_code == 404 and client.get("/miniapp/probe/x").status_code == 404
    assert client.post("/miniapp/probe").status_code == 405


def test_probe_says_whether_the_live_frame_will_go_green_on_a_whole_sheet():
    """SD-160: the verdict uses the live frame's own numbers (capture_qc min_px_per_mm, LIVE_FRAME.md fill)."""
    import importlib.util

    src = PAGE.read_text(encoding="utf-8")
    qc = yaml.safe_load((ROOT / "configs/scanner/capture_qc.yaml").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("calc", ROOT / "tools/scanner/live_frame_calc.py")
    calc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(calc)
    assert float(re.search(r"LIVE_PX_MM = ([0-9.]+)", src).group(1)) == qc["thresholds"]["min_px_per_mm"]
    assert float(re.search(r"LIVE_FILL = ([0-9.]+)", src).group(1)) == calc.FILL
    assert "getCapabilities" in src and "liveVerdict(photoLong, 'полное фото')" in src
    assert "лист A4 целиком пройдёт" in src and "только частями" in src


def test_probe_asks_the_camera_as_the_capture_page_and_waits_no_longer_than_it_should():
    """SD-163 (review of SD-160)."""
    src = PAGE.read_text(encoding="utf-8")
    capture = (ROOT / "src/ecgscan_service/static/miniapp_capture.html").read_text(encoding="utf-8")
    ask = "width: { ideal: 3840 }, height: { ideal: 2160 }"
    assert ask in src and ask in capture
    assert "px/мм" not in src and src.count("toFixed(") == 1 and ".replace('.', ',')" in src
    assert src.count("getPhotoCapabilities()") == 2 and src.count("within(") == 4   # every wait is bounded (D372: takePhoto too)


def test_probe_rebuilds_the_site_camera_window_with_and_without_play():
    """SD-185: the black screen of the site's camera window is reproduced in the probe, and the report says what the video does."""
    src = PAGE.read_text(encoding="utf-8")
    for needle in ('id="b_site"', 'id="b_site_play"', 'id="site_video"', 'id="site_draw"', "position: fixed", "object-fit: contain"):
        assert needle in src, needle
    body = src[src.index("async function siteOpen"):src.index("function siteClose")]
    assert body.count("v.play()") == 1 and "if (withPlay)" in body               # play() only in the second step
    assert body.index("v.srcObject") < body.index("hidden = false")             # the stream goes in while the window is hidden
    for needle in ("paused=", "readyState=", "videoWidth", "getImageData", "яркость кадра"):
        assert needle in body or needle in src[src.index("function siteReport"):src.index("function siteClose")], needle
    assert "3840" in body


def test_probe_tries_the_camera_requests_and_reports_the_brightness_of_each():
    """SD-186: which request gives a black frame on the owner's phone."""
    src = PAGE.read_text(encoding="utf-8")
    body = src[src.index("const VARIANTS"):src.index("$('b_var')")]
    for size in ("1280", "1920", "3840", "4096"):
        assert size in body, size
    assert "яркость" in body and "getImageData" in body and "paused=" in body
