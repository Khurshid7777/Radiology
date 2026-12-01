"""D380: the site camera (/app in the Telegram Mini App) starts its video after showing the window, bounds the wait on
getPhotoCapabilities and asks for the capture page's resolution."""

from pathlib import Path

SITE = Path(__file__).resolve().parents[2] / "src/cardiolens/api/static/index.html"


def _cam_open(src: str) -> str:
    start = src.index("async function camOpen()")
    return src[start:src.index("\nfunction camClose()", start)]


def test_the_video_is_played_after_the_window_is_shown():
    body = _cam_open(SITE.read_text(encoding="utf-8"))
    shown = body.index("$('cam').classList.add('on')")
    played = body.index("$('camvideo').play().catch(")
    assert "await $('camvideo').play()" not in body          # review D380: awaiting it let a close restart the timer
    assert shown < played < body.index("setInterval(camCheck")


def test_photo_capabilities_wait_is_bounded_and_resolution_matches_the_capture_page():
    src = SITE.read_text(encoding="utf-8")
    body = _cam_open(src)
    assert "const CAPS_WAIT_MS = 3000;" in src
    assert "Promise.race([cam.capture.getPhotoCapabilities()" in body and "CAPS_WAIT_MS" in body
    assert "await cam.capture.getPhotoCapabilities()" not in body
    assert "width: { ideal: 3840 }, height: { ideal: 2160 }" in body
    capture = (SITE.parents[4] / "src/ecgscan_service/static/miniapp_capture.html").read_text(encoding="utf-8")
    assert "width: { ideal: 3840 }, height: { ideal: 2160 }" in capture
