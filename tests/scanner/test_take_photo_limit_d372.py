"""D372: every ImageCapture.takePhoto() call waits at most PHOTO_WAIT_MS — a phone that never answers must not hang the
shot."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / "src/ecgscan_service/static/miniapp_capture.html"
SITE = ROOT / "src/cardiolens/api/static/index.html"
PROBE = ROOT / "src/ecgscan_service/static/miniapp_probe.html"
PAGES = (CAPTURE, SITE, PROBE)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_take_photo_has_a_time_limit(page):
    src = page.read_text(encoding="utf-8")
    assert src.count("const PHOTO_WAIT_MS = 8000;") == 1
    assert not re.search(r"await\s+[\w.]*takePhoto\(", src)           # no bare wait on the camera
    calls = src.count("takePhoto(")
    assert calls == 1 and ("Promise.race([capture.takePhoto(" in src or "within(ic.takePhoto(" in src)


@pytest.mark.parametrize("page", (CAPTURE, SITE), ids=lambda p: p.name)
def test_the_shot_falls_back_to_the_video_frame(page):
    src = page.read_text(encoding="utf-8")
    body = src[src.index("const PHOTO_WAIT_MS"):]
    assert "blob = await photoWithin(" in body and "if (!blob)" in body.split("photoWithin(", 2)[2][:400]


def test_the_probe_says_the_camera_did_not_answer():
    src = PROBE.read_text(encoding="utf-8")
    assert "камера не ответила за 8 с" in src and "PHOTO_WAIT_MS)" in src


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("page", (CAPTURE, SITE), ids=lambda p: p.name)
def test_a_silent_camera_gives_null_and_a_quick_one_its_photo(page):
    src = page.read_text(encoding="utf-8")
    start = src.index("const PHOTO_WAIT_MS")
    end = src.index("\n}\n", src.index("function photoWithin", start)) + 3
    js = src[start:end].replace("const PHOTO_WAIT_MS = 8000;", "const PHOTO_WAIT_MS = 50;") + """
(async () => {
  const silent = await photoWithin({ takePhoto: () => new Promise(() => {}) });
  const quick = await photoWithin({ takePhoto: () => Promise.resolve('photo') });
  let failed = 'no';
  try { await photoWithin({ takePhoto: () => Promise.reject(new Error('x')) }); } catch (e) { failed = 'yes'; }
  console.log(JSON.stringify([silent, quick, failed]));
})();
"""
    out = subprocess.run(["node", "-e", js], check=False, capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '[null,"photo","yes"]'
