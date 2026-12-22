"""D418: a photo printed at 12.5 mm/s is refused in words — on the site, by the API and by the bot — before it is read."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cardiolens.api.app import app

client = TestClient(app, headers={"X-API-Key": "test-key"})
PAGE = (Path(__file__).resolve().parents[1] / "src/cardiolens/api/static/index.html").read_text(encoding="utf-8")
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64


def test_the_site_no_longer_offers_it():
    for tag in ("button", "option"):
        values = re.findall(rf'<{tag}[^>]*(?:data-v|value)="([\d.]+)"[^>]*>[^<]*мм/с</{tag}>', PAGE)
        assert values == ["25", "50"], tag
    assert PAGE.count("Лента 12,5 мм/с не читается — распечатайте на 25 мм/с.") == 3      # the hint, its Uzbek, the question


@pytest.mark.parametrize("speed,said", [("12.5", "12,5 мм/с"), ("100", "100 мм/с")])
def test_the_api_refuses_in_words_and_reads_nothing(monkeypatch, speed, said):
    from cardiolens.telegram import analyze

    monkeypatch.setattr(analyze, "digitize_photo", lambda *a, **k: pytest.fail("the photo was read"))
    r = client.post("/api/analyze", data={"mode": "A", "paper_speed_mm_s": speed}, files={"files": ("p.png", PNG, "image/png")})
    d = r.json()["detail"]
    assert r.status_code == 400 and said in d and "25 мм/с" in d
    assert "Error" not in d and "Calibration" not in d


@pytest.mark.parametrize("speed", [None, 25.0, 50.0])
def test_the_readable_speeds_go_on_to_the_reader(monkeypatch, speed):
    from cardiolens.telegram import analyze

    seen = {}
    monkeypatch.setattr(analyze, "digitize_photo", lambda p, **k: seen.update(k) or "read")
    assert analyze.digitize_photos(["p.png"], paper_speed_mm_s=speed) == "read" and seen["paper_speed_mm_s"] == speed


def test_a_signal_file_does_not_mind_the_paper_speed():
    import numpy as np

    t = np.arange(5000) / 500.0
    row = 900 * np.exp(-(((t % 0.85) - 0.4) / 0.012) ** 2)
    csv = "I,II,V1\n" + "\n".join(f"{v:.1f},{v:.1f},{-v:.1f}" for v in row)

    def post(**form):
        return client.post("/api/analyze", data={"mode": "A", "sampling_rate_hz": "500", **form},
                           files={"files": ("e.csv", csv.encode(), "text/csv")})

    plain, given = post(), post(paper_speed_mm_s="12.5")
    assert (plain.status_code, given.status_code) == (200, 200), given.text
    assert plain.json()["measurements"]["heart_rate_bpm"] == given.json()["measurements"]["heart_rate_bpm"]
