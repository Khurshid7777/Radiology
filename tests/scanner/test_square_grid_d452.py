"""D452: a grid right along x and wrong along y passed at exactly the floor of confidence: a rate of 96 shown as 68."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

import ecgscan.pipeline as P
from ecgscan.geometry import grid as G


@pytest.mark.parametrize(("x", "y", "kept"), [(10.0, 10.0, True), (10.0, 9.35, True), (10.0, 8.6, True), (10.0, 8.4, False),
                                              (8.4, 10.0, False), (9.22, 5.59, False), (10.0, 35.3, False)])
def test_axes_that_differ_are_no_scale(x, y, kept):
    est = G.GridEstimate(x, y, 5.0, 5.0, "chroma", 0.3)
    got = G.on_square_paper(est)
    assert (got is est) is kept
    assert kept or (got.px_per_mm is None and got.confidence == 0.0)


@pytest.mark.parametrize("est", [G.GridEstimate(None, None, 0.0, 0.0, "gray", 0.0), G.GridEstimate(9.0, None, 1.0, 0.0, "gray", 0.0)])
def test_no_scale_stays_as_it_was(est):
    assert G.on_square_paper(est) is est


def _stub(monkeypatch, first, *, tiled=None, major=None, coarse="fail"):
    used, searched = [], []

    def rectify(img, *, raw_grid, **k):
        used.append(raw_grid)
        raise ValueError("far enough")

    def coarse_grid(*a, **k):
        assert coarse != "fail", "the coarse search makes the axes agree by force"
    monkeypatch.setattr(P, "estimate_grid", lambda img, **k: first)
    monkeypatch.setattr(P, "estimate_grid_tiled", lambda img, **k: tiled)
    monkeypatch.setattr(P, "without_four_for_five", lambda img, est: est)
    monkeypatch.setattr(P, "estimate_major_grid", lambda img, **k: searched.append(1) or major)
    monkeypatch.setattr(P, "_coarse_grid", coarse_grid)
    monkeypatch.setattr(P, "rectify", rectify)
    return used, searched


def _page(w=2700, h=1900):
    return cv2.imencode(".png", np.full((h, w, 3), 245, np.uint8))[1].tobytes()


@pytest.mark.parametrize("y", [5.59, 35.3])
def test_the_refusal_is_final(monkeypatch, y):
    """Full confidence times 0.3 is the floor itself, which passes: the page must not be straightened by such a scale. The 5-mm lines
    are searched; failing them nothing else is, and the refusal has its own code."""
    used, searched = _stub(monkeypatch, G.GridEstimate(10.0, y, 9.0, 9.0, "chroma", 0.3))
    r = P.scan(_page())
    assert r.status == "rejected" and r.reject_reasons == ["GRID_NOT_FOUND", "GRID_NOT_SQUARE"] and not used and searched


def test_the_5_mm_lines_may_still_give_the_scale(monkeypatch):
    right = G.GridEstimate(10.0, 10.1, 1.0, 1.0, "gray:5mm-major", 0.4)
    used, _ = _stub(monkeypatch, G.GridEstimate(10.0, 5.59, 9.0, 9.0, "chroma", 0.3), major=right)
    assert P.scan(_page()).status == "rejected" and {u.px_per_mm_y for u in used} == {10.1}


def test_a_page_refused_later_keeps_the_code(monkeypatch):
    """The 5-mm lines gave a scale and the page was refused by it: the readers of a smaller copy must not get their turn either."""
    right = G.GridEstimate(10.0, 10.1, 1.0, 1.0, "gray:5mm-major", 0.4)
    _stub(monkeypatch, G.GridEstimate(10.0, 5.59, 9.0, 9.0, "chroma", 0.3), major=right)
    assert "GRID_NOT_SQUARE" in P.scan(_page()).reject_reasons                       # straightening fails

    def blank(img, *, raw_grid, **k):
        from ecgscan.geometry.rectify import Rectified

        page = np.full((1900, 2700, 3), 245, np.uint8)
        return Rectified(page, page[..., 0], 10.0, raw_grid, raw_grid, 0.0, [10.0], method="test")
    monkeypatch.setattr(P, "rectify", blank)
    r = P.scan(_page())                                                              # no trace, no layout
    assert r.status == "rejected" and "GRID_NOT_SQUARE" in r.reject_reasons and "GRID_NOT_FOUND" not in r.reject_reasons


def test_a_square_scale_is_read_by(monkeypatch):
    used, searched = _stub(monkeypatch, G.GridEstimate(10.0, 9.9, 9.0, 9.0, "chroma", 1.0), coarse="ask")
    r = P.scan(_page())
    assert used and not searched and "GRID_NOT_SQUARE" not in r.reject_reasons


def test_a_weak_scale_goes_on_as_before(monkeypatch):
    """Under the floor it was never used: the coarse search and the other readers keep their turn."""
    _stub(monkeypatch, G.GridEstimate(10.0, 5.59, 1.0, 1.0, "chroma", 0.1), coarse="ask")
    assert P.scan(_page()).reject_reasons == ["GRID_NOT_FOUND"]


def test_the_scale_read_by_pieces_is_asked_too(monkeypatch):
    used, _ = _stub(monkeypatch, G.GridEstimate(10.0, 10.0, 0.5, 0.5, "gray", 0.1), tiled=G.GridEstimate(10.0, 5.0, 9.0, 9.0, "gray", 0.9))
    r = P.scan(_page(w=4000, h=1200))
    assert not used and "GRID_NOT_SQUARE" in r.reject_reasons


# ---- the site: no smaller copy, no original, no other reader after it --------------------------------------------

def _site(monkeypatch, tmp_path, *, screen=False, reasons=("GRID_NOT_FOUND", "GRID_NOT_SQUARE")):
    from contextlib import contextmanager
    from types import SimpleNamespace

    import cardiolens.layer1_ingestion.image_prep as prep
    import cardiolens.telegram.analyze as an

    big, seen = str(tmp_path / "big.png"), []
    refused = SimpleNamespace(status="rejected", reject_reasons=list(reasons), warnings=[], artifacts={})

    @contextmanager
    def prepared(path):
        yield big

    @contextmanager
    def reduced(path):
        yield str(tmp_path / "small.png")
    monkeypatch.setattr(prep, "prepared", prepared)
    monkeypatch.setattr(prep, "reduced", reduced)
    monkeypatch.setattr(an, "scan_keeping_overlay", lambda scan, path, hints=None: seen.append(str(path)) or (refused, None))
    monkeypatch.setattr("cardiolens.feedback.quality.scanner_fields", lambda r: {})
    monkeypatch.setattr(an, "_is_device_screen", lambda p: screen)
    monkeypatch.setattr(an, "digitize_auto_to_signal", lambda *a, **k: seen.append("readers") or _refuse())
    return an, big, seen


def _refuse():
    raise ValueError("not read")


def test_no_other_copy_or_reader_is_asked(monkeypatch, tmp_path):
    an, big, seen = _site(monkeypatch, tmp_path)
    with pytest.raises(an.ScannerRefusal, match="по ширине и по высоте"):
        an.digitize_photo(tmp_path / "x.png")
    assert seen == [big]


def test_a_grid_not_found_is_still_tried_from_the_other_copies(monkeypatch, tmp_path):
    an, _, seen = _site(monkeypatch, tmp_path, reasons=("GRID_NOT_FOUND",))
    with pytest.raises(ValueError):
        an.digitize_photo(tmp_path / "x.png")
    assert seen.count("readers") >= 2 and len(set(seen)) == 4


def test_a_screen_keeps_its_own_readers(monkeypatch, tmp_path):
    an, _, seen = _site(monkeypatch, tmp_path, screen=True)
    with pytest.raises(ValueError):
        an.digitize_photo(tmp_path / "x.png")
    assert "readers" in seen


def test_the_code_has_its_words_everywhere():
    import json
    from pathlib import Path

    from ecgscan.contract.models import REJECT_CODES

    assert "GRID_NOT_SQUARE" in REJECT_CODES and '"GRID_NOT_SQUARE"' in Path("src/ecgscan/contract/scan_result.schema.json").read_text()
    for d in ("configs/scanner/i18n", "mobile/ecg_scanner/assets/i18n"):
        assert all(json.loads(Path(f"{d}/{lang}.json").read_text())["reject.GRID_NOT_SQUARE"] for lang in ("ru", "uz"))
