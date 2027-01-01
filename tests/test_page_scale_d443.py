"""D443: the speed and gain the scanner read off the sheet go to the readers that assume 25 mm/s and 10 mm/mV."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

import cardiolens.telegram.analyze as an
from cardiolens.layer1_ingestion import generate_synthetic_ecg
from cardiolens.paper_scale import paper_speed_assumed, scale_info
from cardiolens.pipeline import run_pipeline

IN_DOUBT = ("LIMB_LEADS_INCONSISTENT", "TRACE_GAPS")


def _res(speed=None, s_src=None, gain=None, g_src=None, warnings=IN_DOUBT, status="needs_confirmation", reasons=()):
    cal = NS(confidence=0.9, paper_speed_mm_s=speed, speed_source=s_src, gain_mm_mv=gain, gain_source=g_src,
             speed_candidates=[NS(value=50.0, source="calibration_pulse", confidence=0.5)])
    return NS(status=status, warnings=list(warnings), calibration=cal, reject_reasons=list(reasons), artifacts={}, header_ocr=None)


REFUSED = {"warnings": (), "status": "rejected", "reasons": ["LAYOUT_UNKNOWN"]}      # the second reader reads it alone


def _photo(hr=72, notes=()):
    sig = generate_synthetic_ecg(heart_rate_bpm=hr, seed=4)
    sig.provenance.digitized, sig.provenance.notes = True, list(notes)
    return sig


@pytest.fixture
def read(monkeypatch, tmp_path):
    """The record the site takes for a sheet: the scanner in doubt (or refusing), the second reader's record given."""
    import ecgscan.contract.cardiolens_adapter as ad

    def go(result, sig, own=None, **user):
        monkeypatch.setattr(an, "scan_keeping_overlay", lambda *a, **k: (result, None))
        monkeypatch.setattr(ad, "to_signal_representation", lambda r: _photo(hr=own or 150, notes=["the scanner's"]))
        monkeypatch.setattr("cardiolens.feedback.quality.scanner_fields", lambda r: {})
        monkeypatch.setattr(an, "_guard_orientation", lambda p, s: s)
        monkeypatch.setattr(an, "digitize_auto_to_signal", lambda *a, **k: sig)
        out = an._digitize_photo(tmp_path / "x.png", ask_forms=False, **user)
        assert own or "the scanner's" not in out.provenance.notes
        return out
    return go


@pytest.mark.parametrize("result", [
    _res(50, "header_ocr"), _res(50, "header_ocr", **REFUSED)])
def test_a_sheet_of_50_is_read_at_50_by_the_second_reader_too(read, result):
    sig = _photo(hr=42)
    out = read(result, sig, own=84)
    assert out.sampling_rate_hz == 2 * sig.sampling_rate_hz and out.duration_s == sig.duration_s / 2
    assert run_pipeline(out).measurements.heart_rate_bpm == pytest.approx(84, rel=0.05)
    assert "scale read off the sheet: speed=50" in out.provenance.notes
    assert not any("given by the user" in n for n in out.provenance.notes)
    by_hand = read(_res(), sig, own=84, paper_speed_mm_s=50.0)
    assert by_hand.sampling_rate_hz == out.sampling_rate_hz and np.array_equal(by_hand.signal, out.signal)


def test_25_read_off_the_sheet_changes_no_number_and_is_no_longer_an_assumption(read):
    sig = _photo()
    out = read(_res(25, "header_ocr"), sig, own=72)
    assert out.sampling_rate_hz == sig.sampling_rate_hz and np.array_equal(out.signal, sig.signal)
    assert not paper_speed_assumed(out.provenance) and paper_speed_assumed(sig.provenance)
    assert sig.provenance.notes == []                            # the reader's own record is not written into


@pytest.mark.parametrize("result", [_res(), _res(50, None), _res(50, "calibration_pulse"), _res(50, "format_registry")])
def test_a_guess_of_the_speed_is_not_passed(read, result):
    sig = _photo()
    out = read(result, sig)
    assert out is sig and paper_speed_assumed(out.provenance)


def test_the_doctors_value_goes_first(read):
    sig = _photo()
    out = read(_res(50, "header_ocr", 20, "calibration_pulse", **REFUSED), sig, paper_speed_mm_s=100.0, gain_mm_mv=5.0)
    assert out.sampling_rate_hz == 4 * sig.sampling_rate_hz and np.allclose(out.signal, sig.signal * 2)
    assert out.provenance.notes == ["scale given by the user: 100 mm/s, 5 mm/mV"]
    half = read(_res(50, "header_ocr", **REFUSED), sig, gain_mm_mv=20.0)    # the doctor gave the gain only: the speed is the sheet's
    assert half.sampling_rate_hz == 2 * sig.sampling_rate_hz and np.allclose(half.signal, sig.signal / 2)


def test_the_gain_of_the_sheets_pulse(read):
    sig = _photo()
    out = read(_res(gain=20, g_src="calibration_pulse"), sig)
    assert np.allclose(out.signal, sig.signal / 2) and out.sampling_rate_hz == sig.sampling_rate_hz
    assert paper_speed_assumed(out.provenance)                   # the speed is still not read
    own = _photo(notes=["calibration: {'pulse_found': True, 'mm_per_mv': 20.0}"])
    assert read(_res(gain=20, g_src="calibration_pulse"), own) is own       # the reader measured the pulse itself
    mixed = _res(gain=20, g_src="calibration_pulse", warnings=(*IN_DOUBT, "MIXED_GAIN"))
    assert read(mixed, sig) is sig                               # the chest leads have another


def test_the_screen_says_where_the_scale_came_from(read):
    info = scale_info(read(_res(50, "header_ocr", 20, "calibration_pulse", **REFUSED), _photo()).provenance, None, None)
    assert (info["paper_speed_mm_s"], info["speed_source"]) == (50.0, "header_ocr")
    assert (info["gain_mm_mv"], info["gain_source"]) == (20.0, "calibration_pulse")
    info = scale_info(read(_res(50, "header_ocr", **REFUSED), _photo()).provenance, None, None)
    assert info["gain_source"] is None


@pytest.mark.parametrize(("speed", "src", "user", "own", "second", "taken"), [
    (25, "header_ocr", None, 52, 28, False),            # the sheet of the seed 20270300: the cell measured twofold
    (25, "header_ocr", None, 72, 66, True), (25, "header_ocr", None, 72, 62, False), (25, "header_ocr", None, 72, 82, False),
    (None, None, 25.0, 52, 28, False),                  # the doctor's speed is a known speed too
    (None, None, None, 52, 28, True),                   # nobody knows the speed: as before, the second reader's
])
def test_where_the_speed_is_known_the_second_reader_must_agree_on_the_rate(read, speed, src, user, own, second, taken):
    out = read(_res(speed, src), _photo(hr=second), own=own, paper_speed_mm_s=user)
    assert ("the scanner's" not in out.provenance.notes) is taken
    assert ("photo_unreliable" in run_pipeline(out).findings.codes()) is not taken


def test_a_scanner_record_with_no_rate_vouches_for_no_one(read, monkeypatch):
    real = an.run_pipeline

    def no_rate(sig, **kw):
        a = real(sig, **kw)
        if "the scanner's" in sig.provenance.notes:
            a.measurements.heart_rate_bpm = None
        return a
    monkeypatch.setattr(an, "run_pipeline", no_rate)
    assert "the scanner's" in read(_res(25, "header_ocr"), _photo(), own=72).provenance.notes
