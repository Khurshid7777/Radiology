"""D170: a messenger-compressed photo read in the scanner's coarse mode keeps the rate and
the rhythm and withholds everything that needs a fine scale."""

import pytest

from cardiolens.layer1_ingestion import generate_synthetic_ecg
from cardiolens.outputs import format_conclusion, result_to_dict
from cardiolens.pipeline import run_pipeline


def _coarse(**kw):
    sig = generate_synthetic_ecg(**kw)
    sig.provenance.digitized = True
    sig.provenance.confidence = 0.6
    sig.provenance.notes += ["ecgscan scan_id=x status=needs_confirmation", "coarse: px_per_mm=3.1"]
    return sig


def test_coarse_photo_keeps_rate_and_rhythm_and_withholds_intervals():
    res = run_pipeline(_coarse(heart_rate_bpm=72, st_elevation_uv=250, st_leads=["II", "III", "aVF"]), mode="A")
    codes = res.findings.codes()
    assert "photo_coarse" in codes and "sinus_rhythm" in codes
    # ST of 2.5 mm survives the raised thresholds, said to be approximate; its alert is unverified.
    st = next(f for f in res.findings.findings if f.code == "st_elevation")
    assert "ориентировочно" in st.label_ru and st.confidence < 0.8
    assert not any(f.group in ("interval", "hypertrophy") for f in res.findings.findings)
    alert = next(a for a in res.safety.alerts if a.code == "st_elevation")
    assert alert.unverified
    assert res.measurements.heart_rate_bpm is not None and abs(res.measurements.heart_rate_bpm - 72) < 4
    iv = res.measurements.intervals
    assert iv.pr_ms is None and iv.qrs_ms is None and iv.qt_ms is None and iv.qtc_bazett_ms is None
    d = result_to_dict(res)
    assert d["measurements"]["intervals"]["qrs_ms"] is None
    assert "3.1" in format_conclusion(res, "ru") and "ritm" in format_conclusion(res, "uz").lower()


def test_coarse_photo_escalates_in_mode_b_and_plain_signal_is_untouched():
    coarse = run_pipeline(_coarse(heart_rate_bpm=72), mode="B")
    assert coarse.report.mode == "escalate"
    plain = run_pipeline(generate_synthetic_ecg(heart_rate_bpm=72), mode="A")
    assert "photo_coarse" not in plain.findings.codes() and plain.measurements.intervals.qrs_ms is not None


def test_coarse_scan_is_not_handed_to_the_readers(monkeypatch, tmp_path):
    """D170: a coarse scanner read stays with the scanner even when D144 would doubt its scale."""
    import cardiolens.telegram.analyze as A

    class Cal:
        confidence = 0.0

    class Res:
        status, warnings, calibration, artifacts = "needs_confirmation", ["LOW_RESOLUTION_COARSE", "SPEED_UNCERTAIN", "RHYTHM_INCONSISTENT"], Cal(), {}

    sig = _coarse(heart_rate_bpm=72)
    import ecgscan.contract.cardiolens_adapter as AD
    import ecgscan.pipeline as P
    monkeypatch.setattr(P, "scan", lambda image, **kw: Res())
    monkeypatch.setattr(AD, "to_signal_representation", lambda r: sig)
    monkeypatch.setattr(A, "digitize_auto_to_signal", lambda p: (_ for _ in ()).throw(AssertionError("readers must not run")))
    photo = tmp_path / "p.png"; photo.write_bytes(b"\x89PNG")
    assert A.digitize_photo(photo) is sig


def test_coarse_photo_small_st_is_not_called():
    """A 1-mm shift is three pixels at 3 px/mm: below the raised thresholds, not reported."""
    res = run_pipeline(_coarse(heart_rate_bpm=72, st_elevation_uv=120, st_leads=["II", "III", "aVF"]), mode="A")
    assert not any(f.group == "ischemia" for f in res.findings.findings)
    plain = run_pipeline(generate_synthetic_ecg(heart_rate_bpm=72, st_elevation_uv=120, st_leads=["II", "III", "aVF"]), mode="A")
    assert "st_elevation" in plain.findings.codes()        # the same ECG at full scale is called


def test_a_page_photographed_sideways_is_refused_with_the_turn_advice(tmp_path):
    """D171: the scanner refuses the layout of a tall photo; the readers used to read it as a
    12x1 strip (time running down the page). Now it is refused with the advice to turn it."""
    import cv2
    import pytest

    from cardiolens.layer1_ingestion.digitize import render_ecg_page
    from cardiolens.telegram.analyze import digitize_photo

    png = tmp_path / "p.png"
    render_ecg_page(generate_synthetic_ecg(heart_rate_bpm=72, seed=5), png, px_per_mm=10, calibration_pulse=True)
    cv2.imwrite(str(tmp_path / "rot.png"), cv2.rotate(cv2.imread(str(png)), cv2.ROTATE_90_CLOCKWISE))
    with pytest.raises(ValueError, match="Поверните"):
        digitize_photo(tmp_path / "rot.png")


def test_coarse_scan_of_a_device_screen_goes_to_the_screen_readers(monkeypatch, tmp_path):
    """D172: the coarse estimator took a screen's lattice for a 5-mm grid (a 10-s limb page:
    tiles voted a third of the lattice, SD-074); the route hands such a photo to the screen
    readers, which read it whole."""
    import cardiolens.telegram.analyze as A
    from cardiolens.layer1_ingestion.screen import LIMB_6, render_device_screen

    class Cal:
        confidence = 0.0

    class Res:
        status, warnings, calibration, artifacts = "needs_confirmation", ["LOW_RESOLUTION_COARSE"], Cal(), {}

    import ecgscan.contract.cardiolens_adapter as AD
    import ecgscan.pipeline as P
    monkeypatch.setattr(P, "scan", lambda image, **kw: Res())
    monkeypatch.setattr(AD, "to_signal_representation", lambda r: _coarse(heart_rate_bpm=72))
    page = render_device_screen(generate_synthetic_ecg(heart_rate_bpm=80, duration_s=10.0, seed=5), tmp_path / "limb.png", leads=LIMB_6)
    sig = A.digitize_photo(page)
    assert any(n.startswith("device screen photo") for n in sig.provenance.notes)
    assert not any(n.startswith("coarse:") for n in sig.provenance.notes)


def test_unreliable_photo_numbers_are_not_printed_in_the_report():
    """D178: the PDF printed ЧСС 75, PR 34, axis −122 under a photo_unreliable record whose
    narrative said no measurement could be given."""
    from cardiolens.contracts.findings import Finding
    from cardiolens.outputs.pdf_report import measurement_line

    r = run_pipeline(generate_synthetic_ecg(heart_rate_bpm=72, seed=3), mode="A")
    assert measurement_line(r).startswith("ЧСС: ")
    r.findings.findings.append(Finding(code="photo_unreliable", label_ru="x", label_uz="x", confidence=0.9,
                                       group="quality"))
    line = measurement_line(r)
    assert "ЧСС" not in line and "не приводятся" in line


def test_paper_scale_corrects_the_readers_record():
    """D179: the CardioLens readers assume 25 mm/s and 10 mm/mV; the user's 50 / 20 halve the
    time axis and the amplitudes; a gain the readers took from the calibration pulse stays."""
    import numpy as np

    from cardiolens.telegram.analyze import apply_paper_scale

    sig = generate_synthetic_ecg(heart_rate_bpm=60, seed=4)
    out = apply_paper_scale(sig, 50.0, 20.0)
    assert out.sampling_rate_hz == 2 * sig.sampling_rate_hz and out.duration_s == sig.duration_s / 2
    assert np.allclose(out.signal, sig.signal / 2)
    assert run_pipeline(out).measurements.heart_rate_bpm == pytest.approx(120, rel=0.05)
    assert any(n.startswith("scale given by the user: 50 mm/s, 20 mm/mV") for n in out.provenance.notes)
    pulsed = sig.model_copy(update={"provenance": sig.provenance.model_copy(
        update={"notes": ["calibration: {'pulse_found': True, 'mm_per_mv': 20.0}"]})})
    assert np.allclose(apply_paper_scale(pulsed, None, 20.0).signal, sig.signal)
    same = apply_paper_scale(sig, 25.0, 10.0)       # nothing to correct; the note says the scale was given (D443)
    assert np.array_equal(same.signal, sig.signal) and same.sampling_rate_hz == sig.sampling_rate_hz
    assert apply_paper_scale(sig, None, None) is sig
