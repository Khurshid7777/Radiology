"""D423: a photo of six rows that may be 6x2 or 3x4 with three rhythm strips gets no conclusion: the leads' names depend on it."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import cardiolens.pipeline as pl
import cardiolens.telegram.analyze as an
from cardiolens.layer1_ingestion import generate_synthetic_ecg
from cardiolens.layer1_ingestion.strip import LAYOUT_OPEN_NOTE, SCALE_CONFLICT_NOTE


def _res(*warnings, status="needs_confirmation"):
    return NS(status=status, warnings=list(warnings), calibration=NS(confidence=1.0), reject_reasons=[], artifacts={}, header_ocr=None)


def test_only_the_open_pair_of_layouts_is_gated():
    assert an.layout_open(_res("LAYOUT_UNCERTAIN", "LAYOUT_TWO_WAYS"))
    assert not an.layout_open(_res("LAYOUT_UNCERTAIN"))
    assert not an.layout_open(_res("LAYOUT_TWO_WAYS", status="ok"))


@pytest.mark.parametrize(("warnings", "notes"), [
    (("LAYOUT_UNCERTAIN", "LAYOUT_TWO_WAYS"), [LAYOUT_OPEN_NOTE]),
    (("LAYOUT_UNCERTAIN", "LAYOUT_TWO_WAYS", "RHYTHM_INCONSISTENT"), [LAYOUT_OPEN_NOTE]),
    (("LAYOUT_UNCERTAIN", "LAYOUT_TWO_WAYS", "RHYTHM_INCONSISTENT", "SPEED_UNCERTAIN"), [LAYOUT_OPEN_NOTE, SCALE_CONFLICT_NOTE]),
    (("LAYOUT_UNCERTAIN",), []),
])
def test_the_photo_does_not_go_to_readers_that_guess_the_layout(monkeypatch, tmp_path, warnings, notes):
    import ecgscan.contract.cardiolens_adapter as ad
    sig = generate_synthetic_ecg(heart_rate_bpm=72)
    sig.provenance.digitized, sig.provenance.notes = True, []
    monkeypatch.setattr(an, "scan_keeping_overlay", lambda *a, **k: (_res(*warnings), None))
    monkeypatch.setattr(ad, "to_signal_representation", lambda r: sig)
    monkeypatch.setattr("cardiolens.feedback.quality.scanner_fields", lambda r: {})
    monkeypatch.setattr(an, "digitize_auto_to_signal", lambda *a, **k: pytest.fail("asked the readers"))
    out = an._digitize_photo(tmp_path / "x.png", ask_forms=False)
    assert out is sig and out.provenance.notes == notes


def test_the_doctor_is_told_why_and_sees_no_findings():
    sig = generate_synthetic_ecg(heart_rate_bpm=72)
    sig.provenance.digitized, sig.provenance.notes = True, [LAYOUT_OPEN_NOTE]
    res = pl.run_pipeline(sig, mode="A")
    f = res.findings.by_code("photo_unreliable")
    assert res.findings.codes() == {"photo_unreliable"} and not res.safety.alerts
    assert "6×2 или 3×4" in f.label_ru and f.label_ru.endswith(pl.RETAKE_TIPS["file"][0])
    assert "6×2 mi" in f.label_uz and f.label_uz.endswith(pl.RETAKE_TIPS["file"][1])


def test_the_code_is_in_the_contract_and_the_languages():
    from ecgscan.contract.models import WARNING_CODES

    schema = json.loads(Path("src/ecgscan/contract/scan_result.schema.json").read_text())
    assert "LAYOUT_TWO_WAYS" in WARNING_CODES and "LAYOUT_TWO_WAYS" in json.dumps(schema)
    for d in ("configs/scanner/i18n", "mobile/ecg_scanner/assets/i18n"):
        for lang in ("ru", "uz"):
            assert "6×2" in json.loads(Path(f"{d}/{lang}.json").read_text())["warning.LAYOUT_TWO_WAYS"]


def test_six_limb_leads_do_not_go_to_readers_that_name_them_v1_to_v6(monkeypatch, tmp_path):
    """20114: the scanner knew the sheet, the next reader showed aVF as V6 with Q waves and inverted T in "V1-V6"."""
    refused = _res(status="rejected")
    refused.reject_reasons = ["LAYOUT_UNKNOWN", "LIMB_LEADS_ONLY"]
    monkeypatch.setattr(an, "scan_keeping_overlay", lambda *a, **k: (refused, None))
    monkeypatch.setattr("cardiolens.feedback.quality.scanner_fields", lambda r: {})
    monkeypatch.setattr(an, "digitize_auto_to_signal", lambda *a, **k: pytest.fail("asked the readers"))
    with pytest.raises(an.ScannerRefusal, match="только шесть отведений от конечностей"):
        an._digitize_photo(tmp_path / "x.png", ask_forms=False)
    refused.reject_reasons = ["LAYOUT_UNKNOWN"]                  # any other unknown layout is still theirs to read
    sig = generate_synthetic_ecg(heart_rate_bpm=72)
    monkeypatch.setattr(an, "digitize_auto_to_signal", lambda *a, **k: sig)
    assert an._digitize_photo(tmp_path / "x.png", ask_forms=False) is sig


def _limbs(path, asked):
    refused = _res(status="rejected")
    refused.reject_reasons = ["LAYOUT_UNKNOWN", "LIMB_LEADS_ONLY"] if str(path) == asked[0] else ["LAYOUT_UNKNOWN"]
    asked[1].append(str(path))
    return refused, None


def test_a_small_copy_of_the_sheet_does_not_hide_the_six_limb_leads(monkeypatch, tmp_path):
    """A messenger's copy under 2000 px is enlarged first; the original, too small to tell, went on to the readers."""
    from contextlib import contextmanager

    import cardiolens.layer1_ingestion.image_prep as prep

    big, seen = str(tmp_path / "big.png"), []

    @contextmanager
    def prepared(path):
        yield big
    monkeypatch.setattr(prep, "prepared", prepared)
    monkeypatch.setattr(an, "scan_keeping_overlay", lambda scan, path, hints=None: _limbs(path, (big, seen)))
    monkeypatch.setattr("cardiolens.feedback.quality.scanner_fields", lambda r: {})
    monkeypatch.setattr(an, "_is_device_screen", lambda p: False)
    monkeypatch.setattr(an, "digitize_auto_to_signal", lambda *a, **k: pytest.fail("asked the readers"))
    with pytest.raises(an.ScannerRefusal, match="только шесть отведений от конечностей"):
        an.digitize_photo(tmp_path / "x.png")
    assert seen == [big]


def test_a_devices_page_of_limb_leads_is_still_read_by_the_screen_readers(monkeypatch, tmp_path):
    """TeleECG shows I-aVF and V1-V6 on two pages, and two photos make one record (D123)."""
    sig, path = generate_synthetic_ecg(heart_rate_bpm=72), str(tmp_path / "x.png")
    monkeypatch.setattr(an, "scan_keeping_overlay", lambda scan, p, hints=None: _limbs(p, (path, [])))
    monkeypatch.setattr("cardiolens.feedback.quality.scanner_fields", lambda r: {})
    monkeypatch.setattr(an, "_is_device_screen", lambda p: True)
    monkeypatch.setattr(an, "digitize_auto_to_signal", lambda *a, **k: sig)
    assert an._digitize_photo(path, ask_forms=False) is sig
