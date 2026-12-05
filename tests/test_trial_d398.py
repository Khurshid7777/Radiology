"""D398: the clinic trial — de-identified copy (no EXIF, signal-only original, no source names) and the report."""
import csv
import json

import numpy as np
import pytest

from cardiolens import trial
from cardiolens.layer1_ingestion import generate_synthetic_ecg
from cardiolens.layer1_ingestion.digitize import render_ecg_page

HEAD = ["id", "photos", "original", "split", "device", "phone", "ref", "age", "sex", "csv_fs", "csv_unit", "name"]


def _manifest(folder, rows):
    with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HEAD)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HEAD})


def _jpeg_with_exif(path, size=(300, 200)):
    from PIL import Image

    im = Image.new("RGB", size, (240, 200, 200))
    ex = Image.Exif()
    ex[0x010F] = "PhoneMaker"            # Make
    ex[0x0110] = "PhoneModel"            # Model
    ex[0x0132] = "2026:12:05 10:00:00"   # DateTime
    ex[0x0112] = 6                       # Orientation: turned 90°
    im.save(path, format="JPEG", exif=ex.tobytes())


def _wfdb(folder, stem, sig, comments):
    import wfdb

    x = (sig.signal.T / 1000.0).astype(np.float64)
    wfdb.wrsamp(stem, fs=int(sig.sampling_rate_hz), units=["mV"] * x.shape[1], sig_name=list(sig.lead_names),
                p_signal=x, fmt=["16"] * x.shape[1], write_dir=str(folder), comments=comments)


@pytest.mark.parametrize("bad, msg", [
    ({"id": "A12"}, "digits only"),
    ({"id": "1", "split": "train"}, "split"),
    ({"id": "1", "ref": "SR;MI"}, "unknown ref"),
    ({"id": "1", "sex": "x"}, "sex"),
    ({"id": "1", "photos": ""}, "no photos"),
])
def test_manifest_is_checked(tmp_path, bad, msg):
    _manifest(tmp_path, [{"id": "1", "photos": "a.jpg", "split": "check", **bad}])
    with pytest.raises(ValueError, match=msg):
        trial.read_manifest(tmp_path / "manifest.csv")


def test_manifest_repeated_id(tmp_path):
    _manifest(tmp_path, [{"id": "1", "photos": "a.jpg", "split": "check"}, {"id": "1", "photos": "b.jpg", "split": "tune"}])
    with pytest.raises(ValueError, match="repeats"):
        trial.read_manifest(tmp_path / "manifest.csv")


def test_deid_strips_exif_names_and_patient_fields(tmp_path):
    src, out = tmp_path / "clinic", tmp_path / "copy"
    src.mkdir()
    _jpeg_with_exif(src / "IvanovII_2026-12-05.jpg")
    sig = generate_synthetic_ecg(heart_rate_bpm=70, seed=2)
    _wfdb(src, "IvanovII", sig, ["Name: Ivanov Ivan", "Age: 61", "Sex: M", "ID: 123456"])
    _manifest(src, [{"id": "007", "photos": "IvanovII_2026-12-05.jpg", "original": "IvanovII.hea", "split": "check",
                     "ref": "SR;LVH", "age": "61", "sex": "M", "name": "Ivanov Ivan"}])
    assert trial.deid(src, out) == ["007"]
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == ["007/orig.npz", "007/photo_1.png", "manifest.csv"]
    from PIL import Image

    with Image.open(out / "007/photo_1.png") as im:
        assert im.size == (200, 300)                          # the EXIF turn applied
        assert not im.getexif() and not {k for k in im.info if k not in ("dpi",)}
    z = np.load(out / "007/orig.npz", allow_pickle=False)
    assert set(z.files) == {"signal", "fs", "leads"} and z["signal"].shape[0] == 12
    text = (out / "manifest.csv").read_text(encoding="utf-8") + (out / "007/photo_1.png").read_bytes().decode("latin-1")
    for leak in ("Ivanov", "123456", "PhoneMaker", "PhoneModel", "2026:12:05", "IvanovII"):
        assert leak not in text
    row = trial.read_manifest(out / "manifest.csv")[0]
    assert row["sex"] == "male" and row["ref"] == "SR;LVH" and "name" not in row


def test_deid_refuses_pdf_and_missing_files_before_writing(tmp_path):
    src, out = tmp_path / "clinic", tmp_path / "copy"
    src.mkdir()
    _jpeg_with_exif(src / "good.jpg")
    (src / "a.pdf").write_bytes(b"%PDF-1.4 Ivanov")
    _manifest(src, [{"id": "1", "photos": "good.jpg", "split": "tune"}, {"id": "2", "photos": "a.pdf", "split": "tune"}])
    with pytest.raises(ValueError, match="record 2: photo 1: PDF"):
        trial.deid(src, out)
    assert not out.exists() and not list(tmp_path.glob(".deid_*"))     # no partial copy of record 1
    (src / "bad.jpg").write_bytes(b"\xff\xd8\xff\xe0 Ivanov broken")
    _manifest(src, [{"id": "1", "photos": "bad.jpg", "split": "tune"}])
    with pytest.raises(ValueError, match=r"record 1: photo 1 not readable") as e:
        trial.deid(src, out)
    assert "bad.jpg" not in str(e.value) and not out.exists()
    _manifest(src, [{"id": "1", "photos": "missing.jpg", "split": "tune"}])
    with pytest.raises(ValueError, match="not found"):
        trial.deid(src, tmp_path / "copy2")
    assert not (tmp_path / "copy2").exists()


def test_compare_marks_dishonest_errors_only_without_a_flag():
    base = {"rr_ms": 1000.0, "pr_ms": 160.0, "qrs_ms": 90.0, "qt_ms": 400.0, "codes": ["sinus_rhythm"], "alerts": [],
            "rhythm": "sinus", "flagged": False}
    photo = {**base, "qrs_ms": 120.0, "codes": ["sinus_rhythm", "lbbb"]}
    c = trial.compare({"photo": photo, "original": base})
    assert c["err"]["qrs_ms"] == 30.0 and c["dishonest"] == ["qrs_ms"] and c["rhythm_same"]
    assert c["findings"]["LBBB"] == [True, False]
    assert trial.compare({"photo": {**photo, "flagged": True}, "original": base})["dishonest"] == []
    assert trial.compare({"photo": photo}) == {}


def test_rhythm_group():
    assert trial.rhythm_group({"sinus_rhythm", "lvh"}) == "sinus"
    assert trial.rhythm_group({"possible_atrial_fibrillation"}) == "af_flutter"
    assert trial.rhythm_group({"paced_rhythm", "atrial_fibrillation"}) == "paced"
    assert trial.rhythm_group({"sinus_pause"}) == "other"


def test_run_reads_the_photo_the_site_way_and_reports_numbers_only(tmp_path):
    src, out = tmp_path / "clinic", tmp_path / "copy"
    src.mkdir()
    sig = generate_synthetic_ecg(heart_rate_bpm=72, seed=5)
    render_ecg_page(sig, src / "p.png", px_per_mm=10, calibration_pulse=True)
    _wfdb(src, "orig", sig, [])
    from PIL import Image

    Image.new("RGB", (400, 300), (255, 255, 255)).save(src / "blank.png")
    _manifest(src, [{"id": "1", "photos": "p.png", "original": "orig.hea", "split": "check", "ref": "SR", "age": "50"},
                    {"id": "2", "photos": "blank.png", "split": "tune"}])
    trial.deid(src, out)
    rep = trial.run(out)
    rows = [json.loads(x) for x in (out / "_report/rows.jsonl").read_text().splitlines()]
    one = rows[0]
    assert "photo" in one and "original" in one, one.get("refused")
    assert abs(one["photo"]["hr"] - one["original"]["hr"]) <= 5
    assert "refused" in rows[1]
    text = rep.read_text(encoding="utf-8")
    assert "## check: 1 записей" in text and "## tune: 1 записей" in text and "Прочитано снимков: 1 / 1" in text
    assert "| SR | 1 | 1 / 1 | 1 / 1 |" in text and "p.png" not in text and "orig" not in text


def test_deid_keeps_standard_leads_only_and_reads_semicolon_tables(tmp_path):
    src, out = tmp_path / "clinic", tmp_path / "copy"
    src.mkdir()
    _jpeg_with_exif(src / "a.jpg")
    t = np.arange(2500) / 500.0
    rows = "\n".join(f"{100 * np.sin(2 * np.pi * x):.1f},{50 * np.cos(2 * np.pi * x):.1f}" for x in t)
    (src / "a.csv").write_text("Ivanov Ivan 1980,II\n" + rows + "\n", encoding="utf-8")
    (src / "manifest.csv").write_text("id;photos;original;split;csv_fs;csv_unit\n1;a.jpg;a.csv;check;500;uv\n",
                                      encoding="utf-8-sig")
    trial.deid(src, out)
    z = np.load(out / "1/orig.npz", allow_pickle=False)
    assert [str(v) for v in z["leads"]] == ["II"] and z["signal"].shape == (1, 2500)
    with pytest.raises(ValueError, match="not empty"):
        trial.deid(src, out)


def test_ids_7_and_007_are_the_same_record(tmp_path):
    _manifest(tmp_path, [{"id": "7", "photos": "a.jpg", "split": "check"}, {"id": "007", "photos": "b.jpg", "split": "tune"}])
    with pytest.raises(ValueError, match="repeats"):
        trial.read_manifest(tmp_path / "manifest.csv")


def test_site_gates_count_as_flagged():
    from types import SimpleNamespace

    from cardiolens.contracts.features import Measurements
    from cardiolens.contracts.findings import Finding, FindingSet

    res = SimpleNamespace(measurements=Measurements(heart_rate_bpm=60.0),
                          findings=FindingSet(findings=[Finding(code="no_ecg_signal", group="quality", label_ru="x",
                                                                label_uz="x", confidence=0.9)]),
                          signal=SimpleNamespace(provenance=SimpleNamespace(notes=[], confidence=0.5)),
                          safety=SimpleNamespace(alerts=[]))
    s = trial.summary(res)
    assert s["gated"] and s["flagged"] and s["rr_ms"] == 1000.0
