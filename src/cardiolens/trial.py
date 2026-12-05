"""D398: the clinic trial — a de-identified copy of the clinic's photos and digital originals, and a report.

    python -m cardiolens.trial deid IN OUT     # IN: the clinic's folder with manifest.csv; OUT: the copy we work on
    python -m cardiolens.trial run OUT         # OUT/_report/report.md and rows.jsonl

IN/manifest.csv (one row per record, UTF-8, comma-separated):
    id        record number, digits only (001, 2, 17)
    photos    photo file names in IN, ``;``-separated (several parts or pages of one record)
    original  the digital original of the same recording in IN (.dcm, .scp, .xml GE MUSE, .edf, .hea WFDB, .csv),
              optional
    split     ``check`` (final numbers, never used to tune anything) or ``tune``
    device, phone   free short text (model names), optional
    ref       the doctor's conclusion as categories from REF, ``;``-separated, optional
    age, sex  optional (``male`` / ``female``); never taken from the files
    csv_fs, csv_unit   only for a CSV original (rate in Hz; ``uv`` or ``mv``)

The copy keeps nothing that names the patient: photos are re-saved as PNG without EXIF (GPS, time, phone), the
original becomes signal only (leads, rate, microvolts) — names, IDs, birth dates and addresses in the file are never
read into it; original file names are not kept. What the photo itself shows (the printed header) is the clinic's to
cover before shooting. The report holds numbers and record numbers only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np

from ecgscan.contract.models import STANDARD_LEADS

PHOTO_GATES = frozenset({"photo_unreliable", "no_ecg_signal", "amplitude_implausible"})   # = telegram.analyze

REF = {
    "SR": {"sinus_rhythm", "sinus_arrhythmia"},
    "SB": {"sinus_bradycardia"},
    "STACH": {"sinus_tachycardia"},
    "AF": {"atrial_fibrillation", "possible_atrial_fibrillation"},
    "AFL": {"atrial_flutter"},
    "PAC": {"supraventricular_ectopy", "atrial_bigeminy", "atrial_trigeminy"},
    "PVC": {"ventricular_ectopy", "ventricular_bigeminy", "ventricular_trigeminy", "ventricular_couplets"},
    "AVB1": {"first_degree_av_block"},
    "AVB2": {"second_degree_av_block_mobitz1", "probable_av_block_2to1"},
    "AVB3": {"complete_av_block"},
    "LBBB": {"lbbb"},
    "RBBB": {"rbbb", "incomplete_rbbb"},
    "STE": {"st_elevation", "st_elevation_any", "st_elevation_nonspecific"},
    "STD": {"st_depression", "st_depression_minor"},
    "LVH": {"lvh", "lvh_probable"},
    "PACED": {"paced_rhythm"},
    "OTHER": set(),
}
SPLITS = ("check", "tune")
ORIGINALS = (".dcm", ".scp", ".xml", ".edf", ".bdf", ".hea", ".csv")
INTERVALS = ("rr_ms", "pr_ms", "qrs_ms", "qt_ms")
DISHONEST_MS = 20.0                  # scanner TZ: an error above 20 ms not marked as doubtful
_ID = re.compile(r"^\d{1,6}$")
_SEX = {"": None, "male": "male", "female": "female", "m": "male", "f": "female"}


def _split_list(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(";") if x.strip()]


def read_manifest(path: Path) -> list[dict]:
    """The rows, checked: a bad id, split, ref category or sex stops everything (nothing half-copied)."""
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as fh:
        first = fh.readline()
        fh.seek(0)
        first = first.removeprefix("\ufeff")
        delim = ";" if ";" in first and "," not in first else ","   # Excel in a Russian / Uzbek locale writes ";"
        for n, r in enumerate(csv.DictReader(fh, delimiter=delim), start=2):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            rid = r.get("id", "")
            if not _ID.match(rid):
                raise ValueError(f"manifest line {n}: id must be digits only (1-6), got {rid!r}")
            if int(rid) in seen:
                raise ValueError(f"manifest line {n}: id {rid} repeats")
            seen.add(int(rid))
            if r.get("split") not in SPLITS:
                raise ValueError(f"manifest line {n}: split must be check or tune")
            bad = [c for c in _split_list(r.get("ref")) if c not in REF]
            if bad:
                raise ValueError(f"manifest line {n}: unknown ref {bad}; allowed: {', '.join(REF)}")
            if r.get("sex", "").lower() not in _SEX:
                raise ValueError(f"manifest line {n}: sex must be male or female")
            if not _split_list(r.get("photos")):
                raise ValueError(f"manifest line {n}: no photos")
            rows.append(r)
    if not rows:
        raise ValueError("manifest is empty")
    return rows


def _age(r: dict) -> float | None:
    try:
        return float(r["age"]) if r.get("age") else None
    except ValueError as e:
        raise ValueError(f"record {r['id']}: age must be a number") from e


def clean_photo(src: Path):
    """The picture upright, with no metadata (EXIF, XMP, ICC, text chunks): a fresh RGB image. HEIC is read; a PDF
    is refused (a device PDF prints the patient's name in the page and carries it in the file)."""
    from PIL import Image, ImageOps

    head = src.read_bytes()[:16]
    if head.startswith(b"%PDF"):
        raise ValueError("PDF is not taken — photograph or scan the page with the name covered")
    if head[4:8] == b"ftyp":
        import pillow_heif

        pillow_heif.register_heif_opener()
    with Image.open(src) as im:
        clean = ImageOps.exif_transpose(im).convert("RGB")
    out = Image.new("RGB", clean.size)
    out.paste(clean)                    # a fresh image: no info dict, no EXIF, no ICC text
    return out


def deid_photo(src: Path, dst: Path) -> None:
    clean_photo(src).save(dst, format="PNG")


def _standard(name: str) -> str | None:
    """The standard lead a file's label names, or None: a label that is not one of the 12 leads (a CSV header can
    hold anything, a name too) is never copied."""
    key = name.strip().upper().replace(" ", "")
    return next((s for s in STANDARD_LEADS if s.upper() == key), None)


def read_original(src: Path, r: dict) -> tuple[np.ndarray, float, list[str]]:
    """(signal µV [leads, samples], rate, lead names) — the signal of the 12 standard leads only."""
    ext = src.suffix.lower()
    if ext == ".xml":
        from ecgscan.bench.real import read_muse_xml
        from ecgscan.bench.sources import derive_limb_leads

        leads, fs = read_muse_xml(src)
        if "I" in leads and "II" in leads:
            leads = {**derive_limb_leads(leads), **leads}
        pairs = [(_standard(n), v * 1000.0) for n, v in leads.items()]
    else:
        from cardiolens.layer1_ingestion import load

        kw = {}
        if ext == ".csv":
            kw = {"sampling_rate_hz": float(r["csv_fs"]), "unit": r.get("csv_unit") or "uv"}
        sig = load(src, **kw)
        fs = sig.sampling_rate_hz
        pairs = [(_standard(n), v) for n, v in zip(sig.lead_names, np.asarray(sig.signal), strict=True)]
    pairs = [(n, np.asarray(v, np.float32)) for n, v in pairs if n is not None]
    if not pairs:
        raise ValueError("no standard lead (I, II, ... V6) in the original")
    if len({len(v) for _, v in pairs}) != 1:
        raise ValueError("the leads of the original differ in length")
    return np.vstack([v for _, v in pairs]), float(fs), [n for n, _ in pairs]


def _check_files(src_dir: Path, r: dict) -> None:
    for name in [*_split_list(r["photos"]), *_split_list(r.get("original"))]:
        if not (src_dir / Path(name).name).is_file():
            raise ValueError(f"record {r['id']}: file not found in the folder")
    orig = _split_list(r.get("original"))
    if orig:
        o = src_dir / Path(orig[0]).name
        if o.suffix.lower() not in ORIGINALS:
            raise ValueError(f"record {r['id']}: original must be one of {', '.join(ORIGINALS)}")
        if o.suffix.lower() == ".hea" and not o.with_suffix(".dat").is_file():
            raise ValueError(f"record {r['id']}: the WFDB original needs its .dat next to the .hea")
        if o.suffix.lower() == ".csv":
            try:
                float(r.get("csv_fs") or "")
            except ValueError as e:
                raise ValueError(f"record {r['id']}: a CSV original needs csv_fs (Hz)") from e
    _age(r)


def deid(src_dir: Path, out_dir: Path) -> list[str]:
    """Copy IN to OUT de-identified; returns the record numbers copied. Every file is read and cleaned in memory
    before anything is written, the copy is made in a temporary folder and renamed to OUT only when complete: a bad
    file leaves no partial copy. Errors name the record and the photo's number, never the file's name."""
    import shutil
    import tempfile

    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir} is not empty — choose a new folder")
    rows = read_manifest(src_dir / "manifest.csv")
    for r in rows:
        _check_files(src_dir, r)
    done = []
    for r in rows:
        photos = []
        for k, name in enumerate(_split_list(r["photos"]), start=1):
            try:
                photos.append(clean_photo(src_dir / Path(name).name))
            except ValueError as e:
                raise ValueError(f"record {r['id']}: photo {k}: {e}") from None
            except Exception as e:
                raise ValueError(f"record {r['id']}: photo {k} not readable ({type(e).__name__})") from None
        orig = None
        if _split_list(r.get("original")):
            try:
                orig = read_original(src_dir / Path(_split_list(r["original"])[0]).name, r)
            except ValueError as e:
                msg = str(e) if str(e).startswith(("no standard lead", "the leads of")) else "not readable"
                raise ValueError(f"record {r['id']}: original {msg} (ValueError)") from None
            except Exception as e:
                raise ValueError(f"record {r['id']}: original not readable ({type(e).__name__})") from None
        done.append((r, photos, orig))
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".deid_", dir=out_dir.parent))
    try:
        keep = ("id", "split", "device", "phone", "ref", "age", "sex")
        out_rows = []
        for r, photos, orig in done:
            d = tmp / r["id"]
            d.mkdir()
            for k, im in enumerate(photos, start=1):
                im.save(d / f"photo_{k}.png", format="PNG")
            if orig is not None:
                x, fs, names = orig
                np.savez_compressed(d / "orig.npz", signal=x, fs=fs, leads=np.array(names))
            out_rows.append({**{k: r.get(k, "") for k in keep}, "sex": _SEX[r.get("sex", "").lower()] or "",
                             "photos": ";".join(f"photo_{k}.png" for k in range(1, len(photos) + 1)),
                             "original": "orig.npz" if orig is not None else ""})
        with (tmp / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=[*keep, "photos", "original"])
            w.writeheader()
            w.writerows(out_rows)
        if out_dir.exists():
            out_dir.rmdir()
        tmp.rename(out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return [r["id"] for r in out_rows]


def rhythm_group(codes: set[str]) -> str:
    if "paced_rhythm" in codes:
        return "paced"
    if codes & (REF["AF"] | REF["AFL"]):
        return "af_flutter"
    if any(c.startswith("sinus_") and c != "sinus_pause" for c in codes):
        return "sinus"
    return "other"


def summary(res) -> dict:
    """The numbers of one pipeline result."""
    m, codes = res.measurements, set(res.findings.codes())
    hr = m.heart_rate_bpm
    notes = res.signal.provenance.notes or []
    gated = bool(codes & PHOTO_GATES)    # the site says such a photo is not readable / not reliable (D139)
    flagged = gated or any("status=needs_confirmation" in n for n in notes)
    return {"hr": hr, "rr_ms": 60000.0 / hr if hr else None, "pr_ms": m.intervals.pr_ms, "qrs_ms": m.intervals.qrs_ms,
            "qt_ms": m.intervals.qt_ms, "qtc_ms": m.intervals.qtc_bazett_ms, "codes": sorted(codes),
            "alerts": sorted({a.code for a in res.safety.alerts}), "rhythm": rhythm_group(codes), "flagged": flagged,
            "gated": gated,
            "confidence": res.signal.provenance.confidence}


def _patient(r: dict, patient=None):
    """The table's age and sex over what the record already has (a photo's header may give the age)."""
    from cardiolens.contracts.signal import Patient

    p = patient.model_copy() if patient is not None else Patient()
    if r.get("age"):
        p.age_years = float(r["age"])
    if r.get("sex"):
        p.sex = r["sex"]
    return p


def run_one(d: Path, r: dict) -> dict:
    from cardiolens.contracts.signal import SignalRepresentation
    from cardiolens.layer6_interpret.stub import StubProvider
    from cardiolens.pipeline import run_pipeline
    from cardiolens.telegram.analyze import digitize_photos

    row: dict = {"id": r["id"], "split": r["split"], "device": r.get("device", ""), "phone": r.get("phone", ""),
                 "ref": _split_list(r.get("ref")), "n_photos": len(_split_list(r["photos"]))}
    patient = _patient(r)
    t0 = time.monotonic()
    try:
        sig = digitize_photos([d / p for p in _split_list(r["photos"])])
        sig.patient = patient = _patient(r, sig.patient)
        row["photo"] = summary(run_pipeline(sig, mode="A", provider=StubProvider()))
    except ValueError as e:
        row["refused"] = str(e).split(". ")[0][:160]
    except Exception as e:  # a crash on a clinic photo is data for the report, not the end of the run
        row["refused"] = f"error {type(e).__name__}"
    row["seconds"] = round(time.monotonic() - t0, 2)
    if r.get("original"):
        try:       # the same patient as the photo got (its header's age when the table has none): a difference
            z = np.load(d / r["original"], allow_pickle=False)     # in age-dependent findings is not the scan's
            x, fs, leads = z["signal"], float(z["fs"]), [str(v) for v in z["leads"]]
            sig = SignalRepresentation(signal=x, sampling_rate_hz=fs, lead_names=leads, duration_s=x.shape[1] / fs,
                                       source="trial-original", patient=patient.model_copy())
            row["original"] = summary(run_pipeline(sig, mode="A", provider=StubProvider()))
        except Exception as e:  # one original that fails is counted, not the end of the run
            row["original_error"] = type(e).__name__
    return row


def warm_up() -> None:
    """One synthetic page read and analysed before the first record: the models load once here, so the first record's
    time is not a cold start (the site is warm)."""
    import tempfile

    from cardiolens.layer1_ingestion import generate_synthetic_ecg
    from cardiolens.layer1_ingestion.digitize import render_ecg_page

    with tempfile.TemporaryDirectory() as t:
        page = Path(t) / "warm.png"
        render_ecg_page(generate_synthetic_ecg(heart_rate_bpm=70, seed=1), page, px_per_mm=10, calibration_pulse=True)
        run_one(Path(t), {"id": "0", "split": "tune", "photos": "warm.png"})


def compare(row: dict) -> dict:
    """Photo against original: interval errors, dishonest errors, rhythm / findings / alerts agreement."""
    p, o = row.get("photo"), row.get("original")
    if not p or not o:
        return {}
    out: dict = {"err": {}, "dishonest": []}
    for k in INTERVALS:
        if p.get(k) is not None and o.get(k) is not None:
            e = float(p[k]) - float(o[k])
            out["err"][k] = e
            if abs(e) > DISHONEST_MS and not p["flagged"]:
                out["dishonest"].append(k)
    pc, oc = set(p["codes"]), set(o["codes"])
    out["rhythm_same"] = p["rhythm"] == o["rhythm"]
    out["findings"] = {c: [bool(pc & s), bool(oc & s)] for c, s in REF.items() if s and (pc & s or oc & s)}
    out["alerts_same"] = p["alerts"] == o["alerts"]
    return out


def _pct(a: int, b: int) -> str:
    return f"{a} / {b}" + (f" ({100 * a / b:.0f} %)" if b else "")


def report(rows: list[dict]) -> str:
    lines = ["# Испытание: снимки клиники (D398)", "",
             ("Только числа и номера записей. `check` — окончательные числа (на них ничего не настраивается); "
             "`tune` — для настройки."), ""]
    for split in SPLITS:
        rs = [r for r in rows if r["split"] == split]
        if not rs:
            continue
        read = [r for r in rs if "photo" in r]
        gated = sum(r["photo"].get("gated", False) for r in read)
        lines += [f"## {split}: {len(rs)} записей", "",
                  (f"- Прочитано снимков: {_pct(len(read), len(rs))}; из них сайт назвал нечитаемыми или "
                   f"ненадёжными (шлюз): {gated}; с пометкой «проверьте» (шлюз или сканер): "
                   f"{sum(r['photo']['flagged'] for r in read)}."),
                  (f"- Время разбора, с: медиана {statistics.median([r['seconds'] for r in rs]):.1f}, "
                  f"больше 10 с — {sum(r['seconds'] > 10 for r in rs)} (ТЗ ≤ 10 с).")]
        reasons: dict[str, list[str]] = {}
        for r in rs:
            if "refused" in r:
                reasons.setdefault(r["refused"], []).append(r["id"])
        for reason, ids in sorted(reasons.items(), key=lambda t: -len(t[1])):
            lines.append(f"  - отказ ×{len(ids)} ({', '.join(ids)}): {reason}")
        oerr = [r["id"] for r in rs if "original_error" in r]
        if oerr:
            lines.append(f"  - оригинал не разобран ×{len(oerr)} ({', '.join(oerr)})")
        pairs = [(r, compare(r)) for r in read if "original" in r]
        if pairs:
            lines += ["", f"**Фото против цифрового оригинала** ({len(pairs)} пар; ошибка = фото − оригинал)", "",
                      "| интервал | n | среднее по модулю, мс | медиана, мс | > 20 мс без пометки |", "|---|---|---|---|---|"]
            for k in INTERVALS:
                es = [c["err"][k] for _, c in pairs if k in c["err"]]
                if es:
                    bad = [r["id"] for r, c in pairs if k in c["dishonest"]]
                    lines.append(f"| {k[:-3].upper()} | {len(es)} | {statistics.mean(map(abs, es)):.1f} | "
                                 f"{statistics.median(es):+.1f} | {len(bad)}{' (' + ', '.join(bad) + ')' if bad else ''} |")
            lines += ["", (f"- Ритм совпал: {_pct(sum(c['rhythm_same'] for _, c in pairs), len(pairs))}; "
                      f"критические тревоги совпали: {_pct(sum(c['alerts_same'] for _, c in pairs), len(pairs))}.")]
            diff = {}
            for r, c in pairs:
                for cat, (ph, og) in c["findings"].items():
                    if ph != og:
                        diff.setdefault(cat, []).append(f"{r['id']}{'+' if ph else '−'}")
            for cat, ids in sorted(diff.items()):
                lines.append(f"  - {cat}: по фото иначе, чем по оригиналу — {', '.join(ids)} (+ лишнее, − пропущено)")
        reffed = [r for r in rs if r["ref"]]
        if reffed:
            lines += ["", "**Против заключения врача**", "", ("| категория | у врача | найдено по фото | по оригиналу (из записей с оригиналом) | "
                      "по фото лишнее |"), "|---|---|---|---|---|"]
            for cat, s in REF.items():
                if not s:
                    continue
                has = [r for r in reffed if cat in r["ref"]]
                ph = sum(bool(set(r.get("photo", {}).get("codes", [])) & s) for r in has)
                og = [r for r in has if "original" in r]
                extra = sum(1 for r in reffed if cat not in r["ref"] and set(r.get("photo", {}).get("codes", [])) & s)
                ogs = f"{sum(bool(set(r['original']['codes']) & s) for r in og)} / {len(og)}" if og else "—"
                if has or extra:
                    lines.append(f"| {cat} | {len(has)} | {ph} / {len(has)} | {ogs} | {extra} |")
        lines.append("")
    return "\n".join(lines)


def run(out_dir: Path) -> Path:
    rows = []
    rep = out_dir / "_report"
    rep.mkdir(exist_ok=True)
    warm_up()
    with (rep / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in read_manifest(out_dir / "manifest.csv"):
            row = run_one(out_dir / r["id"], r)
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
    (rep / "report.md").write_text(report(rows), encoding="utf-8")
    return rep / "report.md"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m cardiolens.trial", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deid", help="de-identified copy of the clinic's folder")
    d.add_argument("src", type=Path)
    d.add_argument("out", type=Path)
    r = sub.add_parser("run", help="read every photo the site's way and write the report")
    r.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "deid":
        if a.out.resolve() == a.src.resolve():
            raise SystemExit("OUT must differ from IN")
        ids = deid(a.src, a.out)
        print(f"copied {len(ids)} records to {a.out}")
    else:
        print(f"report: {run(a.out)}")


if __name__ == "__main__":
    main()
