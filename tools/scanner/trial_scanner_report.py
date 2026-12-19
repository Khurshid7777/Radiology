"""SD-201: the scanner's report on the core's de-identified clinic trial folder (D398): numbers only, no photo, no name.

    .venv/bin/python tools/scanner/trial_scanner_report.py OUT        # OUT = the folder ``python -m cardiolens.trial deid`` wrote

Reads OUT/manifest.csv (id, split, device, phone, ref, photos, original), OUT/<id>/photo_k.png and OUT/<id>/orig.npz (signal in microvolts
[leads, samples], rate, lead names). A record with one photo and a digital original is scanned; where the printed sheet starts in the
original's record is found by correlation (the scanner does not know it); the truth is cut by the layout the scanner chose; then the bench
metrics are computed (r, SNR100, error of the ST level, drift / step / f waves on the truth and on the output, the ST-reliability verdict).
Writes OUT/_report/scanner_report.md and scanner_rows.jsonl. ``check`` and ``tune`` are reported apart: final numbers are the ``check`` ones.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ecgscan.bench.cases import Case, bench_config
from ecgscan.bench.digitizers import DigitizerRun
from ecgscan.bench.metrics import clinical_measurements, score_case, truth_scan_result
from ecgscan.bench.render import PageGT, TraceGT, resample_to
from ecgscan.layout import get_layout

FS = 500.0
MAX_OFFSET_S = 12.0
KEEP = ("status", "reject_reasons", "elapsed_s", "r_median", "snr_median", "snr100_median", "st_err_median_uv", "st_abs_median_uv",
        "fwave_r_median", "fwave_slope_median", "fwave_rms_truth_uv", "fwave_rms_out_uv", "st_reliable", "st_scatter_uv",
        "coverage_med", "st_reasons", "warnings", "artifacts", "artifacts_truth", "artifact_codes", "interval_err_ms")


def read_manifest(out: Path) -> list[dict]:
    with (out / "manifest.csv").open(encoding="utf-8", newline="") as fh:
        return [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(fh)]


def find_offset(orig_mv: np.ndarray, fs_orig: float, out_mv: np.ndarray, start_s: float) -> float:
    """Where (s) the printed sheet starts in the original: the lag that makes the output trace (which starts ``start_s`` into the sheet)
    match the original best, by normalised cross-correlation over lags 0..MAX_OFFSET_S."""
    from scipy.signal import correlate

    o = resample_to(orig_mv, fs_orig, FS)
    t = np.nan_to_num(np.asarray(out_mv, dtype=np.float64), nan=0.0)
    if t.size < 50 or o.size < t.size:
        return 0.0
    t = (t - t.mean()) / (t.std() + 1e-9)
    o = (o - o.mean()) / (o.std() + 1e-9)
    c = correlate(o, t, mode="valid", method="fft")
    lags = np.arange(c.size)
    ok = (lags >= int(start_s * FS)) & (lags <= int((MAX_OFFSET_S + start_s) * FS))
    if not ok.any():
        return 0.0
    k = int(np.argmax(np.where(ok, c, -np.inf)))
    return max(0.0, k / FS - start_s)


def build_case(res, orig: dict, row: dict, photo: Path) -> Case | None:
    lay = get_layout(res.layout.name) if res.layout.name else None
    if lay is None:
        return None
    sig = {name: resample_to(orig["signal"][i] / 1000.0, orig["fs"], FS) for i, name in enumerate(orig["leads"])}
    ref = next(((n, t) for n, t in [(t.lead, t) for t in res.rhythm] if n in sig), None)
    if ref is None:
        ref = next(((n, t) for n, t in res.leads.items() if n in sig), None)
    if ref is None:
        return None
    lead, tr = ref
    offset = find_offset(orig["signal"][list(orig["leads"]).index(lead)] / 1000.0, orig["fs"],
                         np.array([np.nan if v is None else v for v in tr.samples_mv]), tr.start_s)
    i0 = int(round(offset * FS))
    traces = []
    for ld, (t0, t1) in lay.lead_windows().items():
        if ld in sig and len(sig[ld]) >= i0 + int(t1 * FS):
            traces.append(TraceGT(ld, "panel", t0, sig[ld][i0 + int(t0 * FS): i0 + int(t1 * FS)], 0.0, 0.0))
    for ld in lay.rhythm:
        if ld in sig and len(sig[ld]) >= i0 + int(lay.record_s * FS):
            traces.append(TraceGT(ld, "rhythm", 0.0, sig[ld][i0: i0 + int(lay.record_s * FS)], 0.0, 0.0))
    if not traces:
        return None
    truth = PageGT(layout=lay.name, speed_mm_s=25.0, gain_mm_mv=10.0, px_per_mm=0.0, fs=FS, width_px=0, height_px=0,
                   header_box_px=None, traces=traces)
    cid = f"{row['id']}"
    return Case(cid, "trial", photo, truth, {"case_id": cid, "slice": "trial", "layout": lay.name, "source": {"id": cid},
                                             "assumed": {"offset_s": round(offset, 3)}, "true_px_per_mm": None})


def run_record(out: Path, row: dict) -> dict:
    from ecgscan.pipeline import scan

    rec = {"id": row["id"], "split": row.get("split", ""), "device": row.get("device", ""), "phone": row.get("phone", ""),
           "ref": [x for x in row.get("ref", "").split(";") if x]}
    photos = [p for p in row.get("photos", "").split(";") if p]
    if len(photos) != 1:
        return {**rec, "skipped": "several photos"}
    if not row.get("original"):
        return {**rec, "skipped": "no original"}
    d = out / row["id"]
    t0 = time.perf_counter()
    try:
        res = scan(str(d / photos[0]))
    except Exception as e:
        return {**rec, "error": type(e).__name__, "seconds": round(time.perf_counter() - t0, 2)}
    secs = time.perf_counter() - t0
    if res.status == "rejected":
        return {**rec, "status": "rejected", "reject_reasons": list(res.reject_reasons), "seconds": round(secs, 2)}
    z = np.load(d / row["original"], allow_pickle=False)
    orig = {"signal": z["signal"].astype(np.float64), "fs": float(z["fs"]), "leads": [str(v) for v in z["leads"]]}
    case = build_case(res, orig, row, d / photos[0])
    if case is None:
        return {**rec, "status": res.status, "skipped": "no layout or no common leads", "seconds": round(secs, 2)}
    cfg = bench_config()
    cm = score_case(case, "ecgscan", DigitizerRun(result=res, error=None, elapsed_s=secs), clinical_measurements(truth_scan_result(case)), cfg)
    full = asdict(cm)
    return {**rec, **{k: full.get(k) for k in KEEP}, "offset_s": case.meta["assumed"]["offset_s"], "seconds": round(secs, 2)}


def _med(v):
    v = [x for x in v if x is not None]
    return None if not v else round(float(statistics.median(v)), 2)


def _spearman(a, b):
    if len(a) < 8:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 2)


def summarise(rows: list[dict]) -> str:
    lines = []
    for split in ("check", "tune"):
        rs = [r for r in rows if r.get("split") == split]
        if not rs:
            continue
        read = [r for r in rs if r.get("status") in ("ok", "needs_confirmation") and r.get("r_median") is not None]
        good = [r for r in read if (r["r_median"] or 0) >= 0.9]
        lines += [f"## {split}", "",
                  (f"- записей: {len(rs)}; пропущено (нет оригинала или несколько фото): {sum('skipped' in r for r in rs)}; "
                   f"отказов сканера: {sum(r.get('status') == 'rejected' for r in rs)}; прочитано с метриками: {len(read)}"),
                  (f"- хорошо прочитано (r ≥ 0,9): {len(good)} из {len(read)}; r по медиане {_med([r['r_median'] for r in read])}; "
                   f"SNR100 {_med([r['snr100_median'] for r in read])} дБ; время {_med([r.get('seconds') for r in rs])} с")]
        if good:
            a = sorted(abs(r["st_abs_median_uv"]) for r in good if r.get("st_abs_median_uv") is not None)
            if a:
                lines.append(f"- **ошибка уровня ST у хорошо прочитанных:** медиана {_med(a)} мкВ, 90-й процентиль "
                             f"{round(a[min(len(a) - 1, int(0.9 * len(a)))], 1)} мкВ (цель SD-195: ≤ 30 и ≤ 60)")
        sa = [r["st_abs_median_uv"] for r in read if r.get("st_abs_median_uv") is not None]
        if sa:
            lines.append(f"- ошибка ST у всех прочитанных: > 30 мкВ у {sum(x > 30 for x in sa)} из {len(sa)}, "
                         f"> 50 мкВ у {sum(x > 50 for x in sa)}, > 100 мкВ у {sum(x > 100 for x in sa)}")
        rel = [r for r in read if r.get("st_reliable") is not None]
        if rel:
            lines.append(f"- признак надёжности ST (SD-196, справочно): «ненадёжно» у {sum(not r['st_reliable'] for r in rel)} из {len(rel)}")
        for key, title in (("wander_ptp_mv", "дрейф"), ("step_mv", "скачок"), ("noise_rms_uv", "шум")):
            pairs = [(r["artifacts"].get(key), r["artifacts_truth"].get(key)) for r in read if r.get("artifacts") and r.get("artifacts_truth")]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if pairs:
                lines.append(f"- {title}: выход/истина — корреляция {_spearman([a for a, _ in pairs], [b for _, b in pairs])}, "
                             f"n = {len(pairs)}, медиана истины {_med([b for _, b in pairs])}, выхода {_med([a for a, _ in pairs])}")
        af = [r for r in read if "AF" in r.get("ref", []) and r.get("fwave_r_median") is not None]
        if af:
            lines.append(f"- f-волны (записи с ФП по врачу, n = {len(af)}): r_f {_med([r['fwave_r_median'] for r in af])}, "
                         f"наклон {_med([r['fwave_slope_median'] for r in af])}, СКО полосы истина → выход "
                         f"{_med([r['fwave_rms_truth_uv'] for r in af])} → {_med([r['fwave_rms_out_uv'] for r in af])} мкВ")
        groups = {}
        for r in read:
            groups.setdefault((r.get("device") or "?", r.get("phone") or "?"), []).append(r)
        if len(groups) > 1:
            lines.append("- по устройствам (аппарат / телефон: прочитано, r по медиане, |ошибка ST| по медиане, мкВ):")
            for (dev, ph), g in sorted(groups.items()):
                lines.append(f"  - {dev} / {ph}: {len(g)}, {_med([x['r_median'] for x in g])}, {_med([x.get('st_abs_median_uv') for x in g])}")
        lines.append("")
    return "\n".join(lines) or "Нет записей с оригиналом и одним фото.\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    rep = a.out / "_report"
    rep.mkdir(exist_ok=True)
    rows = []
    with (rep / "scanner_rows.jsonl").open("w", encoding="utf-8") as fh:
        for row in read_manifest(a.out):
            r = run_record(a.out, row)
            rows.append(r)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    text = "# Отчёт сканера по клинической пробе (SD-201)\n\nТолько числа и номера записей. Итоговые числа — по `check`.\n\n" + summarise(rows)
    (rep / "scanner_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
