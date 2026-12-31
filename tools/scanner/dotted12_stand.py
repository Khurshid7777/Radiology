"""SD-207: twelve-row sheets on a dotted grid (one simultaneous strip per lead, a pulse before every row), photographed.

    python tools/scanner/dotted12_stand.py make DIR [--n 32]            # draw the photos and the pages that are no ECG
    python tools/scanner/dotted12_stand.py score DIR OUT.jsonl [--part K/N]

``make`` is seeded; half of the sheets are 50 mm/s with 4.5 s of record, half 25 mm/s with 9 s. ``score`` scans every photo
without hints and writes one row: status, scale, speed, heart rate against the drawn signal's, r of every lead.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np

SEED = 20270202          # the final sheets of SD-207; 20270101 was the development set


def rate(x: np.ndarray, fs: float) -> float | None:
    from scipy.signal import butter, find_peaks, sosfiltfilt

    y = np.abs(np.gradient(sosfiltfilt(butter(2, [5, 25], btype="band", fs=fs, output="sos"), x)))
    y = np.convolve(y, np.ones(int(0.08 * fs)) / int(0.08 * fs), "same")
    pk, _ = find_peaks(y, height=0.35 * np.percentile(y, 99.5), distance=int(0.28 * fs))
    return None if len(pk) < 3 else 60.0 * fs / float(np.mean(np.diff(pk)))


def make(out: Path, n: int, SEED: int) -> None:  # noqa: N803
    from ecgscan.bench.cases import _source, bench_config
    from ecgscan.bench.degrade import DegradeSpec, degrade
    from ecgscan.bench.render import RenderSpec, render_page
    from ecgscan.layout import get_layout

    out.mkdir(parents=True, exist_ok=True)
    cfg, base = bench_config(), get_layout("12x1")
    for i in range(n):
        rng = np.random.default_rng([SEED, i])
        speed = 50 if i % 2 else 25
        lay = dataclasses.replace(base, panel_s=4.5 if speed == 50 else 9.0, row_pitch_mm=float(rng.uniform(14.5, 18.0)),
                                  pulse=dataclasses.replace(base.pulse, every_n_rows=1))
        src = _source(cfg, "adult", rng, SEED + i, i)
        spec = RenderSpec(px_per_mm=float(rng.uniform(9.0, 13.0)), speed_mm_s=speed, grid=["dark_red", "red", "brown", "dotted_black"][(i // 2) % 4],
                          grid_style="dotted", trace_mm=float(rng.uniform(0.2, 0.3)))
        page, gt = render_page(src.leads_mv, src.fs, lay, spec, fs=500.0)
        d = DegradeSpec(background=0.05, perspective=0.03, rotation_deg=2, vignette=0.15, shadow=0.25, blur_px=0.8, noise=3, jpeg_quality=88)
        img, info = degrade(page, d, seed=SEED + i, px_per_mm=spec.px_per_mm)
        cv2.imwrite(str(out / f"ecg_{i:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        np.savez_compressed(out / f"ecg_{i:02d}.npz", **{t.lead: t.samples_mv.astype(np.float32) for t in gt.traces})
        (out / f"ecg_{i:02d}.json").write_text(json.dumps({"speed": speed, "ppm": spec.px_per_mm * (info["centre_scale"] or 1.0),
                                                          "grid": spec.grid, "source": src.meta.get("preset") or src.source_id}))
    rng = np.random.default_rng(SEED)
    for k in range(12):                 # no ECG: squared, dotted and lined paper with writing, a table, a photo of noise
        h, w, step = 2400, 3200, float(rng.uniform(35, 75))
        img = np.full((h, w, 3), 240, np.uint8)
        kind = ("squared", "dotted", "lined", "table")[k % 4]
        if kind in ("squared", "lined", "table"):
            for y in np.arange(0, h, step if kind != "table" else 3 * step):
                cv2.line(img, (0, int(y)), (w, int(y)), (190, 160, 140), 2)
        if kind in ("squared", "table"):
            for x in np.arange(0, w, step if kind == "squared" else 6 * step):
                cv2.line(img, (int(x), 0), (int(x), h), (190, 160, 140), 2)
        if kind == "dotted":
            for y in np.arange(0, h, step):
                for x in np.arange(0, w, step):
                    cv2.circle(img, (int(x), int(y)), 3, (150, 140, 140), -1)
        for y in np.arange(200, h - 100, 150):
            x = 150.0
            while x < w - 300:          # scribbled words
                m = int(rng.integers(20, 90))
                xs = x + np.arange(m) * 4.0
                ys = y + 22 * np.sin(np.cumsum(rng.uniform(0.2, 1.1, m)))
                cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, (60, 40, 30), 4, cv2.LINE_AA)
                x += m * 4.0 + 70
        img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(out / f"not_{k:02d}_{kind}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def score_one(p: Path) -> dict:
    from ecgscan.pipeline import scan

    r = scan(str(p))
    row = {"id": p.stem, "status": r.status, "reasons": list(r.reject_reasons), "warnings": list(r.warnings), "layout": r.layout.name,
           "speed": r.calibration.paper_speed_mm_s, "gain": r.calibration.gain_mm_mv, "ppm": r.calibration.px_per_mm_x}
    meta = p.with_suffix(".json")
    if not meta.exists():
        return row
    row |= {f"true_{k}": v for k, v in json.loads(meta.read_text()).items()}
    truth = np.load(p.with_suffix(".npz"))
    if not r.leads:
        return row
    fs, rs, hrs, hrt = float(r.sampling_rate_hz), {}, [], []
    for lead, tr in r.leads.items():
        d = tr.model_dump()
        v = np.array([np.nan if q is None else q for q in next(d[k] for k in ("samples_uv", "samples_mv", "samples") if d.get(k))], float)
        t = truth[lead].astype(float)
        ok = np.isfinite(v)
        if ok.mean() < 0.3:
            continue
        v = np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok])
        m = min(len(v), len(t))
        best = -1.0
        for s in range(-40, 41, 2):
            a, b = v[max(0, s):m + min(0, s)], t[max(0, -s):m - max(0, s)]
            best = max(best, float(np.corrcoef(a, b)[0, 1]))
        rs[lead] = round(best, 3)
        if lead in ("II", "V4", "V5"):
            hrs.append(rate(v, fs))
            hrt.append(rate(t, 500.0))
    hrs, hrt = [q for q in hrs if q], [q for q in hrt if q]
    row |= {"r": rs, "r_median": float(np.median(list(rs.values()))) if rs else None, "hr": float(np.median(hrs)) if hrs else None,
            "true_hr": float(np.median(hrt)) if hrt else None}
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("dir", type=Path)
    a.add_argument("--n", type=int, default=32)
    a.add_argument("--seed", type=int, default=SEED)
    b = sub.add_parser("score")
    b.add_argument("dir", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--part", default="0/1")
    o = ap.parse_args()
    if o.cmd == "make":
        make(o.dir, o.n, o.seed)
        return
    k, n = map(int, o.part.split("/"))
    with o.out.open("a", encoding="utf-8") as fh:
        for p in sorted(o.dir.glob("*.jpg"))[k::n]:
            fh.write(json.dumps(score_one(p), ensure_ascii=False) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
