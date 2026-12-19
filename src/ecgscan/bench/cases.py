"""Bench cases: generate a suite from ``configs/scanner/bench.yaml`` and load it back.

A case directory holds ``image.png|jpg`` (what a digitiser sees), ``truth.npz``
(the true signal behind every drawn trace, mV at ``fs``) and ``case.json``
(slice, source, render and degrade settings, page geometry, page -> photo map).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ecgscan.bench.degrade import DegradeSpec, degrade
from ecgscan.bench.render import PageGT, RenderSpec, TraceGT, render_page
from ecgscan.bench.sources import (
    SourceSignal,
    pick_preset,
    ptbxl_records,
    ptbxl_signal,
    synthetic_signal,
)
from ecgscan.config import load_yaml, repo_root
from ecgscan.layout import get_layout


@dataclass
class Case:
    case_id: str
    slice: str
    image_path: Path
    truth: PageGT
    meta: dict


def bench_config() -> dict:
    return load_yaml("bench.yaml")


def _merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out.get(k, {}), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def slice_settings(cfg: dict, name: str, suite: dict | None = None) -> dict:
    s = _merge(cfg["defaults"], cfg["slices"][name])
    if suite and suite.get("render"):
        s["render"] = _merge(s["render"], suite["render"])
    return s


def suite_slices(cfg: dict, suite_name: str) -> tuple[dict, list[str]]:
    suite = cfg["suites"][suite_name]
    # "all": every slice but those kept for their own suite (``suite_only``: the coarse
    # messenger copies, SD-074, must not change the standard suite).
    names = ([n for n, s in cfg["slices"].items() if not s.get("suite_only")] if suite.get("slices") == "all"
             else list(suite["slices"]))
    return suite, names


def case_seed(base: int, slice_name: str, i: int) -> int:
    h = hashlib.sha256(f"{base}:{slice_name}:{i}".encode()).hexdigest()
    return int(h[:8], 16)


def _source(cfg: dict, kind: str, rng: np.random.Generator, seed: int, i: int,
            duration_s: float = 10.0) -> SourceSignal | None:
    if kind == "ptbxl":
        recs = ptbxl_records(repo_root() / cfg["sources"]["ptbxl_dir"])
        return ptbxl_signal(recs[(seed + i) % len(recs)]) if recs else None
    presets = cfg["sources"]["synthetic"][kind]
    return synthetic_signal(pick_preset(presets, rng), rng, seed % 100000, duration_s=duration_s)


def add_wander(src: SourceSignal, wander_mv: float, rng: np.random.Generator) -> SourceSignal:
    """R8/SD-113: slow baseline drift as in real PTB-XL records (respiration and electrode drift,
    0.05-0.5 Hz, up to a few mV): a separate phase per lead, so the leads' drifts differ. The page
    shows the drifting signal, so the truth is the drifting signal too."""
    out = {}
    for lead, x in src.leads_mv.items():
        t = np.arange(len(x)) / src.fs
        w = sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
                for a, f in ((rng.uniform(0.4, 1.0), rng.uniform(0.05, 0.15)), (rng.uniform(0.2, 0.6), rng.uniform(0.2, 0.5))))
        out[lead] = np.asarray(x, dtype=np.float64) + wander_mv * w
    return SourceSignal(src.source_id, src.fs, out, {**src.meta, "wander_mv": wander_mv})


def _same_but(src: SourceSignal, out: dict, **meta) -> SourceSignal:
    return SourceSignal(src.source_id, src.fs, out, {**src.meta, **meta})


def add_noise(src: SourceSignal, noise_uv: float, rng: np.random.Generator) -> SourceSignal:
    """SD-198: muscle-like noise, band 25-100 Hz, ``noise_uv`` microvolts RMS, an own noise per lead."""
    from scipy.signal import butter, sosfiltfilt

    hi = min(100.0, 0.45 * src.fs)
    sos = butter(4, [25.0, hi], btype="band", fs=src.fs, output="sos")
    out = {}
    for lead, x in src.leads_mv.items():
        n = sosfiltfilt(sos, rng.normal(0, 1, len(x)))
        n *= (noise_uv / 1000.0) / max(float(np.sqrt(np.mean(n ** 2))), 1e-12)
        out[lead] = np.asarray(x, dtype=np.float64) + n
    return _same_but(src, out, noise_uv=noise_uv)


def add_mains(src: SourceSignal, mains_uv: float, rng: np.random.Generator, hz: float = 50.0) -> SourceSignal:
    """SD-198: mains interference, a sine at ``hz`` of amplitude ``mains_uv`` microvolts (peak), a phase per lead."""
    out = {}
    for lead, x in src.leads_mv.items():
        t = np.arange(len(x)) / src.fs
        out[lead] = np.asarray(x, dtype=np.float64) + (mains_uv / 1000.0) * np.sin(2 * np.pi * hz * t + rng.uniform(0, 2 * np.pi))
    return _same_but(src, out, mains_uv=mains_uv)


def add_steps(src: SourceSignal, step_mv: float, rng: np.random.Generator, n: int = 2, tau_s: float = 0.8) -> SourceSignal:
    """SD-198: electrode-movement steps: ``n`` jumps of ``step_mv`` at random times in every lead, each decaying with ``tau_s``."""
    out = {}
    for lead, x in src.leads_mv.items():
        y = np.asarray(x, dtype=np.float64).copy()
        t = np.arange(len(y)) / src.fs
        for t0 in rng.uniform(1.0, len(y) / src.fs - 2.0, n):
            m = t >= t0
            y[m] += rng.choice([-1.0, 1.0]) * step_mv * np.exp(-(t[m] - t0) / tau_s)
        out[lead] = y
    return _same_but(src, out, step_mv=step_mv)


def add_fwaves(src: SourceSignal, fwave_uv: float, rng: np.random.Generator) -> SourceSignal:
    """SD-199: continuous f waves of atrial fibrillation: 4-9 Hz, the frequency wandering around 5-7 Hz, the amplitude modulated 0.5-1x,
    ``fwave_uv`` microvolts peak in V1 and 0.7 / 0.5 of it in the inferior / other leads."""
    out = {}
    for lead, x in src.leads_mv.items():
        t = np.arange(len(x)) / src.fs
        f0 = rng.uniform(5.0, 7.0)
        phase = 2 * np.pi * (f0 * t + 0.6 * np.cumsum(rng.normal(0, 1, len(t))) / src.fs * 8.0)
        mod = 0.75 + 0.25 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * t + rng.uniform(0, 2 * np.pi))
        gain = 1.0 if lead == "V1" else 0.7 if lead in ("II", "III", "aVF") else 0.5
        out[lead] = np.asarray(x, dtype=np.float64) + gain * (fwave_uv / 1000.0) * mod * np.sin(phase + rng.uniform(0, 2 * np.pi))
    return _same_but(src, out, fwave_uv=fwave_uv)


def generate_suite(suite_name: str, out_dir: str | Path, *, cases_per_slice: int | None = None,
                   slices: list[str] | None = None) -> tuple[list[Case], dict[str, str]]:
    """Render every case of a suite; returns (cases, {slice: reason}) for skipped slices."""
    import cv2

    cfg = bench_config()
    suite, names = suite_slices(cfg, suite_name)
    names = slices or names
    n_per = cases_per_slice or int(suite["cases_per_slice"])
    out_dir = Path(out_dir)
    cases, skipped = [], {}
    for name in names:
        st = slice_settings(cfg, name, suite)
        layout = get_layout(st["layout"])
        rspec, dspec = RenderSpec(**st["render"]), DegradeSpec(**st["degrade"])
        for i in range(n_per):
            seed = case_seed(int(cfg["seed"]), name, i)
            rng = np.random.default_rng(seed)
            src = _source(cfg, st["source"], rng, seed, i, duration_s=max(10.0, layout.record_s))
            if src is None:
                skipped[name] = f"source '{st['source']}' not available ({cfg['sources']['ptbxl_dir']} is empty)"
                break
            if st.get("wander_mv"):
                src = add_wander(src, float(st["wander_mv"]), rng)
            if st.get("noise_uv"):
                src = add_noise(src, float(st["noise_uv"]), rng)
            if st.get("mains_uv"):
                src = add_mains(src, float(st["mains_uv"]), rng)
            if st.get("step_mv"):
                src = add_steps(src, float(st["step_mv"]), rng)
            if st.get("fwave_uv"):
                src = add_fwaves(src, float(st["fwave_uv"]), rng)
            if rspec.header_hr and src.meta.get("heart_rate_bpm"):      # SD-188: the printed rate is the source's
                rspec = dataclasses.replace(rspec, hr_bpm=float(src.meta["heart_rate_bpm"]))
            page, truth = render_page(src.leads_mv, src.fs, layout, rspec, fs=float(cfg["fs_hz"]))
            img, info = degrade(page, dspec, seed=seed, px_per_mm=rspec.px_per_mm)
            cid = f"{name}-{i:03d}"
            cdir = out_dir / name / cid
            cdir.mkdir(parents=True, exist_ok=True)
            img_path = cdir / ("image.jpg" if dspec.jpeg_quality is not None else "image.png")
            if img_path.suffix == ".jpg":
                cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 100])  # already JPEG-degraded
            else:
                cv2.imwrite(str(img_path), img)
            np.savez_compressed(cdir / "truth.npz", **{f"t{k}": t.samples_mv.astype(np.float32)
                                                        for k, t in enumerate(truth.traces)})
            meta = {"case_id": cid, "slice": name, "seed": seed, "layout": layout.name,
                    "source": {"id": src.source_id, **src.meta}, "render": rspec.to_dict(),
                    "degrade": dspec.to_dict(), "page": truth.meta(), "photo": info,
                    "true_px_per_mm": round(rspec.px_per_mm * (info["centre_scale"] or 1.0), 3)}
            (cdir / "case.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            cases.append(Case(cid, name, img_path, truth, meta))
    return cases, skipped


def load_case(cdir: str | Path) -> Case:
    cdir = Path(cdir)
    meta = json.loads((cdir / "case.json").read_text(encoding="utf-8"))
    arrays = np.load(cdir / "truth.npz")
    p = meta["page"]
    traces = [TraceGT(lead=t["lead"], kind=t["kind"], start_s=t["start_s"],
                      samples_mv=arrays[f"t{k}"].astype(np.float64), x0_px=t["x0_px"], baseline_px=t["baseline_px"])
              for k, t in enumerate(p["traces"])]
    truth = PageGT(layout=p["layout"], speed_mm_s=p["speed_mm_s"], gain_mm_mv=p["gain_mm_mv"],
                   px_per_mm=p["px_per_mm"], fs=p["fs"], width_px=p["width_px"], height_px=p["height_px"],
                   header_box_px=tuple(p["header_box_px"]) if p["header_box_px"] else None, traces=traces)
    img = next(cdir.glob("image.*"))
    return Case(meta["case_id"], meta["slice"], img, truth, meta)


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def image_record_cases(folder: str | Path, *, layout: str = "3x4+rhythm", speed_mm_s: float = 25.0,
                       gain_mm_mv: float = 10.0, fs: float = 500.0, slice_name: str = "image_folder") -> list[Case]:
    """Real or externally generated images paired with their WFDB records.

    Layouts: ECG-Image-Database / PhysioNet Challenge 2024 (``<rec>-0001.png``) and
    ECG-Image-Kit output (``<rec>-0.png``), next to ``<rec>.hea/.dat``. The page layout
    and calibration are not recorded per image there; they are the stated
    assumptions (``layout``, ``speed_mm_s``, ``gain_mm_mv``), written into each
    case's meta so the report can say what the truth rests on.
    """
    import re

    from ecgscan.bench.render import resample_to
    from ecgscan.bench.sources import ptbxl_signal

    folder = Path(folder)
    records = {p.stem: p.with_suffix("") for p in folder.rglob("*.hea") if p.with_suffix(".dat").exists()}
    lay = get_layout(layout)
    out = []
    for img in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
        rec = records.get(img.stem) or records.get(re.sub(r"-\d+$", "", img.stem))
        if rec is None:
            continue
        src = ptbxl_signal(rec)
        sig = {k: resample_to(v, src.fs, fs) for k, v in src.leads_mv.items()}
        traces = []
        for lead, (t0, t1) in lay.lead_windows().items():
            if lead in sig:
                traces.append(TraceGT(lead, "panel", t0, sig[lead][int(t0 * fs):int(t1 * fs)], 0.0, 0.0))
        for lead in lay.rhythm:
            if lead in sig:
                traces.append(TraceGT(lead, "rhythm", 0.0, sig[lead][:int(lay.record_s * fs)], 0.0, 0.0))
        truth = PageGT(layout=lay.name, speed_mm_s=speed_mm_s, gain_mm_mv=gain_mm_mv, px_per_mm=0.0, fs=fs,
                       width_px=0, height_px=0, header_box_px=None, traces=traces)
        meta = {"case_id": img.stem, "slice": slice_name, "layout": lay.name, "source": {"id": str(rec)},
                "assumed": {"layout": lay.name, "speed_mm_s": speed_mm_s, "gain_mm_mv": gain_mm_mv},
                "true_px_per_mm": None}
        out.append(Case(img.stem, slice_name, img, truth, meta))
    return out


def load_suite(root: str | Path) -> list[Case]:
    return [load_case(p.parent) for p in sorted(Path(root).rglob("case.json"))]
