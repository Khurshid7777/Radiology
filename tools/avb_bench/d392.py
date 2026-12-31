"""D392: complete AV block by the P train — the P train must run on its own in two leads (after D391).

    python tools/avb_bench/d392.py dump SET --out <file.jsonl> [--shard k/n]
    SET: any set of tools/avb_bench/d391.py, or af_even (data/af_bench even), ptb_even (PTB-XL rhythm bench, even ecg_id),
         mimic_even (data/mimic-iv-ecg/d381, machine labels), new_avb (data/avb_d392: Challenge 2021 Georgia / CPSC 3AVB,
         SB, SR), new_ptb (data/ptbxl_d392: PTB-XL NORM in no set of ours)
    python tools/avb_bench/d392.py tune <dump.jsonl> [...]       # variants over the seen sets
    python tools/avb_bench/d392.py photo --work <dir> --out <file.jsonl> [--shard k/n]   # new_avb 3AVB + 100 SB + 100 SR

dump: the core (D391 flag off) -> codes, HR, age group, R peaks at 500 Hz, the P train of II / V1 / III / aVF (sample
positions only). The rule is then evaluated offline from those numbers; the same functions as the core's.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "avb_bench"))
LEADS = ("II", "V1", "III", "aVF")
LIMB = ("II", "III", "aVF")


def items(name: str):
    import d391

    from cardiolens.layer1_ingestion import load_wfdb

    if name in ("af_even",):
        d = ROOT / "data/af_bench"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            if d391.num(r["name"]) % 2 == 0:
                yield r["name"], r["labels"], lambda r=r: d391._aged(load_wfdb(str(d / r["folder"] / r["name"])), r.get("age"))
    elif name == "ptb_even":
        d = ROOT / "data/ptbxl_rhythm"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            if r["ecg_id"] % 2 == 0:
                yield str(r["ecg_id"]), r["labels"], lambda r=r: d391._aged(load_wfdb(str(d / r["filename_hr"])), r.get("age"))
    elif name == "mimic_even":
        d = ROOT / "data/mimic-iv-ecg/d381"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            yield r["id"], [r["set"]], lambda r=r: load_wfdb(str(d / r["path"]))
    elif name == "new_avb":
        d = ROOT / "data/avb_d392"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            yield r["path"], r["labels"], lambda r=r: load_wfdb(str(d / r["path"]))
    elif name == "new_ptb":
        d = ROOT / "data/ptbxl_d392"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            yield str(r["ecg_id"]), r["labels"], lambda r=r: d391._aged(load_wfdb(str(d / r["filename_hr"])), r.get("age"))
    else:
        yield from d391.items(name)


def _dump_one(sig) -> dict:
    import numpy as np

    import cardiolens.pipeline as P
    from cardiolens.config import norms_for_patient
    from cardiolens.layer3_measure import p_resid

    P.COMPLETE_BLOCK_P = False
    res = P.run_pipeline(sig, mode="A")
    m, s = res.measurements, res.signal
    fs = float(s.sampling_rate_hz)
    rp500 = (np.asarray(m.r_peaks_samples or [], int) * (p_resid.FS / fs)).astype(int)
    trains = {}
    if len(rp500) >= 3:
        for ln in LEADS:
            if ln in s.lead_names:
                t = p_resid.p_train(np.asarray(s.lead(ln), float), fs, rp500)
                trains[ln] = None if t is None else np.asarray(t).tolist()
    norms = norms_for_patient(s.patient.age_years, s.patient.age_days)
    return {"codes": sorted(res.findings.codes()), "alerts": sorted({a.code for a in res.safety.alerts}),
            "hr": m.heart_rate_bpm, "ped": norms.get("age_group") == "pediatric", "digitized": bool(s.provenance.digitized),
            "rp": rp500.tolist(), "trains": trains}


def dump_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for j, (rid, lab, load) in enumerate(items(a.set)):
            if j % n != k:
                continue
            row = {"set": a.set, "id": rid, "labels": lab}
            try:
                row.update(_dump_one(load()))
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def photo_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    import cv2

    from cardiolens.telegram.analyze import digitize_photos
    from ecgscan.bench.degrade import DegradeSpec, degrade
    from ecgscan.bench.render import RenderSpec, render_page
    from ecgscan.layout.registry import get_layout

    rng = random.Random(392)
    new = list(items("new_avb"))
    pick = [x for x in new if x[1] == ["3AVB"]]
    for lab in ("SB", "SR"):
        pick += rng.sample([x for x in new if x[1] == [lab]], 100)
    k, n = (int(v) for v in a.shard.split("/"))
    a.work.mkdir(parents=True, exist_ok=True)
    spec = DegradeSpec(background=0.05, perspective=0.02, rotation_deg=2.0, shadow=0.2, noise=3.0, blur_px=0.6,
                       jpeg_quality=85)
    with a.out.open("w") as fh:
        for j, (rid, lab, load) in enumerate(pick):
            if j % n != k:
                continue
            row = {"set": "photo_new_avb", "id": rid, "labels": lab}
            try:
                sig = load()
                fs = sig.sampling_rate_hz
                mv = {ld: sig.lead(ld)[: int(10 * fs)].astype(float) / 1000.0 for ld in sig.lead_names}
                img, _ = render_page(mv, fs, get_layout("3x4+rhythm"), RenderSpec(px_per_mm=12.0, grid="pink"))
                ph, _ = degrade(img, spec, seed=392 + j, px_per_mm=12.0)
                path = a.work / (rid.replace("/", "_") + ".jpg")
                cv2.imwrite(str(path), ph, [cv2.IMWRITE_JPEG_QUALITY, 85])
                row.update(_dump_one(digitize_photos([str(path)])))
            except Exception as ex:  # a refusal is a result
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


# --- the rule, offline -------------------------------------------------------------------------------------------
def gated(r: dict) -> bool:
    """The D391 gate: adults; not under a pacemaker, flutter or possible AF; AF only below 50/min; no block named."""
    c = set(r["codes"])
    return not (r["ped"] or "complete_av_block" in c or c & {"paced_rhythm", "atrial_flutter", "possible_atrial_fibrillation"}
                or ("atrial_fibrillation" in c and (r["hr"] is None or r["hr"] >= 50)) or len(r["rp"]) < 3)


def lead_fires(r: dict) -> dict:
    import cardiolens.pipeline as P
    out = {}
    for ln in LEADS:
        t = r["trains"].get(ln)
        if t is not None:
            out[ln] = P.complete_block_p_fires(P.complete_block_p_features({ln: t}, r["rp"]))
    return out


def fires(r: dict, variant: str) -> bool:
    import cardiolens.pipeline as P
    if not gated(r):
        return False
    if variant == "d392":           # the core's rule (second lead, HR < 60)
        return P.complete_block_p_confirmed(r["trains"], r["rp"], r["hr"]) is not None
    if variant == "d391":
        return P.complete_block_p_fires(P.complete_block_p_features(r["trains"], r["rp"]))
    lf = lead_fires(r)
    on = [ln for ln, v in lf.items() if v]
    if variant == "any2":
        return len(on) >= 2
    if variant == "limb+v1":
        return "V1" in on and any(ln in on for ln in LIMB)
    if variant == "best+rate":       # D391 on the best lead and another lead's P train at the same rate (+-10 %)
        if not P.complete_block_p_fires(P.complete_block_p_features(r["trains"], r["rp"])):
            return False
        f = P.complete_block_p_features(r["trains"], r["rp"])
        for ln in LEADS:
            t = r["trains"].get(ln)
            if ln != f["lead"] and t is not None and len(t) >= 4:
                g = P.complete_block_p_features({ln: t}, r["rp"])
                if g and abs(g["p_rate"] / f["p_rate"] - 1) <= 0.10 and g["blocked_span"] >= 2:
                    return True
        return False
    raise ValueError(variant)


VARIANTS = ("d391", "any2", "limb+v1", "best+rate", "d392")
AVB = {"3AVB", "2AVB", "2AVB1"}


def group(r: dict) -> str:
    lab, s = set(r["labels"]), r["set"]
    if "3AVB" in lab or "88" in lab:
        return "BLOCK " + s
    if lab & {"2AVB", "2AVB1", "avb2", "83", "84", "87"}:
        return "avb2 " + s
    return "ctrl " + s + " " + "/".join(sorted(lab))[:20]


def tune_cmd(files: list[str]) -> None:
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    print(f"rows {len(rows)}, errors {len(rows) - len(ok)}")
    gs: dict = {}
    for r in ok:
        gs.setdefault(group(r), []).append(r)
    print(f"{'group':40s} {'n':>5s} core " + " ".join(f"{v:>9s}" for v in VARIANTS))
    tot = {v: 0 for v in VARIANTS}
    for name, g in sorted(gs.items()):
        core = sum("complete_av_block" in r["codes"] for r in g)
        hits = {v: sum(fires(r, v) for r in g) for v in VARIANTS}
        if name.startswith("ctrl"):
            for v in VARIANTS:
                tot[v] += hits[v]
            if not any(hits.values()):
                continue
        print(f"{name:40s} {len(g):5d} {core:4d} " + " ".join(f"{hits[v]:9d}" for v in VARIANTS))
    print(f"{'ALL CONTROLS new false':40s} {'':5s} {'':4s} " + " ".join(f"{tot[v]:9d}" for v in VARIANTS))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("set")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--shard", default="0/1")
    p = sub.add_parser("photo")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", default="0/1")
    t = sub.add_parser("tune")
    t.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"dump": dump_cmd, "photo": photo_cmd, "tune": lambda a: tune_cmd(a.files)}[a.cmd](a)


if __name__ == "__main__":
    main()
