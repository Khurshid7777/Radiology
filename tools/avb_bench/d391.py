"""D391 acceptance: complete AV block by the P train (rule on / off), one run, nothing tuned.

    python tools/avb_bench/d391.py rows SET --out <file.jsonl> [--shard k/n]
    SET: sph88 (SPH complete block, code 88) / sph_sb (SPH sinus bradycardia only) / sph_norm (SPH normal only, local) /
         ptb_new (data/ptbxl_d370) / ch_odd / ch_even (data/avb_bench by number) / af_odd (data/af_bench odd)
    python tools/avb_bench/d391.py photo --work <dir> --out <file.jsonl> [--shard k/n]
         pages drawn by the scanner's bench renderer + a light photo degradation, read by the site's photo route:
         SPH 88 + Chapman 3AVB odd + 100 SPH SB + 100 PTB-XL SBRAD (data/ptbxl_d370), seed 391; images stay in --work
    python tools/avb_bench/d391.py score <rows.jsonl> [...]

Each record runs with the rule on; when it fires, again with it off (otherwise the two runs are the same).
Rows: labels, codes / alerts (on, and off when different), whether D391 fired, its features. Numbers and codes only.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "sph"))
AVB = {"3AVB", "2AVB", "2AVB1"}


def num(s) -> int:
    return int("".join(c for c in str(s) if c.isdigit()))


def _sph_ids(want: set[str]) -> list[tuple[str, list[str]]]:
    have = {p.stem for p in (ROOT / "data/sph/records").glob("*.h5")}
    out = []
    for r in csv.DictReader((ROOT / "data/sph/metadata.csv").open()):
        c = set(r["AHA_Code"].replace("+", ";").split(";"))
        if r["ECG_ID"] in have and (c == want if len(want) == 1 and "88" not in want else want <= c):
            out.append((r["ECG_ID"], sorted(c)))
    return out


def items(name: str):
    from cardiolens.layer1_ingestion import load_wfdb

    if name.startswith("sph"):
        from sph_load import load_sph
        want = {"sph88": {"88"}, "sph_sb": {"22"}, "sph_norm": {"1"}}[name]
        for rid, lab in _sph_ids(want):
            yield rid, lab, lambda rid=rid: load_sph(ROOT / "data/sph/records" / f"{rid}.h5")
    elif name == "ptb_new":
        d = ROOT / "data/ptbxl_d370"
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            yield str(r["ecg_id"]), r["labels"], lambda r=r: _aged(load_wfdb(str(d / r["filename_hr"])), r.get("age"))
    elif name in ("ch_odd", "ch_even", "af_odd"):
        d = ROOT / ("data/af_bench" if name == "af_odd" else "data/avb_bench")
        want = 0 if name == "ch_even" else 1
        for r in json.loads((d / "manifest.json").read_text())["records"]:
            if num(r["name"]) % 2 == want:
                yield r["name"], r["labels"], lambda r=r, d=d: _aged(load_wfdb(str(d / r["folder"] / r["name"])), r.get("age"))
    else:
        raise SystemExit(f"unknown set {name}")


def _aged(sig, age):
    try:
        sig.patient.age_years = float(age) if age not in (None, "") else None
    except (TypeError, ValueError):
        pass
    return sig


def _run(sig_or_load) -> dict:
    import cardiolens.pipeline as P

    seen: dict = {}
    orig = P.complete_block_p_features

    def spy(trains, rp500):
        seen["f"] = orig(trains, rp500)
        return seen["f"]

    P.complete_block_p_features = spy
    try:
        P.COMPLETE_BLOCK_P = True
        res = P.run_pipeline(sig_or_load(), mode="A")
    finally:
        P.complete_block_p_features = orig
    fired = any("(D391)" in line for line in res.audit_log)
    row = {"codes": sorted(res.findings.codes()), "alerts": sorted({a.code for a in res.safety.alerts}),
           "hr": res.measurements.heart_rate_bpm, "fired": fired,
           "feat": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in (seen.get("f") or {}).items()}}
    if fired:
        P.COMPLETE_BLOCK_P = False
        try:
            off = P.run_pipeline(sig_or_load(), mode="A")
        finally:
            P.COMPLETE_BLOCK_P = True
        row.update(codes_off=sorted(off.findings.codes()), alerts_off=sorted({a.code for a in off.safety.alerts}))
    return row


def rows_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    k, n = (int(v) for v in a.shard.split("/"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for j, (rid, lab, load) in enumerate(items(a.set)):
            if j % n != k:
                continue
            row = {"set": a.set, "id": rid, "labels": lab}
            try:
                row.update(_run(load))
            except Exception as ex:  # a record that fails is counted, not fatal
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def photo_items():
    rng = random.Random(391)
    out = [("sph88", *x) for x in items("sph88")]
    out += [("ch_odd", rid, lab, ld) for rid, lab, ld in items("ch_odd") if "3AVB" in lab]
    sb = list(items("sph_sb"))
    out += [("sph_sb", *x) for x in rng.sample(sb, 100)]
    pt = [x for x in items("ptb_new") if "SBRAD" in x[1]]
    out += [("ptb_new", *x) for x in rng.sample(pt, 100)]
    return out


def photo_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    import cv2

    from cardiolens.telegram.analyze import digitize_photos
    from ecgscan.bench.degrade import DegradeSpec, degrade
    from ecgscan.bench.render import RenderSpec, render_page
    from ecgscan.layout.registry import get_layout

    k, n = (int(v) for v in a.shard.split("/"))
    a.work.mkdir(parents=True, exist_ok=True)
    spec = DegradeSpec(background=0.05, perspective=0.02, rotation_deg=2.0, shadow=0.2, noise=3.0, blur_px=0.6,
                       jpeg_quality=85)
    with a.out.open("w") as fh:
        for j, (st, rid, lab, load) in enumerate(photo_items()):
            if j % n != k:
                continue
            row = {"set": "photo_" + st, "id": rid, "labels": lab}
            try:
                sig = load()
                mv = {ld: sig.lead(ld).astype(float) / 1000.0 for ld in sig.lead_names}
                img, _ = render_page(mv, sig.sampling_rate_hz, get_layout("3x4+rhythm"),
                                     RenderSpec(px_per_mm=12.0, grid="pink"))
                ph, _ = degrade(img, spec, seed=391 + j, px_per_mm=12.0)
                path = a.work / f"{st}_{rid}.jpg"
                cv2.imwrite(str(path), ph, [cv2.IMWRITE_JPEG_QUALITY, 85])
                row.update(_run(lambda path=path: digitize_photos([str(path)])))
            except Exception as ex:  # a refusal is a result
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            fh.write(json.dumps(row) + "\n")
            fh.flush()


def group(r: dict) -> str:
    s, lab = r["set"], set(r["labels"])
    if s.endswith("sph88"):
        return s.replace("sph88", "block SPH 88")
    if "ch_" in s:
        g = "3AVB" if "3AVB" in lab else ("2AVB" if lab & AVB else "SB/SR")
        return s.replace("ch_odd", "Chapman odd").replace("ch_even", "Chapman even") + " " + g
    if s.endswith("ptb_new"):
        return s.replace("ptb_new", "PTB-XL new") + (" NORM" if "NORM" in lab else " SBRAD")
    if s.startswith("af"):
        return "af_bench odd " + r["labels"][0]
    return s


def score_cmd(files: list[str]) -> None:
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines()]
    ok = [r for r in rows if "error" not in r]
    print(f"rows {len(rows)}, errors {len(rows) - len(ok)}")
    gs: dict = {}
    for r in ok:
        gs.setdefault(group(r), []).append(r)
    for name, g in sorted(gs.items()):
        before = sum("complete_av_block" in r.get("codes_off", r["codes"]) for r in g)
        after = sum("complete_av_block" in r["codes"] for r in g)
        new = sum(r["fired"] for r in g)
        print(f"{name:32s} n={len(g):5d}  complete block {before:3d} -> {after:3d}  (new {new})")
    for r in ok:
        if r["fired"]:
            print("  fired:", r["set"], r["id"], r["labels"], r.get("hr"), r["feat"])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("set")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--shard", default="0/1")
    p = sub.add_parser("photo")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", default="0/1")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"rows": rows_cmd, "photo": photo_cmd, "score": lambda a: score_cmd(a.files)}[a.cmd](a)


if __name__ == "__main__":
    main()
