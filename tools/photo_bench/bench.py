"""D402: standing per-finding check of the photo route on a fixed PTB-XL set.

    python tools/photo_bench/bench.py run   data/ptbxl WORK_DIR [--jobs 3] [--cache]   # -> WORK_DIR/results.jsonl
    python tools/photo_bench/bench.py score WORK_DIR [--save tools/photo_bench/baseline.json]
    python tools/photo_bench/bench.py check WORK_DIR [--baseline tools/photo_bench/baseline.json]   # exit 1 on an alarm

Records: tools/photo_bench/records.json (open PTB-XL ids and labels only). Each record is drawn as a 3x4 + rhythm II sheet
(as D400), read by the site's photo route and, for reference, by the signal route. A gated photo (the site calls it
unreadable) counts as "nothing found". Digitisation runs afresh by default, so a broken digitiser is caught too;
--cache reuses WORK_DIR/<id>.pkl (only for a before/after pair on the same digitised signal). Sheets are not real
phone photos: this catches breakage, it does not measure clinical accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.json"
BASELINE = HERE / "baseline.json"
CODES = {"AF": {"atrial_fibrillation", "atrial_flutter", "possible_atrial_fibrillation"},
         "AVB1": {"first_degree_av_block"}, "LBBB": {"lbbb"}, "RBBB": {"rbbb"}, "LVH": {"lvh", "lvh_probable"},
         "PACED": {"paced_rhythm"}, "MI": {"pathological_q_waves"}}
# D402 alarm rule (written before the code)
SENS_DROP, SENS_DROP_N, SPEC_DROP, GATED_RISE = 0.10, 3, 0.03, 0.03


def _one(job: tuple) -> dict:
    r, root, work, cache = job
    from cardiolens.contracts.signal import Patient
    from cardiolens.layer1_ingestion.digitize import render_ecg_page
    from cardiolens.layer1_ingestion.ptbxl import load_ptbxl_record
    from cardiolens.layer6_interpret.stub import StubProvider
    from cardiolens.pipeline import run_pipeline
    from cardiolens.telegram.analyze import digitize_photos
    from cardiolens.trial import summary

    pat = Patient(age_years=float(r["age"]) if r["age"] else None, sex="male" if r["sex"] == "0" else "female")
    sig = load_ptbxl_record(Path(root) / r["file"])
    png, pk = Path(work) / f"{r['ecg_id']}.png", Path(work) / f"{r['ecg_id']}.pkl"
    if not png.exists():
        render_ecg_page(sig, png, px_per_mm=8)
    row = {"ecg_id": r["ecg_id"]}
    try:
        if cache and pk.exists():          # our own cache in WORK_DIR, written by this tool only
            ph = pickle.loads(pk.read_bytes())
        else:
            ph = digitize_photos([png])
            if cache:
                pk.write_bytes(pickle.dumps(ph))
        ph.patient = pat.model_copy()
        row["photo"] = summary(run_pipeline(ph, mode="A", provider=StubProvider()))
    except Exception as e:                       # a refusal is "nothing found"
        row["refused"] = f"{type(e).__name__}: {str(e)[:80]}"
    sig.patient = pat.model_copy()
    row["signal"] = summary(run_pipeline(sig, mode="A", provider=StubProvider()))
    return row


def run(root: Path, work: Path, jobs: int, cache: bool) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    work.mkdir(parents=True, exist_ok=True)
    out = work / "results.jsonl"
    done = {json.loads(x)["ecg_id"] for x in out.read_text().splitlines()} if out.exists() else set()
    todo = [(r, str(root), str(work), cache) for r in json.loads(RECORDS.read_text()) if r["ecg_id"] not in done]
    with Pool(jobs) as pool, out.open("a") as fh:
        for i, row in enumerate(pool.imap_unordered(_one, todo), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"{i}/{len(todo)} {row['ecg_id']}", flush=True)


def _found(s: dict | None, cat: str) -> bool:
    return bool(s) and not s["gated"] and bool(set(s["codes"]) & CODES[cat])


def _wilson(k: int, n: int) -> tuple[float, float]:
    if not n:
        return 0.0, 1.0
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def score(work: Path) -> dict:
    recs = {r["ecg_id"]: r for r in json.loads(RECORDS.read_text())}
    res = {r["ecg_id"]: r for r in map(json.loads, (work / "results.jsonl").read_text().splitlines())}
    missing = sorted(set(recs) - set(res))
    if missing:
        sys.exit(f"{len(missing)} records have no result yet (run first)")
    out = {"n": len(recs), "gated": sum(bool((r.get("photo") or {}).get("gated")) for r in res.values()),
           "refused": sum("refused" in r for r in res.values()), "cats": {}}
    for c in CODES:
        pos = [i for i in recs if c in recs[i]["cats"]]
        neg = [i for i in recs if c not in recs[i]["cats"]]
        row = {"n_pos": len(pos), "n_neg": len(neg)}
        for route in ("photo", "signal"):
            tp = sum(_found(res[i].get(route), c) for i in pos)
            tn = sum(not _found(res[i].get(route), c) for i in neg)
            row[route] = {"tp": tp, "tn": tn, "sens": round(tp / len(pos), 3), "spec": round(tn / len(neg), 3),
                          "sens_ci": _wilson(tp, len(pos)), "spec_ci": _wilson(tn, len(neg))}
        out["cats"][c] = row
    return out


def table(s: dict) -> str:
    lines = [f"листов {s['n']}; под воротами фото {s['gated']}; отказов {s['refused']}", "",
             "| находка | n+ | фото: нашла | фото: без ложных | сигнал: нашла | сигнал: без ложных |",
             "|---|---|---|---|---|---|"]
    for c, r in s["cats"].items():
        p, g = r["photo"], r["signal"]
        lines.append(f"| {c} | {r['n_pos']} | {p['tp']} ({p['sens']:.2f}) | {p['spec']:.2f} | "
                     f"{g['tp']} ({g['sens']:.2f}) | {g['spec']:.2f} |")
    return "\n".join(lines)


def check(s: dict, base: dict) -> list[str]:
    alarms, notes = [], []
    for c, r in s["cats"].items():
        b, p = base["cats"][c]["photo"], r["photo"]
        drop_n = b["tp"] - p["tp"]
        if (b["sens"] - p["sens"] > SENS_DROP or drop_n >= SENS_DROP_N or (p["tp"] == 0 and b["tp"] > 0)):
            alarms.append(f"{c}: по фото нашла {b['tp']} -> {p['tp']} из {r['n_pos']}")
        if b["spec"] - p["spec"] > SPEC_DROP:
            alarms.append(f"{c}: по фото специфичность {b['spec']:.2f} -> {p['spec']:.2f}")
        if p["tp"] != b["tp"] or p["tn"] != b["tn"]:
            notes.append(f"{c}: нашла {b['tp']}->{p['tp']}, без ложных {b['tn']}->{p['tn']}")
    if (s["gated"] - base["gated"]) / s["n"] > GATED_RISE:
        alarms.append(f"под воротами фото {base['gated']} -> {s['gated']} из {s['n']}")
    print("изменения против эталона:", "; ".join(notes) or "нет")
    return alarms


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("root", type=Path)
    a.add_argument("work", type=Path)
    a.add_argument("--jobs", type=int, default=3)
    a.add_argument("--cache", action="store_true")
    b = sub.add_parser("score")
    b.add_argument("work", type=Path)
    b.add_argument("--save", type=Path)
    c = sub.add_parser("check")
    c.add_argument("work", type=Path)
    c.add_argument("--baseline", type=Path, default=BASELINE)
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.root, args.work, args.jobs, args.cache)
        return
    s = score(args.work)
    print(table(s))
    if args.cmd == "score" and args.save:
        args.save.write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n")
        print(f"эталон записан: {args.save}")
    if args.cmd == "check":
        alarms = check(s, json.loads(args.baseline.read_text()))
        print("ТРЕВОГА:\n- " + "\n- ".join(alarms) if alarms else "тревог нет")
        sys.exit(1 if alarms else 0)


if __name__ == "__main__":
    main()
