"""D373: what the core names on bigeminy — 10-s windows from INCART, MIT-BIH and SVDB classed by the cardiologists' beat
labels (and MIT-BIH's "(AFIB" rhythm), plus PTB-XL BIGU / TRIGU from the rhythm bench rows.

    python tools/bigeminy_bench/run.py rows --out <rows.json> [--shard i/n] [--split even|odd]
    python tools/bigeminy_bench/run.py score <rows.json> [...] [--ptbxl <rhythm bench rows dir>]

Classes: v_big (>= 4 consecutive "normal - V" pairs), a_big (the same with supraventricular premature beats), pvc_other
(V beats, not bigeminy), af (window wholly inside "(AFIB", MIT-BIH only), sinus (no ectopic beat). At most CAP windows of
a class per record. D373: only even record numbers are run now; odd ones are kept closed for the rule's acceptance.
Rows keep codes, alerts and HR only (no signal); they live in the scratchpad, never in git.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "vt_bench"))
from run import load, rhythm_spans  # noqa: E402  (vt_bench's window loader)

DBS = {"incartdb": "data/incartdb", "mitdb": "data/mitdb", "svdb": "data/svdb"}
NORMAL, SUPRA = set("NLRej"), set("SAaJ")
BEATS = "NLRVFEjJAaSe/fQ"
CAP, WIN_S = 6, 10.0
AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}
BIG = {"ventricular_bigeminy", "atrial_bigeminy"}


def rec_no(name: str) -> int:
    return int(re.sub(r"\D", "", name))


def alternation(sym: list[str], ect: set[str]) -> int:
    """Longest run of consecutive (normal, ectopic) pairs."""
    best = run = 0
    i = 0
    while i + 1 < len(sym):
        if sym[i] in NORMAL and sym[i + 1] in ect:
            run += 1
            best = max(best, run)
            i += 2
        else:
            run = 0
            i += 1
    return best


def classify(sym: list[str], rh: set[str]) -> str | None:
    if len(sym) < 5:
        return None
    if rh == {"AFIB"}:
        return "af" if "V" not in sym else None
    if rh & {"AFIB", "AFL", "VT", "VFL", "IVR", "NOD", "SVTA", "P", "PREX", "BII", "WPWAF"}:
        return None
    if alternation(sym, {"V"}) >= 4 and not set(sym) & SUPRA:
        return "v_big"
    if alternation(sym, SUPRA) >= 4 and "V" not in sym:
        return "a_big"
    if "V" in sym:
        return "pvc_other"
    if not set(sym) - NORMAL:
        return "sinus"
    return None


def windows(path: str):
    import wfdb

    ann, hdr = wfdb.rdann(path, "atr"), wfdb.rdheader(path)
    fs, n_all = float(hdr.fs), int(hdr.sig_len)
    w = int(WIN_S * fs)
    spans = rhythm_spans(ann, n_all)
    beats = [(int(s), y) for s, y in zip(ann.sample, ann.symbol, strict=True) if y in BEATS]
    cnt: Counter = Counter()
    out = []
    for s0 in range(int(fs), n_all - w, w):
        sym = [y for s, y in beats if s0 <= s < s0 + w]
        rh = {r for a, b, r in spans if a < s0 + w and b > s0}
        kind = classify(sym, rh)
        if kind is None or cnt[kind] >= CAP:
            continue
        cnt[kind] += 1
        out.append((kind, s0, {"v": sym.count("V"), "s": sum(y in SUPRA for y in sym), "n": len(sym),
                               "alt_v": alternation(sym, {"V"}), "alt_s": alternation(sym, SUPRA)}))
    return out, fs


def rows_cmd(a) -> None:
    warnings.filterwarnings("ignore")
    from cardiolens.pipeline import run_pipeline

    k, nsh = (int(v) for v in a.shard.split("/"))
    paths = sorted((db, str(p)[:-4]) for db, d in DBS.items() for p in (ROOT / d).glob("*.hea"))
    want = 0 if a.split == "even" else 1
    paths = [(db, p) for db, p in paths if rec_no(Path(p).name) % 2 == want]
    rows = []
    for db, path in paths[k::nsh]:
        try:
            wins, fs = windows(path)
        except Exception as ex:
            print(f"skip {path}: {ex}", file=sys.stderr)
            continue
        for kind, s0, tr in wins:
            row = {"db": db, "rec": Path(path).name, "s0": s0, "kind": kind, **tr}
            try:
                res = run_pipeline(load(path, s0, int(WIN_S * fs)), mode="A")
                row.update(codes=sorted(res.findings.codes()), alerts=[x.code for x in res.safety.alerts],
                           hr=res.measurements.heart_rate_bpm)
            except Exception as ex:
                row["error"] = f"{type(ex).__name__}: {str(ex)[:80]}"
            rows.append(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows))


def line(name: str, rs: list[dict], origin: str | None) -> str:
    n = len(rs)
    if not n:
        return f"{name:22s} n=0"
    af = sum(bool(set(r["codes"]) & AF) for r in rs)
    big = sum(bool(set(r["codes"]) & BIG) for r in rs)
    ok = sum(origin in r["codes"] for r in rs) if origin else 0
    irr = sum("irregular_rhythm" in r["codes"] and not set(r["codes"]) & AF for r in rs)
    recs = len({(r["db"], r["rec"]) for r in rs})
    return (f"{name:22s} n={n:4d} ({recs:3d} зап.)  ФП {af:4d} ({af / n:.2f})  бигеминия {big:4d} ({big / n:.2f})"
            + (f"  верное происхождение {ok:4d} ({ok / n:.2f})" if origin else "")
            + f"  нерегулярный без ФП {irr:3d}")


ORIGIN = {"v_big": "ventricular_bigeminy", "a_big": "atrial_bigeminy"}


def score_cmd(a) -> None:
    rows = [r for f in a.files for r in json.loads(Path(f).read_text()) if "codes" in r]
    by = defaultdict(list)
    for r in rows:
        by[(r["kind"], r["db"])].append(r)
        by[(r["kind"], "все")].append(r)
    for kind in ("v_big", "a_big", "pvc_other", "af", "sinus"):
        for db in ("все", *DBS):
            if by[(kind, db)]:
                print(line(f"{kind} {db}", by[(kind, db)], ORIGIN.get(kind)))
    miss = Counter(c for r in rows if r["kind"] in ORIGIN and not set(r["codes"]) & BIG for c in r["codes"])
    print("бигеминия не названа — что названо вместо:", miss.most_common(12))
    if a.ptbxl:
        man = {r["ecg_id"]: r for r in json.loads((ROOT / "data/ptbxl_rhythm/manifest.json").read_text())["records"]}
        pr = []
        for f in Path(a.ptbxl).glob("*.json"):
            r = json.loads(f.read_text())
            lab = man.get(r.get("ecg_id"), {}).get("labels", [])
            if "codes" in r and set(lab) & {"BIGU", "TRIGU"}:
                pr.append(dict(r, db="ptbxl", rec=str(r["ecg_id"]), lab=lab))
        for lab, org in (("BIGU", None), ("TRIGU", None)):
            print(line(f"PTB-XL {lab}", [r for r in pr if lab in r["lab"]], org))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--split", choices=("even", "odd"), default="even")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    s.add_argument("--ptbxl")
    a = ap.parse_args()
    (rows_cmd if a.cmd == "rows" else score_cmd)(a)


if __name__ == "__main__":
    main()
