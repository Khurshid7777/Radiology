"""D400: check-split numbers — MedGemma by PNG vs the core by the same PNG and by the signal, and the D400 criterion.

    python tools/medgemma_d400/score.py data/ptbxl MG.jsonl CORE.jsonl
An unreadable model answer and a core refusal count as "nothing found"; both are counted separately.
"""
import json
import math
import statistics
import sys
from pathlib import Path

CATS = ["AF", "AVB1", "LBBB", "RBBB", "LVH", "PACED", "MI"]


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.2f} [{lo:.2f}–{hi:.2f}]" if n else "—"


def load(p: Path) -> dict:
    return {r["ecg_id"]: r for r in map(json.loads, p.read_text().splitlines())}


def main(root: Path, mg_p: Path, core_p: Path) -> None:
    recs = [r for r in json.load((root / "d400_records.json").open()) if r["split"] == "check"]
    mg, core = load(mg_p), load(core_p)
    recs = [r for r in recs if r["ecg_id"] in mg and r["ecg_id"] in core]
    if not recs:
        sys.exit("no check record has both answers yet")
    none = dict.fromkeys(CATS, False)
    sys_ = {"MedGemma PNG": {i: (mg[i]["answer"] or none) for i in mg},
            "ядро PNG": {i: (core[i]["photo_cats"] or none) for i in core},
            "ядро сигнал": {i: core[i]["signal_cats"] for i in core}}
    print(f"check: {len(recs)} записей; неразборчивых ответов модели: {sum(mg[r['ecg_id']]['answer'] is None for r in recs)}; "
          f"отказов ядра по PNG: {sum('refused' in core[r['ecg_id']] for r in recs)}; "
          f"под воротами фото: {sum(bool((core[r['ecg_id']].get('photo') or {}).get('gated')) for r in recs)}")
    print(f"время на лист, медиана: MedGemma {statistics.median(mg[r['ecg_id']]['sec'] for r in recs):.0f} с, "
          f"ядро PNG {statistics.median(core[r['ecg_id']]['sec'] for r in recs):.0f} с\n")
    print("| категория | система | чувствительность | специфичность |\n|---|---|---|---|")
    verdict = {}
    for c in CATS:
        pos = [r["ecg_id"] for r in recs if c in r["cats"]]
        neg = [r["ecg_id"] for r in recs if c not in r["cats"]]
        res = {}
        for name, ans in sys_.items():
            tp = sum(ans[i][c] for i in pos)
            tn = sum(not ans[i][c] for i in neg)
            res[name] = (tp, len(pos), tn, len(neg))
            print(f"| {c} | {name} | {rate(tp, len(pos))} | {rate(tn, len(neg))} |")
        tp, npos, tn, nneg = res["MedGemma PNG"]
        ctp = res["ядро PNG"][0]
        ok = (tp / npos - ctp / npos >= 0.15) and tn / nneg >= 0.90 and wilson(tn, nneg)[0] >= 0.80
        verdict[c] = ok
    print("\nКритерий D400 (чувств. MG − ядро PNG ≥ 0.15, спец. MG ≥ 0.90, нижн. граница ≥ 0.80):")
    for c in CATS:
        print(f"- {c}: {'полезна' if verdict[c] else 'не полезна'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
