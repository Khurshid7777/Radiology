"""D401: the acceptance numbers — photo pathological Q before/after against the signal, and the other criteria.

    python tools/q_photo_d401/compare.py WORK_DIR      (reads before*.jsonl, after*.jsonl)
A gated photo (the site calls it unreadable) counts as "nothing found", as in D400.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

Q, BRUGADA = "pathological_q_waves", "brugada_pattern"
BENIGN = {"sinus_rhythm", "sinus_arrhythmia"}


def wilson_lo(k: int, n: int) -> float:
    if n == 0:
        return 0.0
    z, p = 1.96, k / n
    d = 1 + z * z / n
    return max(0.0, (p + z * z / (2 * n)) / d - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d)


def load(w: Path, tag: str) -> dict:
    return {r["ecg_id"]: r for p in sorted(w.glob(f"{tag}*.jsonl")) for r in map(json.loads, p.read_text().splitlines())}


def codes(s: dict) -> set:
    return set() if s["gated"] else set(s["codes"])


def main(w: Path) -> None:
    bef, aft = load(w, "before"), load(w, "after")
    ids = sorted(set(bef) & set(aft))
    mi = [i for i in ids if aft[i]["group"] == "mi"]
    non = [i for i in ids if aft[i]["group"] != "mi"]
    norm = [i for i in ids if aft[i]["group"] == "norm"]
    print(f"записей: {len(ids)} (MI {len(mi)}, без MI {len(non)}, из них NORM {len(norm)}); "
          f"под воротами фото: {sum(aft[i]['photo']['gated'] for i in ids)}")
    sens = {k: sum(Q in codes(d[i][src]) for i in mi) for k, d, src in
            (("фото до", bef, "photo"), ("фото после", aft, "photo"), ("сигнал", aft, "signal"))}
    spec = {k: sum(Q not in codes(d[i][src]) for i in non) for k, d, src in
            (("фото до", bef, "photo"), ("фото после", aft, "photo"), ("сигнал", aft, "signal"))}
    for k, tp in sens.items():
        print(f"{k}: Q чувствительность {tp}/{len(mi)} = {tp / len(mi):.2f}; "
              f"специфичность {spec[k]}/{len(non)} = {spec[k] / len(non):.2f} (нижн. {wilson_lo(spec[k], len(non)):.2f})")
    brug = sum(BRUGADA in codes(aft[i]["photo"]) for i in ids)
    brug_b = sum(BRUGADA in codes(bef[i]["photo"]) for i in ids)
    new_norm = {i: sorted(codes(aft[i]["photo"]) - codes(bef[i]["photo"]) - BENIGN) for i in norm}
    new_norm = {i: v for i, v in new_norm.items() if v}
    sig_same = sum(aft[i]["signal"] == bef[i]["signal"] for i in ids)
    changed = Counter(c for i in ids for c in codes(aft[i]["photo"]) ^ codes(bef[i]["photo"]))
    print(f"brugada по фото: до {brug_b}, после {brug}; NORM с новой находкой по фото: {len(new_norm)} {new_norm}")
    print(f"сводки по сигналу совпали: {sig_same}/{len(ids)}; изменившиеся коды фото (до ⊕ после): {dict(changed)}")
    s, n = sens["фото после"] / len(mi), sens["сигнал"] / len(mi)
    crit = {1: s >= 0.25 and s >= 0.5 * n,
            2: spec["фото после"] / len(non) >= 0.95 and wilson_lo(spec["фото после"], len(non)) >= 0.90,
            3: brug <= 1, 4: len(new_norm) <= 3, 5: sig_same == len(ids)}
    print("критерии D401 (5 — без набора тестов):", {k: "да" if v else "НЕТ" for k, v in crit.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
