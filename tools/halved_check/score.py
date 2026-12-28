"""D434: the one-time acceptance of the halved-rate change, by rules written before the run (DECISIONS D434).

    python tools/halved_check/score.py view  <list.json> <acc.0.jsonl> ...              the records to look at on the trace
    python tools/halved_check/score.py score <list.json> <verdicts.txt> <acc.0.jsonl> ...

verdicts.txt, a line for each of them: "<db> <name> ok" or "... wrong" (is the new rate the one on the trace?), and for a record
that lost an alert a further word: "true" (the alert was right) or "false". A record not looked at, or a name that was not asked
for, stops the scoring. Rows are those of check.py; the sheets are scored by sheets.py.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

FLUTTER = {"164890007", "AFLT", "51"}
VIEWED = 60
# the names dropped above 175/min, the rate being the same; only "tachycardia" may stand in their place
GUARD = {"atrial_flutter", "short_qt", "possible_atrial_fibrillation", "sinus_arrhythmia", "left_atrial_enlargement",
         "right_atrial_enlargement"}
REGULAR = "Правильная тахикардия"
NAMES = {"supraventricular_tachycardia", "wide_complex_tachycardia", "wide_qrs_tachycardia", "ventricular_tachycardia",
         "ventricular_fibrillation", "sinus_tachycardia", "atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter",
         "paced_rhythm", "poor_quality_signal", "no_ecg_signal"}


def key(r: dict) -> str:
    return f"{r['db']} {r['name']}"


def _ok(rows: list[dict]) -> list[dict]:
    return [{**r, "old": r.get("old") or r["new"]} for r in rows if not r.get("error")]


def moved(ok: list[dict]) -> list[dict]:
    return [r for r in ok if abs((r["new"]["hr"] or 0) - (r["old"]["hr"] or 0)) > 5]


def lost_alerts(r: dict) -> list[str]:
    return sorted(set(r["old"]["al"]) - set(r["new"]["al"]))


def to_view(rows: list[dict]) -> dict[str, list[str]]:
    """{record: alerts lost}: every moved one (a random VIEWED of more), every moved normal one, every one with a lost alert."""
    ok = _ok(rows)
    m = sorted(key(r) for r in moved(ok))
    m = m if len(m) <= VIEWED else random.Random(434).sample(m, VIEWED)
    m += [key(r) for r in moved(ok) if r["normal"]]
    return {key(r): lost_alerts(r) for r in ok if key(r) in set(m) or lost_alerts(r)}


def score(rows: list[dict], verdicts: dict[str, list[str]]) -> dict:
    ask = to_view(rows)
    need = {k: 2 if lost else 1 for k, lost in ask.items()}
    if set(verdicts) != set(need) or any(len(verdicts[k]) != n or verdicts[k][0] not in ("ok", "wrong")
                                         or (n == 2 and verdicts[k][1] not in ("true", "false")) for k, n in need.items()):
        raise ValueError(f"verdicts do not fit: missing {sorted(set(need) - set(verdicts))[:5]}, "
                         f"not asked for {sorted(set(verdicts) - set(need))[:5]}, or a wrong word")
    bad = [(r["db"], r["name"], r["error"]) for r in rows if r.get("error")]
    ok = _ok(rows)
    fast = [r for r in ok if r["svt"] and r["counted"] * 60 >= 160 * r["dur"]]
    half = [r for r in fast if r["old"]["n"] >= 5 and 1.7 <= r["counted"] / r["old"]["n"] <= 2.4]
    fixed = [r for r in half if abs(r["new"]["n"] - r["counted"]) <= 0.15 * r["counted"]]
    change = moved(ok)
    farther = [key(r) for r in change if abs(r["new"]["n"] - r["counted"]) > abs(r["old"]["n"] - r["counted"])]
    seen = [k for k in ask if k in {key(r) for r in change}]
    wrong = [k for k in seen if verdicts[k][0] == "wrong"]
    normal = [r for r in ok if r["normal"]]
    normal_wrong = [key(r) for r in normal if key(r) in wrong]
    normal_alerts = [key(r) for r in normal if set(r["new"]["al"]) - set(r["old"]["al"]) and not (key(r) in seen and verdicts[key(r)][0] == "ok")]
    true_lost = [k for k, lost in ask.items() if lost and verdicts[k][1] == "true"]

    def allowed(r):
        old, new = set(r["old"]["codes"]), set(r["new"]["codes"])
        texts = set(r["new"]["texts"]) - set(r["old"]["texts"])
        return ((old != new or bool(texts)) and r["new"]["hr"] == r["old"]["hr"] and r["new"]["al"] == r["old"]["al"] and old - new <= GUARD
                and new - old <= ({"sinus_tachycardia"} if (old - new) & {"atrial_flutter", "possible_atrial_fibrillation"} else set())
                and all(t.startswith(REGULAR) for t in texts))
    stray = [key(r) for r in ok if r.get("same") is False and not r["acted"] and not allowed(r)]
    nameless = [key(r) for r in ok if (r["new"]["hr"] or 0) > 100 and NAMES & set(r["old"]["codes"]) and not NAMES & set(r["new"]["codes"])]
    fl = [r for r in ok if FLUTTER & set(r["dx"]) and "atrial_flutter" in r["old"]["codes"]]
    fl_lost = [key(r) for r in fl if "atrial_flutter" not in r["new"]["codes"]]
    c = {"1: halved SVT put right >= 80 %": bool(half) and len(fixed) >= 0.8 * len(half),
         "2: every new rate nearer to the count": not farther,
         "2: wrong on the trace <= 5 % of those viewed": len(wrong) <= 0.05 * len(seen),
         "3: normal records moved wrongly <= 0.1 %": len(normal_wrong) <= 0.001 * len(normal),
         "3: no new alert on a normal record": not normal_alerts,
         "4: no true alert lost": not true_lost,
         "5: nothing else changed": not stray,
         "5: no fast record left without a rhythm name": not nameless,
         "6: flutter kept where labelled (>= 98 %)": len(fl_lost) <= 0.02 * len(fl),
         "errors <= 0.5 %, none on SVT": len(bad) <= 0.005 * len(rows) and not any(r["svt"] for r in rows if r.get("error"))}
    return {"records": len(rows), "errors": bad, "fast SVT": len(fast), "halved": len(half), "put right": len(fixed),
            "not put right": [key(r) for r in half if r not in fixed],
            "fast SVT with hardly a beat found (cause C)": [key(r) for r in fast if r["old"]["n"] < 5],
            "fast SVT, another ratio, not near the count": [
                key(r) for r in fast if r["old"]["n"] >= 5 and r not in half and abs(r["new"]["n"] - r["counted"]) > 0.15 * r["counted"]],
            "acted": sum(r["acted"] for r in ok), "moved": len(change), "viewed": len(seen), "wrong": wrong, "farther": farther,
            "normal": len(normal), "normal moved": [key(r) for r in change if r["normal"]],
            "alerts lost": {k: v for k, v in ask.items() if v}, "stray": stray, "nameless": nameless,
            "flutter labelled and named": len(fl), "flutter name lost": fl_lost, "conditions": c, "accepted": all(c.values())}


def _rows(list_file: str, files: list[str]) -> list[dict]:
    names = sorted((q["db"], q["name"]) for q in json.loads(Path(list_file).read_text(encoding="utf-8")))
    rows = [json.loads(line) for name in files for line in Path(name).read_text(encoding="utf-8").splitlines()]
    if sorted((r["db"], r["name"]) for r in rows) != names or len(set(names)) != len(names):
        sys.exit(f"an incomplete or doubled run: {len(rows)} records, {len(names)} expected - no result")
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "view":
        for k, lost in sorted(to_view(_rows(sys.argv[2], sys.argv[3:])).items()):
            print(k, *lost)
    else:
        said = [line.split() for line in Path(sys.argv[3]).read_text(encoding="utf-8").splitlines() if line.strip()]
        print(json.dumps(score(_rows(sys.argv[2], sys.argv[4:]), {" ".join(w[:2]): w[2:] for w in said}),
                         ensure_ascii=False, indent=1))
