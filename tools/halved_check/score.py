"""D434: the one-time acceptance of the halved-rate change, by rules written before the run (DECISIONS D434).

    python tools/halved_check/score.py <list.json> <wrong.txt> <true_alerts.txt> <acc.0.jsonl> <acc.1.jsonl> ...

wrong.txt: the names whose new rate is wrong on the trace, one per line (every changed record is looked at first; an empty
file means none was wrong); true_alerts.txt: those whose lost alert was true on the trace. Rows are those of check.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

FLUTTER = "164890007"


def score(rows: list[dict], wrong: set[str], true_alert: set[str] = frozenset()) -> dict:
    bad = [(r["db"], r["name"], r["error"]) for r in rows if r.get("error")]
    ok = [r for r in rows if not r.get("error")]
    for r in ok:
        r.setdefault("old", r["new"])
    half = [r for r in ok if r["svt"] and r["counted"] >= 1.7 * r["old"]["n"] and r["counted"] >= 27]
    fixed = [r for r in half if abs(r["new"]["n"] - r["counted"]) <= 0.15 * r["counted"]]
    moved = [r for r in ok if abs((r["new"]["hr"] or 0) - (r["old"]["hr"] or 0)) > 5]
    farther = [r["name"] for r in moved if abs(r["new"]["n"] - r["counted"]) > abs(r["old"]["n"] - r["counted"])]
    normal = [r for r in ok if r["normal"]]
    normal_moved = [r["name"] for r in normal if r in moved]
    normal_alerts = [r["name"] for r in normal if set(r["new"]["al"]) - set(r["old"]["al"])]
    lost = [(r["name"], sorted(set(r["old"]["al"]) - set(r["new"]["al"]))) for r in ok
            if set(r["old"]["al"]) - set(r["new"]["al"])]

    def named_only(r):      # the flutter / short QT names at a high rate, and nothing measured
        old = set(r["old"]["codes"])
        return r["new"]["hr"] == r["old"]["hr"] and (((r["old"]["hr"] or 0) > 170 and "atrial_flutter" in old)
                                                     or {"short_qt", "supraventricular_tachycardia"} <= old)
    stray = [r["name"] for r in ok if r.get("same") is False and not r["acted"] and not named_only(r)]
    fl = [r for r in ok if FLUTTER in r["dx"] and "atrial_flutter" in r["old"]["codes"]]
    fl_lost = [r["name"] for r in fl if "atrial_flutter" not in r["new"]["codes"]]
    c = {"1: halved SVT put right >= 80 %": bool(half) and len(fixed) >= 0.8 * len(half),
         "2: every new rate nearer to the count": not farther,
         "2: wrong on the trace <= 5 %": len(wrong & {r["name"] for r in moved}) <= 0.05 * max(1, len(moved)),
         "3: normal records moved <= 0.1 %": len(normal_moved) <= 0.001 * len(normal),
         "3: no new alert on a normal record": not normal_alerts,
         "4: no true alert lost": not true_alert & {n for n, _ in lost},
         "5: nothing else changed": not stray,
         "6: flutter kept where labelled (>= 98 %)": len(fl_lost) <= 0.02 * len(fl),
         "errors <= 0.5 %, none on SVT": len(bad) <= 0.005 * len(rows) and not any(r["svt"] for r in rows if r.get("error"))}
    return {"records": len(rows), "errors": bad, "halved": len(half), "put right": len(fixed),
            "not put right": [r["name"] for r in half if r not in fixed], "moved": sorted(r["name"] for r in moved),
            "farther": farther, "wrong on the trace": sorted(wrong), "normal": len(normal), "normal moved": normal_moved,
            "alerts lost": lost, "stray": stray, "flutter labelled and named": len(fl), "flutter name lost": fl_lost,
            "conditions": c, "accepted": all(c.values())}


if __name__ == "__main__":
    names = sorted((q["db"], q["name"]) for q in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    seen_wrong = set(Path(sys.argv[2]).read_text(encoding="utf-8").split())
    true_alerts = set(Path(sys.argv[3]).read_text(encoding="utf-8").split())
    records = [json.loads(line) for name in sys.argv[4:] for line in Path(name).read_text(encoding="utf-8").splitlines()]
    if sorted((r["db"], r["name"]) for r in records) != names or len(set(names)) != len(names):
        sys.exit(f"an incomplete or doubled run: {len(records)} records, {len(names)} expected - no result")
    print(json.dumps(score(records, seen_wrong, true_alerts), ensure_ascii=False, indent=1))
