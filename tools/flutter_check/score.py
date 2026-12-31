"""D440 B: the one-time acceptance, by the conditions written before the code.

    python tools/flutter_check/score.py <list.json> <rows.0.jsonl> ..."""
from __future__ import annotations

import json
import sys
from pathlib import Path

RECORDS = 15122
FLUTTER = {"164890007", "AFLT", "51"}
AF = {"164889003", "AFIB", "50"}
OTHER_FAST = {"426761007", "713422000", "426995002", "233896004", "233897008", "PSVT", "SVTAC", "SVARR", "54", "55"}   # SVT, atrial tachycardia, AVNRT ...
DOUBT = "Возможно трепетание"
SINUS = "синусовая вероятнее"


def key(r: dict) -> str:
    return f"{r['db']} {r['name']}"


def score(rows: list[dict], expected: int = RECORDS) -> dict:
    read = [r for r in rows if "error" not in r]
    named = [r for r in read if r.get("old")]
    false = [r for r in named if not (FLUTTER | AF) & set(r["dx"])]
    true = [r for r in named if FLUTTER & set(r["dx"])]

    def doubted(v):
        return [r for r in v if (r["new"] or "").startswith(DOUBT)]

    def share(v):
        return len(doubted(v)) / max(1, len(v))

    def outside(v):
        return [r for r in v if r["db"] != "chap"]
    lost = [key(r) for r in read if "old" in r and (r["old"] is None) != (r["new"] is None)]
    differ = [key(r) for r in read if "same" in r and not r["same"]]
    conditions = {
        "the whole list": len(rows) == expected,
        "1: firm false flutters at least 50 % fewer": bool(false) and share(false) >= 0.5,
        "1: outside Chapman at least 40 % fewer": bool(outside(false)) and share(outside(false)) >= 0.4,
        "2: at most 8 % of the true ones doubted": bool(true) and share(true) <= 0.08,
        "2: no name gone": not lost,
        "3: nothing else differs": not differ,
        "3: errors <= 0.5 %": len(rows) - len(read) <= 0.005 * len(rows),
    }

    def count(v):
        return f"{len(doubted(v))} of {len(v)}"
    said = [r for r in doubted(named) if SINUS in r["new"]]
    return {"records": len(rows), "errors": len(rows) - len(read), "flutter named": len(named),
            "false doubted": count(false), "false doubted outside Chapman": count(outside(false)),
            "true doubted": count(true), "true doubted outside Chapman": count(outside(true)),
            "AF records called flutter, doubted": count([r for r in named if AF & set(r["dx"]) and not FLUTTER & set(r["dx"])]),
            "5 s records: false, true": [count([r for r in v if r["seconds"] < 9]) for v in (false, true)],
            "'sinus rather' said of a labelled flutter": [f"{key(r)} {r['hr']}" for r in said if FLUTTER & set(r["dx"])],
            "'sinus rather' said of a labelled SVT / atrial tachycardia": [f"{key(r)} {r['hr']}" for r in said if OTHER_FAST & set(r["dx"])],
            "gone": lost, "differ": differ, "conditions": conditions, "accepted": all(conditions.values())}


if __name__ == "__main__":
    got = [json.loads(line) for p in sys.argv[2:] for line in Path(p).read_text(encoding="utf-8").splitlines()]
    if sorted(map(key, got)) != sorted(key(q) for q in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))):
        sys.exit("the rows are not those of the list - no result")
    print(json.dumps(score(got), ensure_ascii=False, indent=1))
