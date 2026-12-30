"""D440: the one-time acceptance of part A, by rules written before the run.

    python tools/artefact_check/score.py view  <list.json> <real.0.jsonl> ...                  the records to look at
    python tools/artefact_check/score.py real  <list.json> <verdicts.txt> <real.0.jsonl> ...
    python tools/artefact_check/score.py noise <list.json> <noise.0.jsonl> ...

A line of the verdicts: "<db> <name> <word>", of the beats after the change against the trace:
    right     every beat is marked and nothing else (a mark may stand anywhere in its QRS)
    better    not all of them, but no beat that was marked right was lost or moved off, and no false mark was added
    wrong     a true beat was lost or a false one added
    unclear   the trace does not say
and "alert" after it when a red alert that is new is not borne out by the trace, "lost" when one that is gone was."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

LOOK_AT = 100
RIGHT = 0.95
UNDUE_ALERTS = 0.0002
LESS = 0.60
ERRORS = 0.005
RATE_MOVED = 5.0         # a minute: such a record is always looked at, and must be answered
RECORDS = 15122          # the odd half
AT_LEAST = 300           # sinus rhythms and fibrillations of the noise list, each
WORDS = {"right", "better", "wrong", "unclear"}
AF_NAMES = {"atrial_fibrillation", "possible_atrial_fibrillation"}


def key(r: dict) -> str:
    return f"{r['db']} {r['name']}"


def alerts_moved(r: dict) -> bool:
    return set(r["old"]["al"]) != set(r["new"]["al"])


def rate_moved(r: dict) -> bool:
    a, b = r["old"].get("hr"), r["new"].get("hr")
    return (a is None) != (b is None) or a is not None and abs(a - b) > RATE_MOVED


def questions(rows: list[dict]) -> list[str]:
    """Every record whose beats differ, or a hundred of them drawn by lot; and every one whose alerts differ or whose rate moved."""
    changed = sorted(key(r) for r in rows if r.get("changed"))
    drawn = changed if len(changed) <= LOOK_AT else random.Random(440).sample(changed, LOOK_AT)
    return sorted({*drawn, *(key(r) for r in rows if r.get("changed") and (alerts_moved(r) or rate_moved(r)))})


def score_real(rows: list[dict], said: dict[str, list[str]], expected: int = RECORDS) -> dict:
    asked = questions(rows)
    if set(asked) != set(said) or any(not v or v[0] not in WORDS or set(v[1:]) - {"alert", "lost"} for v in said.values()):
        raise SystemExit("the verdicts do not answer the questions one by one - no result")
    changed = sorted(key(r) for r in rows if r.get("changed"))
    drawn = changed if len(changed) <= LOOK_AT else random.Random(440).sample(changed, LOOK_AT)
    count = {w: sum(said[k][0] == w for k in drawn) for w in sorted(WORDS)}
    errors = [key(r) for r in rows if "error" in r]
    touched = [key(r) for r in rows if "same" in r and not r["changed"] and not r["same"]]
    undue, lost = ([k for k in asked if w in said[k]] for w in ("alert", "lost"))
    moved = sorted(key(r) for r in rows if r.get("changed") and rate_moved(r))
    conditions = {
        "the whole list, and the change took part": len(rows) == expected and bool(changed),
        "1: beats right >= 95 % of those looked at": count["right"] >= RIGHT * len(drawn),
        "1: no right rate spoilt": not any(v[0] == "wrong" for v in said.values()) and not any(said[k][0] == "unclear" for k in moved),
        "1: undue new alerts <= 0.02 %": len(undue) <= UNDUE_ALERTS * len(rows),
        "1: no true alert lost": not lost,
        "3: nothing else differs": not touched,
        "3: errors <= 0.5 %": len(errors) <= ERRORS * len(rows),
    }
    return {"records": len(rows), "changed": len(changed), "looked at": len(drawn), "verdicts": count, "undue alerts": undue, "alerts lost": lost,
            "rate moved": moved, "wrong": [k for k in asked if said[k][0] == "wrong"], "touched": touched, "errors": errors, "conditions": conditions,
            "accepted": bool(rows) and all(conditions.values())}


def _off(a: dict, base: dict) -> bool:
    return a["hr"] is None or base["hr"] is not None and abs(a["hr"] - base["hr"]) > 10


def score_noise(rows: list[dict], least: int = AT_LEAST) -> dict:
    errors = [key(r) for r in rows if "error" in r]
    out, runs = {}, {w: [(x, r["base"]) for r in rows if r.get("what") == w for x in r["runs"]] for w in ("sinus", "AF")}

    def share(what, side, f):
        return sum(f(x[side], b) for x, b in runs[what]) / max(1, len(runs[what]))
    for what in ("sinus", "AF"):
        out[what] = {"runs": len(runs[what]), **{name: {s: round(share(what, s, f), 4) for s in ("old", "new")} for name, f in {
            "AF or flutter named": lambda a, b: bool((AF_NAMES | {"atrial_flutter"}) & set(a["codes"])),
            "AF named": lambda a, b: bool(AF_NAMES & set(a["codes"])),
            "rate off by more than 10": _off,
            "a red alert the clean record has not": lambda a, b: bool(set(a["al"]) - set(b["al"]))}.items()}}
    s, a = out["sinus"], out["AF"]
    count = {w: sum(r.get("what") == w for r in rows) for w in ("sinus", "AF")}
    conditions = {
        "enough records of each": min(count.values()) >= least,
        "2: false AF and flutter at least 60 % fewer": s["AF or flutter named"]["new"] <= (1 - LESS) * s["AF or flutter named"]["old"],
        "2: wrong rates at least 60 % fewer": s["rate off by more than 10"]["new"] <= (1 - LESS) * s["rate off by more than 10"]["old"],
        "2: true AF named no less": a["AF named"]["new"] >= a["AF named"]["old"],
        "3: errors <= 0.5 %": len(errors) <= ERRORS * len(rows),
    }
    return {"records": len(rows), **count, "skipped": sum(bool(r.get("skipped")) for r in rows), **{f"{w} runs": v for w, v in out.items()}, "errors": errors, "conditions": conditions,
            "accepted": bool(runs["sinus"]) and bool(runs["AF"]) and all(conditions.values())}


def _rows(listed: str, paths: list[str]) -> list[dict]:
    rows = [json.loads(line) for p in paths for line in Path(p).read_text(encoding="utf-8").splitlines()]
    want = sorted(key(q) for q in json.loads(Path(listed).read_text(encoding="utf-8")))
    if sorted(map(key, rows)) != want:
        raise SystemExit("the rows are not those of the list - no result")
    return rows


if __name__ == "__main__":
    what, listed, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    if what == "view":
        print(*questions(_rows(listed, rest)), sep="\n")
        sys.exit()
    if what == "real":
        lines = [line.split() for line in Path(rest[0]).read_text(encoding="utf-8").splitlines() if line.strip()]
        if len({" ".join(w[:2]) for w in lines}) != len(lines):
            sys.exit("a record is named twice in the verdicts - no result")
        res = score_real(_rows(listed, rest[1:]), {" ".join(w[:2]): w[2:] for w in lines})
    else:
        res = score_noise(_rows(listed, rest))
    print(json.dumps(res, ensure_ascii=False, indent=1))
