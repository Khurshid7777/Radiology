"""D437: the one-time acceptance, by rules written before the run.

    python tools/no_qrs_check/score.py view  <list.json> <real.0.jsonl> ...
    python tools/no_qrs_check/score.py real  <list.json> <verdicts.txt> <real.0.jsonl> ...
    python tools/no_qrs_check/score.py erased <list.json> <erased.0.jsonl> ...
    python tools/no_qrs_check/score.py alarms <list.json> <alarms.0.jsonl> ...

verdicts.txt: ``<db> <name> <words>`` for every record of ``view``, in the order asked:
  quiet         true / false   for as long as the rule says no lead shows a QRS of a living rhythm (standstill, fibrillation, the
                               broad waves of an escape rhythm); false: ordinary beats are there, or the strip is empty / off
  lost:<code>   false / covered / true   this alert that went was wrong; it was right and one of the new ones asks for the same or
                               more, just as urgently; it was right and nothing like it is left (a true one lost)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

WORDS = {"quiet": ("true", "false"), "lost": ("false", "covered", "true")}
STANDSTILL = {"rhythm_unread", "ventricular_pause", "ventricular_fibrillation", "severe_bradycardia"}
MAY_BE_SAID = {"no_ecg_signal", "rhythm_unread", "poor_quality_signal", "lead_reversal_la_ra", "lead_reversal_ra_ll"}   # without a beat
NOTHING = "record has no valid samples"             # the one error that takes a Challenge record out of the count
FALSE_ALARMS_MAX, TRUE_ALARMS_MIN = 0.25, 0.80      # of the Challenge records, written after the even and before the odd ones


def key(r: dict) -> str:
    return f"{r['db']} {r['name']}"


def questions(rows: list[dict]) -> dict[str, list[str]]:
    return {key(r): ["quiet"] + [f"lost:{c}" for c in sorted(set(r["old"]["al"]) - set(r["new"]["al"]))]
            for r in sorted(rows, key=key) if r.get("spoke")}


def score_real(rows: list[dict], said: dict[str, list[str]]) -> dict:
    ask = questions(rows)
    if set(ask) != set(said) or any(
            len(said[k]) != len(q) or any(w not in WORDS[x.split(":")[0]] for w, x in zip(said[k], q, strict=True)) for k, q in ask.items()):
        raise ValueError(f"verdicts do not fit: missing {sorted(set(ask) - set(said))[:5]}, extra {sorted(set(said) - set(ask))[:5]}")
    by = {key(r): r for r in rows}
    wrong = [k for k, w in said.items() if w[0] == "false"]
    undue = [k for k in wrong if set(by[k]["new"]["al"]) - set(by[k]["old"]["al"])]
    bare = [k for k in ask if by[k]["old"]["al"] and not by[k]["new"]["al"]]
    # a silence that is none covers nothing
    went = {w: [f"{k} {q[5:]}" for k, qs in ask.items() for q, x in zip(qs, said[k], strict=True) if q.startswith("lost:")
                and w == ("true" if x == "covered" and (k in wrong or not by[k]["new"]["al"]) else x)] for w in WORDS["lost"]}
    stray = [key(r) for r in rows if r.get("same") is False and not r["spoke"]]
    bad = [(key(r), r["error"]) for r in rows if "error" in r]
    c = {"1: undue new alerts <= 0.02 %": len(undue) <= 0.0002 * len(rows), "2: no true alert lost, no record left bare": not went["true"] and not bare,
         "5: nothing else changed": not stray, "5: errors <= 0.5 %": len(bad) <= 0.005 * len(rows)}
    return {"records": len(rows), "spoke": len(ask), "no red alert before": [k for k in ask if not by[k]["old"]["al"]],
            "none now": [k for k in ask if not by[k]["new"]["al"]], "not a silence": wrong, "undue": undue,
            "alerts gone": went, "compared whole": sum("same" in r for r in rows), "stray": stray, "errors": bad,
            "conditions": c, "accepted": all(c.values())}


def score_erased(rows: list[dict]) -> dict:
    bad, tried = [(key(r), r["error"]) for r in rows if "error" in r], len(rows)
    rows, out = [r for r in rows if "all new" in r], {}
    ok = bool(rows) and len(bad) <= 0.005 * tried
    for mode in ("all", "first", "tail"):
        share = {w: sum(bool(STANDSTILL & set(r[f"{mode} {w}"]["al"])) for r in rows) / max(1, len(rows)) for w in ("old", "new")}
        named = [key(r) for r in rows if set(r[f"{mode} new"]["codes"]) - MAY_BE_SAID]
        out[mode] = {"alert": share, "something still named": named if mode != "tail" else len(named), "missed": [key(r) for r in rows if not STANDSTILL & set(r[f"{mode} new"]["al"])]}
        ok &= share["new"] >= 0.9 and (mode == "tail" or not named)
    return {"tried": tried, "errors": bad, "records": len(rows), **out, "accepted": bool(ok)}


def score_alarms(rows: list[dict]) -> dict:
    out = {"errors": [(r["name"], r["true"], r["error"]) for r in rows if "error" in r]}
    rows = [r for r in rows if NOTHING not in r.get("error", "")]
    for true in (True, False):
        x = [r for r in rows if r["true"] is true and (true or "error" not in r)]       # a true alarm that was not read is missed
        out["true" if true else "false"] = {
            "records": len(x), **{w: sum(bool(STANDSTILL & set(r[w]["al"])) for r in x if w in r) for w in ("old", "new")},
            "alerted now": [r["name"] for r in x if "new" in r and STANDSTILL & set(r["new"]["al"])]}
    t, f = out["true"], out["false"]
    return {**out, "accepted": bool(t["records"] and f["records"] and t["new"] >= TRUE_ALARMS_MIN * t["records"]
                                    and f["new"] <= FALSE_ALARMS_MAX * f["records"])}


def _rows(list_file: str, files: list[str]) -> list[dict]:
    names = sorted((q["db"], q["name"]) for q in json.loads(Path(list_file).read_text(encoding="utf-8")))
    rows = [json.loads(line) for name in files for line in Path(name).read_text(encoding="utf-8").splitlines()]
    if sorted((r["db"], r["name"]) for r in rows) != names or len(set(names)) != len(names):
        sys.exit(f"an incomplete or doubled run: {len(rows)} records, {len(names)} expected - no result")
    return rows


if __name__ == "__main__":
    what, listed, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    if what == "view":
        for k, q in questions(_rows(listed, rest)).items():
            print(k, *q)
        sys.exit()
    if what == "real":
        lines = [line.split() for line in Path(rest[0]).read_text(encoding="utf-8").splitlines() if line.strip()]
        if len({" ".join(w[:2]) for w in lines}) != len(lines):
            sys.exit("a record is named twice in the verdicts - no result")
        res = score_real(_rows(listed, rest[1:]), {" ".join(w[:2]): w[2:] for w in lines})
    else:
        res = {"erased": score_erased, "alarms": score_alarms}[what](_rows(listed, rest))
    print(json.dumps(res, ensure_ascii=False, indent=1))
