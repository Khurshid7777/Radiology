"""D439: the one-time acceptance, by rules written before the run.

    python tools/spike_check/score.py view    real|monitor <list.json> <rows.0.jsonl> ...
    python tools/spike_check/score.py real    <list.json> <verdicts.txt> <real.0.jsonl> ...
    python tools/spike_check/score.py monitor <list.json> <verdicts.txt> <monitor.0.jsonl> ...
    python tools/spike_check/score.py erased  <list.json> <erased.0.jsonl> ...
    python tools/spike_check/score.py known   <list.json> <monitor.0.jsonl> ...       a670s, the one real example

verdicts.txt: ``<db> <name> <words>`` (monitor: ``ch15 <name>@<second> <word>``), in the order asked:
  quiet         true / false            for as long as the rule says spikes (or artefacts as narrow) stand and no beat follows them
  lost:<code>   false / covered / true  as tools/no_qrs_check/score.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("no_qrs_score", Path(__file__).resolve().parents[1] / "no_qrs_check" / "score.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
STANDSTILL = S.STANDSTILL | {"pacing_without_answer"}
RHYTHMS = {"sinus_rhythm", "sinus_bradycardia", "sinus_tachycardia", "sinus_arrhythmia", "atrial_fibrillation", "atrial_flutter",
           "possible_atrial_fibrillation", "supraventricular_tachycardia", "wide_rhythm_unclear", "paced_rhythm", "ectopic_atrial_rhythm"}
PACED = {"10370003", "PACE"}


def score_real(rows: list[dict], said: dict[str, list[str]]) -> dict:
    res = S.score_real(rows, said)
    paced = {S.key(r) for r in rows if PACED & set(r.get("dx") or [])}
    wrong = res["not a silence"]
    res["paced"] = len(paced)
    res["conditions"]["1: ordinary beats called unanswered <= 0.02 %, of paced ones one at most"] = (
        len(wrong) <= 0.0002 * len(rows) and len(paced & set(wrong)) <= 1)
    return {**res, "accepted": all(res["conditions"].values())}


def score_erased(rows: list[dict]) -> dict:
    bad, tried = [(S.key(r), r["error"]) for r in rows if "error" in r], len(rows)
    rows = [r for r in rows if "new" in r]
    out = {"tried": tried, "errors": bad, "records": len(rows)}
    for w in ("old", "new"):
        red = [r for r in rows if STANDSTILL & set(r[w]["al"])]
        rhythm = [r for r in rows if (r[w]["hr"] or 0) >= 40 or RHYTHMS & set(r[w]["codes"])]
        out[w] = {"red": len(red) / max(1, len(rows)), "a rhythm or a rate is told": len(rhythm) / max(1, len(rows)),
                  "missed": [S.key(r) for r in rows if r not in red][:12]}
    ok = bool(rows) and len(bad) <= 0.005 * tried and out["new"]["red"] >= 0.9 and out["new"]["a rhythm or a rate is told"] <= 0.1
    return {**out, "accepted": bool(ok)}


def windows(rows: list[dict]) -> dict[str, dict]:
    return {f"{r['db']} {r['name']}@{w['at']}": w for r in rows for w in r.get("windows", []) if w["spoke"]}


def score_monitor(rows: list[dict], said: dict[str, list[str]]) -> dict:
    ask = windows(rows)
    if set(ask) != set(said) or any(len(v) != 1 or v[0] not in S.WORDS["quiet"] for v in said.values()):
        raise ValueError(f"verdicts do not fit: missing {sorted(set(ask) - set(said))[:5]}, extra {sorted(set(said) - set(ask))[:5]}")
    bad = [(r["name"], r["error"]) for r in rows if "error" in r]
    names = {k.split("@")[0] for k in ask}
    wrong = {k.split("@")[0] for k, v in said.items() if v[0] == "false"}
    return {"records": len(rows), "errors": bad, "windows seen": sum(r.get("seen", 0) for r in rows), "windows": len(ask),
            "spoke": sorted(names), "wrong": sorted(wrong), "no red alert": [k for k, w in ask.items() if not w["new"]["al"]],
            "result": "not tested: the rule never spoke" if not ask else "tested",
            "accepted": len(bad) <= 0.005 * len(rows) and len(wrong) <= 0.2 * len(names) and all(w["new"]["al"] for w in ask.values())}


def score_known(rows: list[dict]) -> dict:
    """a670s of the Challenge 2015, the one real record of failed capture: the window of its alarm must be red, and was not."""
    w = {k: v for k, v in windows(rows).items() if k.endswith(" a670s@290")}
    return {"a670s": w, "accepted": len(w) == 1 and all("pacing_without_answer" in v["new"]["al"] and not v["old"]["al"] for v in w.values())}


def _said(name: str) -> dict[str, list[str]]:
    lines = [line.split() for line in Path(name).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({" ".join(w[:2]) for w in lines}) != len(lines):
        sys.exit("a record is named twice in the verdicts - no result")
    return {" ".join(w[:2]): w[2:] for w in lines}


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "view":
        rows = S._rows(rest[1], rest[2:])
        for k, q in (S.questions(rows) if rest[0] == "real" else {k: ["quiet"] for k in windows(rows)}).items():
            print(k, *q)
        sys.exit()
    if what in ("erased", "known"):
        res = {"erased": score_erased, "known": score_known}[what](S._rows(rest[0], rest[1:]))
    else:
        res = {"real": score_real, "monitor": score_monitor}[what](S._rows(rest[0], rest[2:]), _said(rest[1]))
    print(json.dumps(res, ensure_ascii=False, indent=1))
