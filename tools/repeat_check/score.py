"""D435: the one-time acceptance of the beats found by the repeat of the signal, by rules written before the run.

    python tools/repeat_check/score.py view  <list.json> <acc.0.jsonl> ...                 the records to look at on the trace
    python tools/repeat_check/score.py score <list.json> <verdicts.txt> <acc.0.jsonl> ...

verdicts.txt, one line for each record of ``view``, its words in the order asked:
  rate   ok / wrong      the new rate is within 10 % of the one on the trace (records whose beats were found by the repeat)
  alarm  due / undue     a new alert: there is a tachycardia, a fibrillation, a pause or an arrest on the trace, or there is not
  lost   true / false    an alert that went was right, or was not (it came from beats read wrongly); the loss of an alert of a
                         ventricular fibrillation or a tachycardia is never excused
A record not looked at, or a name not asked for, stops the scoring.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

WORDS = {"rate": ("ok", "wrong"), "alarm": ("due", "undue"), "lost": ("true", "false")}
LOUD = {"ventricular_fibrillation", "ventricular_tachycardia", "wide_complex_tachycardia"}


def key(r: dict) -> str:
    return f"{r['db']} {r['name']}"


def _ok(rows: list[dict]) -> list[dict]:
    return [{**r, "old": r.get("old") or r["new"]} for r in rows if not r.get("error")]


def questions(rows: list[dict]) -> dict[str, list[str]]:
    out = {}
    for r in _ok(rows):
        old, new = set(r["old"]["al"]), set(r["new"]["al"])
        q = ["rate"] * r["acted"] + ["alarm"] * bool(new - old) + ["lost"] * bool(old - new)
        if q:
            out[key(r)] = q
    return out


def score(rows: list[dict], said: dict[str, list[str]]) -> dict:
    ask = questions(rows)
    if set(said) != set(ask) or any(len(said[k]) != len(q) or any(w not in WORDS[x] for w, x in zip(said[k], q, strict=True))
                                    for k, q in ask.items()):
        raise ValueError(f"verdicts do not fit: missing {sorted(set(ask) - set(said))[:5]}, not asked for "
                         f"{sorted(set(said) - set(ask))[:5]}, or a wrong word")
    v = {k: dict(zip(q, said[k], strict=True)) for k, q in ask.items()}
    bad = [(r["db"], r["name"], r["error"]) for r in rows if r.get("error")]
    ok = _ok(rows)
    acted = [r for r in ok if r["acted"]]
    targets = [r for r in ok if r["fast"] and r["counted"] * 60 >= 130 * r["dur"] and r["old"]["n"] < 5]
    right = [key(r) for r in targets if v.get(key(r), {}).get("rate") == "ok"]
    silent = [key(r) for r in ok if r["new"]["n"] < 3 and not r["new"]["al"] and "no_ecg_signal" not in r["new"]["codes"]]
    silent += [key(r) for r in targets if not (LOUD | {"rhythm_unread"}) & set(r["new"]["al"])]
    wrong = [key(r) for r in acted if v[key(r)]["rate"] == "wrong"]
    calm = [k for k in wrong if (next(r for r in acted if key(r) == k)["new"]["hr"] or 0) <= 100]
    quiet = [key(r) for r in acted if (r["new"]["hr"] or 0) > 100 and not LOUD & set(r["new"]["al"])]
    sinus = [key(r) for r in ok if r["sinus"] and r.get("same") is False]
    undue = [k for k, a in v.items() if a.get("alarm") == "undue"]
    lost = [k for k, a in v.items() if a.get("lost") == "true"]
    lost += [key(r) for r in ok if LOUD & (set(r["old"]["al"]) - set(r["new"]["al"])) and key(r) not in lost]
    ptb = [r for r in ok if r.get("ge") and r["new"]["hr"] != r["old"]["hr"]]
    worse = [key(r) for r in ptb if r["new"]["hr"] is None
             or abs(r["new"]["hr"] - r["ge"]) > (abs(r["old"]["hr"] - r["ge"]) if r["old"]["hr"] else 0.1 * r["ge"])]
    stray = [key(r) for r in ok if r.get("same") is False and not r["acted"] and not r["unread"]]
    c = {"1: the rate of the unread tachycardias right >= 70 %": bool(targets) and len(right) >= 0.7 * len(targets),
         "1: no unread record, no unread tachycardia without an alert": not silent,
         "2: wrong rates <= 10 % of those found by the repeat": bool(acted) and len(wrong) <= 0.1 * len(acted),
         "2: no fast rhythm called a calm one, none above 100/min without an alert": not calm and not quiet,
         "3: records with sinus labels only: no change": not sinus,
         "3: undue new alerts <= 0.02 %": len(undue) <= 0.0002 * len(rows),
         "4: no true alert lost": not lost,
         "5: no rate farther from GE 12SL": not worse,
         "6: nothing else changed": not stray,
         "errors <= 0.5 %, none of a tachycardia, none by the change": len(bad) <= 0.005 * len(rows) and not any(
             r["fast"] or r.get("only with the change") for r in rows if r.get("error"))}
    return {"records": len(rows), "errors": bad, "found by the repeat": len(acted), "wrong": wrong, "calm": calm, "quiet": quiet,
            "unread tachycardias": len(targets), "right": len(right), "not right": [key(r) for r in targets if key(r) not in right],
            "silent": silent, "sinus changed": sinus, "new unread alert": [key(r) for r in ok if r["unread"]], "undue alerts": undue,
            "true alerts lost": lost, "PTB-XL rates changed": [(key(r), r["old"]["hr"], r["new"]["hr"], r["ge"]) for r in ptb],
            "farther from GE": worse, "stray": stray, "conditions": c, "accepted": all(c.values())}


def _rows(list_file: str, files: list[str]) -> list[dict]:
    names = sorted((q["db"], q["name"]) for q in json.loads(Path(list_file).read_text(encoding="utf-8")))
    rows = [json.loads(line) for name in files for line in Path(name).read_text(encoding="utf-8").splitlines()]
    if sorted((r["db"], r["name"]) for r in rows) != names or len(set(names)) != len(names):
        sys.exit(f"an incomplete or doubled run: {len(rows)} records, {len(names)} expected - no result")
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "view":
        for k, q in sorted(questions(_rows(sys.argv[2], sys.argv[3:])).items()):
            print(k, *q)
    else:
        lines = [line.split() for line in Path(sys.argv[3]).read_text(encoding="utf-8").splitlines() if line.strip()]
        print(json.dumps(score(_rows(sys.argv[2], sys.argv[4:]), {" ".join(w[:2]): w[2:] for w in lines}),
                         ensure_ascii=False, indent=1))
