"""D436: the one-time acceptance of the beats taken from the other leads, by rules written before the run.

    python tools/vote_check/score.py view  <list.json> <acc.0.jsonl> ...                 the records to look at on the trace
    python tools/vote_check/score.py score <list.json> <verdicts.txt> <acc.0.jsonl> ...

verdicts.txt, one line for each record of ``view``, its words in the order asked:
  rate   ok / wrong / spoilt   the added beats are QRS complexes and the rate is within 10 % of the trace; it is not; it is not,
                               and the rate before was
  alarm:<code>  due / undue    what this new alert names is on the trace, or is not
  lost:<code>   true / false   this alert that went was right, or was not
  ge     spikes / beats        a paced record whose old rate was half that of GE 12SL and whose new one is farther from it: GE
                               counted the spikes, or there are as many beats as GE says
Asked: rate - where it moved by more than 5/min or two beats and more were added (of more than 80 such records, 80 drawn by a
fixed seed, all those whose alerts changed and all in which fewer than four beats had been found). A record not looked at, or a name not asked for, stops the scoring.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

WORDS = {"rate": ("ok", "wrong", "spoilt"), "alarm": ("due", "undue"), "lost": ("true", "false"), "ge": ("spikes", "beats")}
LOOK_AT = 80


def key(r: dict) -> str:
    return f"{r['db']} {r['name']}"


def _ok(rows: list[dict]) -> list[dict]:
    return [{**r, "old": r.get("old") or r["new"]} for r in rows if not r.get("error")]


def _moved(r: dict) -> bool:
    a, b = r["old"]["hr"], r["new"]["hr"]
    return (a is None) != (b is None) or (a is not None and abs(a - b) > 5)


def _farther(r: dict) -> bool:
    if not r.get("ge") or r["new"]["hr"] == r["old"]["hr"]:
        return False
    was = abs(r["old"]["hr"] - r["ge"]) if r["old"]["hr"] else 0.1 * r["ge"]
    return r["new"]["hr"] is None or abs(r["new"]["hr"] - r["ge"]) > was


def _ge_doubled(r: dict) -> bool:
    return _farther(r) and "PACE" in r["dx"] and bool(r["old"]["hr"]) and 1.8 <= r["ge"] / r["old"]["hr"] <= 2.2


def questions(rows: list[dict]) -> dict[str, list[str]]:
    out, big = {}, []
    for r in sorted(_ok(rows), key=key):
        old, new = set(r["old"]["al"]), set(r["new"]["al"])
        q = [f"alarm:{c}" for c in sorted(new - old)] + [f"lost:{c}" for c in sorted(old - new)] + ["ge"] * _ge_doubled(r)
        if r["acted"] and (_moved(r) or r["new"]["n"] - r["old"]["n"] >= 2):
            big.append(key(r))
        if q:
            out[key(r)] = q
    few = {key(r) for r in _ok(rows) if r["acted"] and r["old"]["n"] < 4}
    look = big if len(big) <= LOOK_AT else random.Random(436).sample(big, LOOK_AT) + [k for k in big if k in out or k in few]
    for k in dict.fromkeys(look):
        out[k] = ["rate", *out.get(k, [])]
    return out


def score(rows: list[dict], said: dict[str, list[str]]) -> dict:
    ask = questions(rows)
    if set(said) != set(ask) or any(len(said[k]) != len(q) or any(w not in WORDS[x.split(":")[0]] for w, x in zip(said[k], q, strict=True))
                                    for k, q in ask.items()):
        raise ValueError(f"verdicts do not fit: missing {sorted(set(ask) - set(said))[:5]}, not asked for "
                         f"{sorted(set(said) - set(ask))[:5]}, or a wrong word")
    v = {k: dict(zip(q, said[k], strict=True)) for k, q in ask.items()}
    bad = [(r["db"], r["name"], r["error"]) for r in rows if r.get("error")]
    ok = _ok(rows)
    rate = {k: a["rate"] for k, a in v.items() if "rate" in a}
    good = [k for k, w in rate.items() if w == "ok"]
    spoilt = [k for k, w in rate.items() if w == "spoilt"]
    sinus = [r for r in ok if r["sinus"]]
    sinus_moved = [key(r) for r in sinus if _moved(r)]
    sinus_alarm = [key(r) for r in sinus if set(r["new"]["al"]) - set(r["old"]["al"])]
    undue = [k for k, a in v.items() if any(q.startswith("alarm:") and w == "undue" for q, w in a.items())]
    lost = [f"{k} {q[5:]}" for k, a in v.items() for q, w in a.items() if q.startswith("lost:") and w == "true"]
    ptb = [r for r in ok if r.get("ge") and r["new"]["hr"] != r["old"]["hr"]]
    worse = [key(r) for r in ptb if _farther(r) and v.get(key(r), {}).get("ge") != "spikes"]
    stray = [key(r) for r in ok if r.get("same") is False and not r["acted"]]
    c = {"1: added beats real and the rate right >= 90 %": bool(rate) and len(good) >= 0.9 * len(rate),
         "2: no right rate spoilt": not spoilt,
         "3: sinus labels only: rate moved <= 0.1 %, no new alert": len(sinus_moved) <= 0.001 * len(sinus) and not sinus_alarm,
         "4: no true alert lost": not lost,
         "4: undue new alerts <= 0.02 %": len(undue) <= 0.0002 * len(rows),
         "5: no rate farther from GE 12SL": not worse,
         "6: nothing else changed": not stray,
         "errors <= 0.5 %, none by the change": len(bad) <= 0.005 * len(rows) and not any(r.get("only with the change") for r in rows)}
    return {"records": len(rows), "errors": bad, "changed": sum(r["acted"] for r in ok), "looked at for the rate": len(rate),
            "right": len(good), "not right": {k: w for k, w in rate.items() if w != "ok"}, "sinus": len(sinus),
            "sinus rate moved": sinus_moved, "sinus new alert": sinus_alarm, "undue alerts": undue, "true alerts lost": lost,
            "false alerts gone": sum(q.startswith("lost:") and w == "false" for a in v.values() for q, w in a.items()),
            "fewer than four beats had been found": [key(r) for r in ok if r["acted"] and r["old"]["n"] < 4],
            "last alert gone": [key(r) for r in ok if r["old"]["al"] and not r["new"]["al"]],
            "farther, GE counted the spikes": [k for k, a in v.items() if a.get("ge") == "spikes"],
            "PTB-XL rates changed": [(key(r), r["old"]["hr"], r["new"]["hr"], r["ge"]) for r in ptb], "farther from GE": worse,
            "stray": stray, "conditions": c, "accepted": all(c.values())}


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
