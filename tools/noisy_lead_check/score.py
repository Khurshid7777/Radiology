"""D438: the one-time acceptance, by rules written before the run.

    python tools/noisy_lead_check/score.py view   <list.json> <real.0.jsonl> ...           the records whose answer differs from D437
    python tools/noisy_lead_check/score.py real   <list.json> <verdicts.txt> <real.0.jsonl> ...
    python tools/noisy_lead_check/score.py erased|noisy|alarms <list.json> <rows.0.jsonl> ...

The verdicts and their words are those of tools/no_qrs_check/score.py."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("no_qrs_score", Path(__file__).resolve().parents[1] / "no_qrs_check" / "score.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
ALERT = {"erased": 0.95, "noisy": 0.90}
NAMED = 0.005            # of the erased records without artefacts


def score_erased(rows: list[dict], what: str) -> dict:
    bad, tried = [(S.key(r), r["error"]) for r in rows if "error" in r], len(rows)
    rows, out = [r for r in rows if "all new" in r], {}
    ok = bool(rows) and len(bad) <= 0.005 * tried
    for mode in ("all", "first", "tail"):
        share = {w: sum(bool(S.STANDSTILL & set(r[f"{mode} {w}"]["al"])) for r in rows) / max(1, len(rows)) for w in ("old", "new")}
        named = {w: [S.key(r) for r in rows if set(r[f"{mode} {w}"]["codes"]) - S.MAY_BE_SAID] for w in ("old", "new")}
        out[mode] = {"alert": share, "something still named": {w: len(v) for w, v in named.items()},
                     "missed": [S.key(r) for r in rows if not S.STANDSTILL & set(r[f"{mode} new"]["al"])]}
        ok &= share["new"] >= ALERT[what] and (what == "noisy" or mode == "tail" or len(named["new"]) <= NAMED * len(rows))
    return {"tried": tried, "errors": bad, "records": len(rows), **out, "accepted": bool(ok)}


def score_real(rows: list[dict], said: dict[str, list[str]]) -> dict:
    """As D437, but a silence that is none counts whether its alert is new or not: it takes the rate from a living patient."""
    res = S.score_real(rows, said)
    res["conditions"]["1: ordinary beats called a silence <= 0.02 %"] = len(res["not a silence"]) <= 0.0002 * len(rows)
    return {**res, "accepted": all(res["conditions"].values())}


def score_alarms(rows: list[dict]) -> dict:
    """A few strips hold no signal; more than a tenth unread is a run that failed."""
    read = [r for r in rows if "error" not in r]
    differ = [r["name"] for r in read if not r["same"]]
    return {"records": len(rows), "read": len(read), "differ": differ, "accepted": bool(read) and not differ and len(read) >= 0.89 * len(rows)}


if __name__ == "__main__":
    what, listed, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    if what == "view":
        for k, q in S.questions(S._rows(listed, rest)).items():
            print(k, *q)
        sys.exit()
    if what == "real":
        lines = [line.split() for line in Path(rest[0]).read_text(encoding="utf-8").splitlines() if line.strip()]
        if len({" ".join(w[:2]) for w in lines}) != len(lines):
            sys.exit("a record is named twice in the verdicts - no result")
        res = score_real(S._rows(listed, rest[1:]), {" ".join(w[:2]): w[2:] for w in lines})
    else:
        rows = S._rows(listed, rest)
        res = score_alarms(rows) if what == "alarms" else score_erased(rows, what)
    print(json.dumps(res, ensure_ascii=False, indent=1))
