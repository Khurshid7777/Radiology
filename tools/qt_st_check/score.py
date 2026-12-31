"""D440 C: the one-time acceptance, by the conditions written before the code.

    python tools/qt_st_check/score.py <plain list> <sinus list> <long list> <plain rows> <sinus rows> <long rows>     (rows: comma-separated files)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RECORDS, SINUS = 15122, 600
LONG_RUNS = 150           # at least so many runs of labelled long QT
SKIPPED = 0.02            # of the sinus records (other leads or sampling rate)
LONG_QT = {"111975006", "LNGQT", "146"}
QT, ST = "long_qt", "st_elevation"


def key(r: dict) -> str:
    return f"{r['db']} {r['name']}"


def has(a: dict, code: str) -> bool:
    return code in a["al"]


def score(plain: list[dict], sinus: list[dict], long: list[dict], records: int = RECORDS, n_sinus: int = SINUS, n_long: int = LONG_RUNS,
          half: str = "last") -> dict:
    read = [r for r in plain if "error" not in r]
    both = [r for r in read if "old" in r]
    runs = [(r, x) for r in sinus for x in r.get("runs", [])]
    true = [(r, x) for r in long for x in r.get("runs", [])]
    every = [x for _, x in runs + true]
    false_old = [x for r, x in runs if has(x["old"], QT) and QT not in r["base"]]
    false_new = [x for r, x in runs if has(x["new"], QT) and QT not in r["base"]]
    kept_old, kept_new = (sum(has(x[w], QT) for _, x in true) for w in ("old", "new"))
    labelled = [r for r in both if LONG_QT & set(r["dx"]) and has(r["old"], QT)]
    gone = [key(r) for r in labelled if not has(r["new"], QT)]
    st_false = [x for r, x in runs + true if has(x["new"], ST) and ST not in r["base"]]
    st_plain = [r for r in both if has(r["new"], ST)]
    st_lost = [key(r) for r in both if has(r["old"], ST) != has(r["new"], ST)] + [x["kind"] for x in every if has(x["old"], ST) != has(x["new"], ST)]
    differ = [key(r) for r in both if not r["same"]]
    noisy_differ = sum(not x["same"] for x in every)
    errors = [sum("error" in r for r in v) for v in (plain, sinus, long)]
    broken = [f"{key(r)} {r['error']}" for v in (plain, sinus, long) for r in v if "error" in r and r.get("answered before", True)]
    conditions = {
        "the lists are whole": len(plain) == records and len(sinus) == n_sinus and len(true) >= n_long,
        "the artefacts are of the half kept for the acceptance": all(r.get("artefacts") == half for r in sinus + long),
        "few sinus records skipped": sum(bool(r.get("skipped")) for r in sinus) <= SKIPPED * len(sinus),
        "no record that was answered before fails": not broken,
        "1: false long QT under an artefact at least 45 % fewer": bool(false_old) and len(false_new) <= 0.55 * len(false_old),
        "2: true long QT under an artefact no fewer": bool(true) and kept_new >= kept_old,
        "3: labelled long QT alerts lost <= 3 %": bool(labelled) and len(gone) <= 0.03 * len(labelled),
        "4: no STEMI alert lost": not st_lost,
        "4: words at >= 70 % of the false STEMI alerts": bool(st_false) and sum(x["new"]["words"] for x in st_false) >= 0.7 * len(st_false),
        "4: words at <= 5 % of the STEMI alerts as they are": bool(st_plain) and sum(r["new"]["words"] for r in st_plain) <= 0.05 * len(st_plain),
        "5: nothing else differs": not differ and not noisy_differ,
        "5: errors <= 0.5 %": all(e <= 0.005 * len(v) for e, v in zip(errors, (plain, sinus, long), strict=True)),
    }
    moved = [f"{key(r)} {'label' if LONG_QT & set(r['dx']) else ''} {r['old']['qt']}->{r['new']['qt']} {'gone' if has(r['old'], QT) else 'new'}"
             for r in both if has(r["old"], QT) != has(r["new"], QT)]
    return {"records": len(plain), "QT taken anew": sum(r["new"]["source"] == "averaged" for r in read), "errors": errors,
            "skipped": [sum(bool(r.get("skipped")) for r in v) for v in (sinus, long)],
            "false long QT": f"{len(false_old)} -> {len(false_new)} of {len(runs)}", "true long QT": f"{kept_old} -> {kept_new} of {len(true)}",
            "true long QT lost, won": [sum(has(x[a], QT) and not has(x[b], QT) for _, x in true) for a, b in (("old", "new"), ("new", "old"))],
            "failed, answered before": broken,
            "labelled, as they are": f"{len(labelled)}, gone {gone}", "to look at": moved,
            "STEMI alerts lost or new": st_lost, "false STEMI with words": f"{sum(x['new']['words'] for x in st_false)} of {len(st_false)}",
            "STEMI as they are with words": f"{sum(r['new']['words'] for r in st_plain)} of {len(st_plain)}",
            "differ": differ, "noisy runs that differ": noisy_differ, "conditions": conditions, "accepted": all(conditions.values())}


if __name__ == "__main__":
    lists, files = sys.argv[1:4], sys.argv[4:7]
    got = [[json.loads(line) for p in f.split(",") for line in Path(p).read_text(encoding="utf-8").splitlines()] for f in files]
    for name, rows in zip(lists, got, strict=True):
        if sorted(map(key, rows)) != sorted(key(q) for q in json.loads(Path(name).read_text(encoding="utf-8"))):
            sys.exit(f"the rows are not those of {name} - no result")
    print(json.dumps(score(*got), ensure_ascii=False, indent=1))
