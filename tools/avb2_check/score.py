"""D432: the one-time acceptance of the second-degree AV block rules, scored by rules written before the run.

    python tools/avb2_check/score.py <list.json> <out.0.jsonl> <out.1.jsonl> ...

A record: name, db (chap / sph), c (av2: second-degree block by label; avb: a block of no stated degree or a third-degree
one; norm: normal by label; oth), af (AF or flutter by label), codes (site now), plus / minus (codes the rules add / take away),
al / al2 (alerts before / after), mode (mode B before / after, where something changed), error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NEW = {"second_degree_av_block_mobitz1", "probable_av_block_2to1"}
REPLACED = {"atrial_fibrillation", "possible_atrial_fibrillation", "irregular_rhythm", "sinus_arrhythmia",
            "sinus_bradycardia", "atrial_bigeminy"}
AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}


def score(rows: list[dict]) -> dict:
    bad = [r["name"] for r in rows if r.get("error")]
    ok = [r for r in rows if not r.get("error")]
    new = [r for r in ok if NEW & set(r["plus"])]
    right = [r for r in new if r["c"] == "av2"]
    false = [r for r in new if r["c"] in ("norm", "oth")]
    controls = [r for r in ok if r["c"] in ("norm", "oth")]
    lost = [r["name"] for r in ok if NEW & set(r["minus"])]
    other = {r["name"]: [r["plus"], r["minus"]] for r in ok if set(r["plus"]) - NEW or set(r["minus"]) - REPLACED}
    judged = len(right) + len(false)
    out = {"records": len(rows), "errors": bad, "second-degree records": sum(r["c"] == "av2" for r in rows),
           "named by the site now": sum(bool(NEW & set(r["codes"])) for r in ok if r["c"] == "av2"),
           "new right": [(r["db"], r["name"], sorted(NEW & set(r["plus"]))) for r in right],
           "new false": [(r["db"], r["name"], sorted(NEW & set(r["plus"]))) for r in false], "controls": len(controls),
           "new on a block of another or no degree": [r["name"] for r in new if r["c"] == "avb"],
           "other changes": other}
    out["conditions"] = {
        "a: at least 4 new right, none lost": len(right) >= 4 and not lost,
        "b: false <= 0.2 %, none on normal": len(false) <= 0.002 * len(controls) and all(r["c"] != "norm" for r in false),
        "c: true AF withdrawn <= 1": sum(r["af"] and bool(AF & set(r["minus"])) for r in ok) <= 1,
        "d: no alert lost, no case closed without a doctor": all(
            not set(r["al"]) - set(r["al2"]) and not (r.get("mode") and r["mode"][0] != "B" and r["mode"][1] == "B")
            for r in ok),
        "e: half of the new right": judged == 0 or 2 * len(right) >= judged,
        "errors <= 1 %": len(bad) <= 0.01 * len(rows)}
    out["accepted"] = all(out["conditions"].values())
    return out


if __name__ == "__main__":
    want = sorted(r["name"] for r in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    records = [json.loads(x) for name in sys.argv[2:] for x in Path(name).read_text(encoding="utf-8").splitlines()]
    if sorted(r["name"] for r in records) != want:
        sys.exit(f"an incomplete or doubled run: {len(records)} records, {len(want)} expected - no result")
    print(json.dumps(score(records), ensure_ascii=False, indent=1))
