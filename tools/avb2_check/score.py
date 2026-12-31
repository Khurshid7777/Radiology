"""D432: the one-time acceptance of the second-degree AV block rules, scored by rules written before the run.

    python tools/avb2_check/score.py <list.json> <out.0.jsonl> <out.1.jsonl> ...

A record: name, db (chap / sph), c (av2: a second-degree block by label, no flutter; avb: a block that is not counted -
with flutter, third-degree or of no stated degree; norm: normal by label; oth), af (AF or flutter by label), dx, sec (length),
codes (site now), plus / minus (codes the rules add / take away), al / al2 (alerts before / after), "alert text" (where it
changed), mode (mode B before / after, where a rule spoke), differs (something changed though no rule spoke), error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NEW = {"second_degree_av_block_mobitz1", "probable_av_block_2to1"}
REPLACED = {"atrial_fibrillation", "possible_atrial_fibrillation", "irregular_rhythm", "sinus_arrhythmia",
            "sinus_bradycardia", "atrial_bigeminy"}
AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}


HIGHER = {"28189009", "426183003", "27885002", "284941000119107", "733125004", "84", "87", "88"}   # Mobitz II and above


def score(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]
    new = [r for r in ok if NEW & set(r["plus"]) and not NEW & set(r["codes"])]
    right = [r for r in new if r["c"] == "av2"]
    false = [r for r in new if r["c"] in ("norm", "oth")]
    controls = [r for r in ok if r["c"] in ("norm", "oth")]

    def show(part: list[dict]) -> list:
        return [(r["db"], r["name"], round(r["sec"]), sorted(NEW & set(r["plus"])), r["dx"]) for r in part]

    def count(part) -> dict:
        return {"second-degree": sum(part(r) and r["c"] == "av2" for r in ok), "new right": sum(map(part, right)),
                "controls": sum(map(part, controls)), "new false": sum(map(part, false))}

    failed = [(r["name"], r["c"], r["error"]) for r in rows if r.get("error")]
    differs = [r["name"] for r in ok if r["differs"]]
    withdrawn = [r["name"] for r in ok if r["af"] and AF & set(r["minus"])]
    out = {"records": len(rows), "errors": failed, "compared though silent": sum(bool(r.get("compared")) for r in ok),
           "named by the site now": sum(bool(NEW & set(r["codes"])) for r in ok if r["c"] == "av2"),
           "all": count(lambda r: True),
           "by length": {"to 10 s": count(lambda r: r["sec"] <= 10.5), "longer": count(lambda r: r["sec"] > 10.5)},
           "new right": show(right), "new false": show(false),
           "Mobitz I named on Mobitz II, high-grade or III": show(
               [r for r in new if "second_degree_av_block_mobitz1" in r["plus"] and HIGHER & set(r["dx"])]),
           "new on flutter with a block, III, no degree (not counted)": show([r for r in new if r["c"] == "avb"]),
           "AF or flutter by label withdrawn": withdrawn,
           "alert text changed": {r["name"]: r["alert text"] for r in ok if r.get("alert text")},
           "other codes changed": {r["name"]: [r["plus"], r["minus"]] for r in ok
                                   if set(r["plus"]) - NEW or set(r["minus"]) - REPLACED}}
    out["conditions"] = {
        "a: at least 4 new right, none lost": len(right) >= 4 and not any(NEW & set(r["minus"]) for r in ok),
        "b: false <= 0.2 %, none on normal": len(false) <= 0.002 * len(controls) and all(r["c"] != "norm" for r in false),
        "c: true AF withdrawn <= 1": len(withdrawn) <= 1,
        "d: no alert lost, no case closed without a doctor": all(
            not set(r["al"]) - set(r["al2"]) and not (r.get("mode") and r["mode"][0] != "B" and r["mode"][1] == "B")
            for r in ok),
        "e: half of the new right": 2 * len(right) >= len(right) + len(false),
        "nothing changes where the rules are silent": not differs,
        "no error on a second-degree record, <= 1 % elsewhere": all(c != "av2" for _, c, _ in failed)
        and len(failed) <= 0.01 * len(rows)}
    out["accepted"] = all(out["conditions"].values())
    return out


if __name__ == "__main__":
    want = sorted(r["name"] for r in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    records = [json.loads(x) for name in sys.argv[2:] for x in Path(name).read_text(encoding="utf-8").splitlines()]
    if sorted(r["name"] for r in records) != want:
        sys.exit(f"an incomplete or doubled run: {len(records)} records, {len(want)} expected - no result")
    print(json.dumps(score(records), ensure_ascii=False, indent=1))
