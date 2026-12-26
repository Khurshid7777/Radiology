"""D431: the one-time acceptance of the possible-SVT line, scored by rules written before the run (DECISIONS D431).

    python tools/svt_check/score.py <acc.0.jsonl> <acc.1.jsonl> ...

One JSON per record: name, db (chap / geo / sph), c (svt / st / oth, by label), at, dx, codes, hr, new (the line shown), diff
(other fields that changed), error, long (sph: over 10 s). Records whose earlier heart rate is below 95 are not run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

COPIES = {"JS09908", "JS10612", "JS10624", "JS10296", "JS10628", "JS05752", "JS05900", "JS10644", "JS10032"}
SILENT = {"supraventricular_tachycardia", "atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter",
          "paced_rhythm", "pacemaker_said", "ventricular_fibrillation", "ventricular_tachycardia", "wide_complex_tachycardia",
          "wide_qrs_tachycardia"}
FLUTTER = "164890007"
GEORGIA_OTHERS = 9013
RUN = 4088                 # records of the acceptance list, the copies included


def possible(r: dict) -> bool:
    return (r.get("hr") or 0) >= 100 and not SILENT & set(r.get("codes") or [])


def score(rows: list[dict]) -> dict:
    rows = [r for r in rows if r["name"] not in COPIES]
    bad = [r for r in rows if r.get("error") or r.get("refused")]
    out: dict = {"records": len(rows), "errors": len(bad), "changed": [r["name"] for r in rows if r.get("diff")]}

    def share(part: list[dict]) -> tuple[int, int]:
        return sum(bool(r.get("new")) for r in part), len(part)

    for db in ("chap", "geo", "sph"):
        d = [r for r in rows if r["db"] == db]
        targets = [r for r in d if r["c"] == "svt" and (possible(r) or r in bad)]
        out[db] = {"svt": share(targets), "at": share([r for r in targets if r["at"]]),
                   "st": share([r for r in d if r["c"] == "st" and possible(r)]),
                   "others": share([r for r in d if r["c"] == "oth" and possible(r)]),
                   "flutter lines": sum(bool(r.get("new")) and FLUTTER in r["dx"] for r in d if r["c"] == "oth"),
                   "lines": share([r for r in d if r["c"] == "svt" and r.get("new")])[0],
                   "all lines": sum(bool(r.get("new")) for r in d)}
    sph = [r for r in rows if r["db"] == "sph" and possible(r)]
    out["sph to 10 s"], out["sph longer"] = share([r for r in sph if not r["long"]]), share([r for r in sph if r["long"]])

    def rate(x: tuple[int, int]) -> float:
        return x[0] / x[1] if x[1] else 0.0

    right, lines = out["chap"]["lines"] + out["geo"]["lines"], out["chap"]["all lines"] + out["geo"]["all lines"]
    out["conditions"] = {
        "a: Chapman SVT >= 40 %": rate(out["chap"]["svt"]) >= 0.40,
        "b: Georgia SVT >= 30 %": rate(out["geo"]["svt"]) >= 0.30,
        "c: Georgia sinus tachycardia <= 2 %": rate(out["geo"]["st"]) <= 0.02,
        "c: SPH sinus tachycardia <= 2 %": rate(out["sph"]["st"]) <= 0.02,
        "c: Georgia others <= 0.5 %": out["geo"]["others"][0] / GEORGIA_OTHERS <= 0.005,
        "d: nothing else changed": not out["changed"],
        "e: a third right in both together": lines == 0 or 3 * right >= lines,
        "e: a third right in Georgia": out["geo"]["all lines"] == 0 or 3 * out["geo"]["lines"] >= out["geo"]["all lines"],
        "errors <= 1 %": len(bad) <= 0.01 * len(rows)}
    out["accepted"] = all(out["conditions"].values())
    return out


if __name__ == "__main__":
    records = [json.loads(line) for name in sys.argv[1:] for line in Path(name).read_text(encoding="utf-8").splitlines()]
    if len(records) != RUN or len({r["name"] for r in records}) != RUN:
        sys.exit(f"an incomplete or doubled run: {len(records)} records, {RUN} expected - no result")
    print(json.dumps(score(records), ensure_ascii=False, indent=1))
