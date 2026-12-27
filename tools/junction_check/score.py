"""D433: the one-time acceptance of the possible-junctional-rhythm line, by rules written before the run (DECISIONS D433).

    python tools/junction_check/score.py <list.json> <acc.0.jsonl> <acc.1.jsonl> ...

The rows are those of run.py. c by label: target; unsure (junctional with a sinus or AF label, or escape beats alone: shown,
never counted); sinus (sinus or normal labels only); other. A record that failed counts as not found.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def share(rows: list[dict]) -> tuple[int, int]:
    return sum(bool(r.get("new")) for r in rows), len(rows)


def score(rows: list[dict]) -> dict:
    bad = [r["name"] for r in rows if r.get("error")]
    out: dict = {"records": len(rows), "errors": len(bad), "errors on targets": sum(r["c"] == "target" for r in rows if r.get("error")),
                 "compared": sum(bool(r.get("compared")) for r in rows), "changed": [r["name"] for r in rows if r.get("differs")]}
    for db in ("chap", "geo", "sph"):
        d = [r for r in rows if r["db"] == db]
        out[db] = {c: share([r for r in d if r["c"] == c]) for c in ("target", "unsure", "sinus", "other")}
        out[db]["false"] = sorted(r["name"] for r in d if r.get("new") and r["c"] in ("sinus", "other"))
    sph = [r for r in rows if r["db"] == "sph"]
    out["sph to 10 s"], out["sph longer"] = share([r for r in sph if not r["long"]]), share([r for r in sph if r["long"]])

    def rate(x: tuple[int, int]) -> float:
        return x[0] / x[1] if x[1] else 0.0

    def third(dbs: tuple[str, ...]) -> bool:
        right, wrong = sum(out[b]["target"][0] for b in dbs), sum(len(out[b]["false"]) for b in dbs)
        return right > 0 and 3 * right >= right + wrong

    c = {"a: Chapman targets >= 40 %": rate(out["chap"]["target"]) >= 0.40,
         "b: Georgia targets >= 30 %": rate(out["geo"]["target"]) >= 0.30}
    for db in ("chap", "geo", "sph"):
        c[f"c: {db} sinus <= 0.2 %"] = rate(out[db]["sinus"]) <= 0.002
        c[f"c: {db} others <= 0.5 %"] = rate(out[db]["other"]) <= 0.005
    c["d: a third right in Georgia"], c["d: a third right in both"] = third(("geo",)), third(("chap", "geo"))
    c["e: nothing else changed"], c["e: no error on a target"] = not out["changed"], out["errors on targets"] == 0
    c["e: errors <= 1 %"] = len(bad) <= 0.01 * len(rows)
    out["conditions"], out["accepted"] = c, all(c.values())
    return out


if __name__ == "__main__":
    names = [(q["db"], q["name"]) for q in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))]
    records = [json.loads(line) for name in sys.argv[2:] for line in Path(name).read_text(encoding="utf-8").splitlines()]
    if sorted((r["db"], r["name"]) for r in records) != sorted(names) or len(set(names)) != len(names):
        sys.exit(f"an incomplete or doubled run: {len(records)} records, {len(names)} expected - no result")
    print(json.dumps(score(records), ensure_ascii=False, indent=1))
