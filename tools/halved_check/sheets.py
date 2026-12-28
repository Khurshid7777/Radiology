"""D434, condition 7: 3x4 sheets with strip II drawn from the acceptance records, clean and as a phone photo, read by the scanner.

    python tools/halved_check/sheets.py list <acc.json> <sheets.json> <acc.0.jsonl> ...     the sheets to draw
    python tools/halved_check/sheets.py <k>/<n> <sheets.json> <out>                         draw, read, analyse off and on
    python tools/halved_check/sheets.py score <sheets.json> <out.0.jsonl> ...

The list: the first FAST records by name whose beats were put back, and as many the change did not touch at 95-165/min, every
other sheet a "photo". Accepted when at least MIN_READ fast sheets were read, the rate of >= 70 % of them is within 10/min of the
corrected digital one, no fast sheet got worse (its error grew by more than 5/min, or an alert went that the corrected digital
record has), and nothing changed on the others."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

NEAR, SHARE, WORSE, FAST, MIN_READ = 10.0, 0.70, 5.0, 18, 12


def choose(records: list[dict], rows: list[dict]) -> list[dict]:
    where = {(q["db"], q["name"]): q for q in records}
    good = sorted((r for r in rows if not r.get("error")), key=lambda r: (r["name"], r["db"]))
    fast = [r for r in good if r["acted"]][:FAST]
    slow = [r for r in good if not r["acted"] and 95 <= (r["new"]["hr"] or 0) <= 165][:FAST]
    return [{"db": r["db"], "name": r["name"], "kind": ("clean", "photo")[i % 2], "fast": part is fast, "rate": r["new"]["hr"],
             "al": r["new"]["al"], "age": r["age"], "path": where[r["db"], r["name"]]["path"]}
            for part in (fast, slow) for i, r in enumerate(part)]


def score(asked: list[dict], rows: list[dict]) -> dict:
    if sorted((q["db"], q["name"], q["kind"]) for q in asked) != sorted((r["db"], r["name"], r["kind"]) for r in rows):
        raise ValueError(f"an incomplete or doubled run: {len(rows)} sheets, {len(asked)} expected")

    def off(r, which):
        return abs((r[which]["hr"] or 0) - r["rate"])
    read = [r for r in rows if r.get("old") and r.get("new")]
    fast, slow = [r for r in read if r["fast"]], [r for r in read if not r["fast"]]
    near = [r for r in fast if off(r, "new") <= NEAR]
    worse = [r["name"] for r in fast if off(r, "new") > off(r, "old") + WORSE
             or (set(r["old"]["al"]) - set(r["new"]["al"])) & set(r["al"])]
    changed = [r["name"] for r in slow if r["old"] != r["new"]]
    return {"sheets": len(rows), "fast read": len(fast), "near before": sum(off(r, "old") <= NEAR for r in fast),
            "near now": len(near), "not near": [(r["name"], r["kind"], r["rate"], r["new"]["hr"], "photo_unreliable" in
                                                 r["new"]["codes"]) for r in fast if r not in near],
            "worse": worse, "others read": len(slow), "others changed": changed,
            "accepted": len(fast) >= MIN_READ and len(near) >= SHARE * len(fast) and not worse and bool(slow) and not changed}


def main() -> None:
    import cv2
    import numpy as np
    from check import answer, load, rules, vf

    import cardiolens.pipeline as P
    from cardiolens.telegram.analyze import digitize_photo
    from ecgscan.bench.cases import bench_config
    from ecgscan.bench.degrade import DegradeSpec, degrade
    from ecgscan.bench.render import RenderSpec, render_page
    from ecgscan.layout.registry import get_layout

    k, n = map(int, sys.argv[1].split("/"))
    todo = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))[k::n]
    with open(f"{sys.argv[3]}.{k}.jsonl", "w", encoding="utf-8") as f, tempfile.TemporaryDirectory() as tmp:
        for q in todo:
            out = {a: b for a, b in q.items() if a != "path"}
            s = load(q)
            leads = {a: np.asarray(s.lead(a), float) / 1000 for a in s.lead_names}
            photo = q["kind"] == "photo"
            spec = RenderSpec(header=photo, px_per_mm=12.0 if photo else 8.0)
            img, _ = render_page(leads, s.sampling_rate_hz, get_layout("3x4+rhythm"), spec)
            if photo:
                how = dict(bench_config()["slices"]["photo_clean"]["degrade"])
                img, _ = degrade(img, DegradeSpec(**how), seed=int("".join(c for c in q["name"] if c.isdigit())), px_per_mm=12.0)
            cv2.imwrite(f"{tmp}/p.png", img)
            for on in (False, True):
                measure = sys.modules["cardiolens.layer3_measure.measure"]
                measure.HALVED_RATE = measure.HALVED_PAGE = on
                rules.FLUTTER_NEEDS_2TO1 = vf.VF_HARMONIC_FIRST = on
                try:
                    page = digitize_photo(f"{tmp}/p.png")
                    page.patient.age_years = q["age"]
                    out["new" if on else "old"] = answer(P.run_pipeline(page, mode="A"))
                except ValueError as e:
                    out["refused"] = str(e)[:90]
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()


def _lines(files: list[str]) -> list[dict]:
    return [json.loads(line) for name in files for line in Path(name).read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    if sys.argv[1] == "list":
        picked = choose(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), _lines(sys.argv[4:]))
        Path(sys.argv[3]).write_text(json.dumps(picked), encoding="utf-8")
    elif sys.argv[1] == "score":
        print(json.dumps(score(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), _lines(sys.argv[3:])),
                         ensure_ascii=False, indent=1))
    else:
        main()
