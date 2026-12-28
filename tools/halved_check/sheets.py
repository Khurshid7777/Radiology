"""D434, condition 7: sheets.py <k>/<n> <list.json> <out>: draw each record as a 3x4 sheet with strip II, clean or as a phone photo,
read it with the scanner and analyse it with the change off and on; sheets.py score <out.0.jsonl> ... gives the verdict.
A record of the list: db, name, kind (clean / photo), rate and al (the digital ones, corrected), age, path.

Accepted when, among the sheets the scanner read, the rate is within 10/min of the digital one on >= 70 %, and no sheet got worse:
the error of the rate did not grow by more than 5/min and no alert went that the corrected digital record has."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

NEAR, SHARE, WORSE = 10.0, 0.70, 5.0


def score(rows: list[dict]) -> dict:
    read = [r for r in rows if r.get("old")]
    near = [r for r in read if abs((r["new"]["hr"] or 0) - r["rate"]) <= NEAR]
    before = [r for r in read if abs((r["old"]["hr"] or 0) - r["rate"]) <= NEAR]
    worse = [r["name"] for r in read if abs((r["new"]["hr"] or 0) - r["rate"]) > abs((r["old"]["hr"] or 0) - r["rate"]) + WORSE
             or (set(r["old"]["al"]) - set(r["new"]["al"])) & set(r["al"])]
    return {"sheets": len(rows), "read": len(read), "near before": len(before), "near now": len(near),
            "not near": [(r["name"], r["kind"], r["rate"], r["new"]["hr"]) for r in read if r not in near], "worse": worse,
            "accepted": bool(read) and len(near) >= SHARE * len(read) and not worse}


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


if __name__ == "__main__":
    if sys.argv[1] == "score":
        got = [json.loads(line) for name in sys.argv[2:] for line in Path(name).read_text(encoding="utf-8").splitlines()]
        print(json.dumps(score(got), ensure_ascii=False, indent=1))
    else:
        main()
