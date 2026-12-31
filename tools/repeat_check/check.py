"""D435: check.py <k>/<n> <list.json> <out>: the pipeline with the change on; off as well where it acted, where fewer than three
beats were found and on every tenth record (there nothing may differ). Writes <out>.<k>.jsonl for score.py. A record of the
list: name, db, dx, fast (labelled SVT, VT or ventricular flutter; not VF, which has no rate), sinus (sinus or normal labels
only), ge (the rate of GE 12SL, PTB-XL only), age, path."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cardiolens.pipeline as P

_spec = importlib.util.spec_from_file_location("halved_check", Path(__file__).resolve().parents[1] / "halved_check" / "check.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
M = sys.modules["cardiolens.layer3_measure.measure"]


def run(q: dict, on: bool):
    M.REPEAT_SEARCH = P.UNREAD_ALERT = on
    return P.run_pipeline(H.load(q), mode="A")


def one(i: int, q: dict) -> dict:
    out = {k: v for k, v in q.items() if k != "path"}
    try:
        on = run(q, True)
        sig = H.seen["sig"]
        out.update(new=H.answer(on), counted=H.counted(sig), dur=round(sig.duration_s, 2), acted=on.measurements.beats_by_repeat,
                   unread="rhythm_unread" in on.findings.codes())
        if out["acted"] or out["unread"] or out["new"]["n"] < 3 or i % 10 == 0:
            off = run(q, False)
            out["old"] = H.answer(off)
            same = [[f.model_dump_json() for f in r.findings.findings] + [repr(a) for a in r.safety.alerts]
                    + [r.measurements.model_dump_json()] for r in (on, off)]
            out["same"] = same[0] == same[1]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:90]}"
        try:
            run(q, False)
            out["only with the change"] = True
        except Exception:
            out["only with the change"] = False
    return out


if __name__ == "__main__":
    k, n = map(int, sys.argv[1].split("/"))
    todo = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))[k::n]
    with open(f"{sys.argv[3]}.{k}.jsonl", "w", encoding="utf-8") as f:
        for i, q in enumerate(todo):
            f.write(json.dumps(one(i, q), ensure_ascii=False) + "\n")
            f.flush()
