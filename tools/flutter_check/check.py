"""D440 B: check.py <k>/<n> <list.json> <out>: every record with the doubt; without it where a flutter is named and on every tenth."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("no_qrs_check", Path(__file__).resolve().parents[1] / "no_qrs_check" / "check.py")
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)
H, P = N.H, N.P
CODE = "atrial_flutter"


def run(q: dict, on: bool):
    P.FLUTTER_NET_DOUBT = on
    return P.run_pipeline(H.load(q), mode="A")


def rest(r) -> list:
    """All that must stay: the other findings, the alerts, the measurements, and the flutter's code."""
    return [[f.model_dump_json() for f in r.findings.findings if f.code != CODE], sorted(r.findings.codes()),
            [repr(a) for a in r.safety.alerts], r.measurements.model_dump_json()]


def label(r) -> str | None:
    f = r.findings.by_code(CODE)
    return None if f is None else f.label_ru


def one(i: int, q: dict) -> dict:
    on = run(q, True)
    out = {"new": label(on), "hr": on.measurements.heart_rate_bpm, "seconds": round(float(on.signal.duration_s), 1)}
    if out["new"] is not None or i % 10 == 0:
        off = run(q, False)
        out.update(old=label(off), same=rest(on) == rest(off))
    return out


if __name__ == "__main__":
    k, n = map(int, sys.argv[1].split("/"))
    todo = list(enumerate(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))))
    with open(f"{sys.argv[3]}.{k}.jsonl", "w", encoding="utf-8") as f:
        for i, q in todo[k::n]:
            row = {a: b for a, b in q.items() if a != "path"}
            try:
                row.update(one(i, q))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:90]}"
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
