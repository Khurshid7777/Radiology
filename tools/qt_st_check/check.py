"""D440 C: check.py <k>/<n> <plain|sinus|long> <list.json> <out> [<folder of NSTDB> first|last]

plain   every record as it is: with the change; without it where the QT was taken anew, on a STEMI alert and on every tenth
sinus   sinus rhythms with recorded artefacts, one place and size by lot for each of the three kinds
long    records labelled long QT with the alert on the record as it is, the same artefacts"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("artefact_check", Path(__file__).resolve().parents[1] / "artefact_check" / "check.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)
H, M, P = A.H, A.M, A.P
OF_QT = {"long_qt", "short_qt", "qtc_unreliable_af"}
OF_QT_MEASURED = {"qt_ms", "qt_source", "qt_beats_ms", "qtc_beats_ms", "qtc_bazett_ms", "qtc_fridericia_ms", "qtc_framingham_ms"}
LONG_QT = {"111975006", "LNGQT", "146"}


def run(q: dict, on: bool, x: np.ndarray | None = None):
    M.QT_AVERAGED = P.ST_NOISE_WORDS = on
    sig = H.load(q)
    if x is not None:
        sig.signal = x.copy()
    return P.run_pipeline(sig, mode="A")


def answer(r) -> dict:
    st = r.findings.by_code("st_elevation")
    alert = [a for a in r.safety.alerts if a.code == "st_elevation"]
    said = [s is not None and "сразу повторите" in s.label_ru for s in (st, alert[0] if alert else None)]
    return {"al": sorted(a.code for a in r.safety.alerts), "codes": sorted(r.findings.codes()), "qt": r.measurements.intervals.qt_ms,
            "qtc": r.measurements.intervals.qtc_fridericia_ms, "source": r.measurements.intervals.qt_source, "words": said[0] and said[1]}


def rest(r) -> list:
    """Whatever does not hang on the QT and is not the STEMI alert's wording."""
    m = json.loads(r.measurements.model_dump_json())
    m.pop("notes")
    m["intervals"] = {k: v for k, v in m["intervals"].items() if k not in OF_QT_MEASURED}
    return [[f.model_dump_json() for f in r.findings.findings if f.code not in OF_QT | {"st_elevation"}], m,
            sorted(a.code for a in r.safety.alerts if a.code != "long_qt")]


def both(q: dict, x: np.ndarray | None = None, always: bool = True) -> dict:
    on = run(q, True, x)
    out = {"new": answer(on)}
    if always or out["new"]["source"] == "averaged" or {"st_elevation", "long_qt"} & set(out["new"]["al"]):
        off = run(q, False, x)
        out.update(old=answer(off), same=rest(on) == rest(off))
    return out


def noisy(i: int, q: dict, base: list[str]) -> dict:
    sig = H.load(q)
    if list(sig.lead_names) != A.LEADS or sig.sampling_rate_hz != 500:
        return {"skipped": True}
    clean, r, runs = np.nan_to_num(np.asarray(sig.signal, float)), np.random.default_rng(i), []
    for kind in A.KINDS:
        where, uv = A.WHERE[r.integers(len(A.WHERE))], float(r.choice(A.SIZES_UV))
        x = (clean + A.on_electrodes(A.NOISE[kind], where, uv, clean.shape[1], r)).astype(np.float32)
        runs.append({"kind": kind, "where": where, "uv": uv, **both(q, x)})
    return {"base": base, "runs": runs}


def one(what: str, i: int, q: dict) -> dict:
    if what == "plain":
        return both(q, always=i % 10 == 0 or bool(LONG_QT & set(q["dx"])))
    base = answer(run(q, False))["al"]
    if what == "long" and (not LONG_QT & set(q["dx"]) or "long_qt" not in base):
        return {"skipped": True}
    return noisy(i, q, base)


if __name__ == "__main__":
    k, n = map(int, sys.argv[1].split("/"))
    if sys.argv[2] != "plain":
        A.NOISE.update(A.recordings(sys.argv[5], sys.argv[6]))
    todo = list(enumerate(json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))))
    with open(f"{sys.argv[4]}.{k}.jsonl", "w", encoding="utf-8") as f:
        for i, q in todo[k::n]:
            row = {a: b for a, b in q.items() if a != "path"}
            row["artefacts"] = sys.argv[6] if sys.argv[2] != "plain" else None
            try:
                row.update(one(sys.argv[2], i, q))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:90]}"
                try:                                     # an answer the program gave before the change?
                    run(q, False)
                    row["answered before"] = True
                except Exception:
                    row["answered before"] = False
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
