"""SD-174: the acceptance suite as a gate before a release.

    .venv/bin/python tools/scanner/accept_gate.py run [--slices a b] [--rows cases.jsonl] [--baseline file] [--report out.md]
    .venv/bin/python tools/scanner/accept_gate.py update --rows cases.jsonl --accept "why the baseline moves"

``run`` makes the ``standard`` bench (114 synthetic sheets, development data), or takes finished rows (``--rows``), and compares
every sheet with the baseline. Exit 1 on a regression (rules in docs/scanner/ACCEPTANCE_GATE.md). The baseline holds numbers
per sheet only: no image, no scan id, no hash.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "reports/scanner/baseline/standard.json"
RANK = {"ok": 2, "needs_confirmation": 1, "rejected": 0}
INTERVALS = ("rr_ms", "qrs_ms", "qt_ms")
BAD_MS = 20.0                       # configs/scanner/bench.yaml acceptance.bad_interval_ms
R_DROP = 0.005                      # the most a slice's median r may fall
MAE_RISE_MS = 1.0                   # the most photo_clean's interval MAE may rise
TIME_WARN_S = 15.0                  # the owner's allowance under load (SD-162)


def slim(row: dict) -> dict:
    """The numbers of one bench row that the gate compares (nothing else is kept)."""
    err = row.get("interval_err_ms") or {}
    return {"slice": row["slice"], "status": row["status"], "reasons": sorted(row.get("reject_reasons") or []),
            "r": row.get("r_median"), "err": {k: err.get(k) for k in INTERVALS}, "bad": bool(row.get("bad")),
            "seconds": row.get("elapsed_s")}


def load_rows(path: Path) -> dict[str, dict]:
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["case_id"]] = slim(r)
    return rows


def is_bad(row: dict, key: str) -> bool:
    """A read sheet whose interval is off by more than the line or not measured."""
    if row["status"] == "rejected":
        return False
    v = row["err"].get(key)
    return v is None or v > BAD_MS


def mae(rows: dict[str, dict], sl: str, key: str) -> float | None:
    v = [r["err"][key] for r in rows.values() if r["slice"] == sl and r["err"].get(key) is not None]
    return sum(v) / len(v) if v else None


def compare(base: dict[str, dict], new: dict[str, dict], *, slices: list[str] | None = None) -> tuple[list[str], list[str]]:
    """(failures, notes). ``slices``: only these were run, so only they are compared."""
    fails: list[str] = []
    notes: list[str] = []
    keep = (lambda r: True) if not slices else (lambda r: r["slice"] in slices)
    base = {c: r for c, r in base.items() if keep(r)}
    if set(base) != set(new):
        fails.append(f"the set of sheets differs: {len(set(base) - set(new))} missing, {len(set(new) - set(base))} new "
                     "(the baseline is out of date or the cases changed)")
    for c in sorted(set(base) & set(new)):
        b, n = base[c], new[c]
        if RANK[n["status"]] < RANK[b["status"]]:
            fails.append(f"{c}: status {b['status']} -> {n['status']}")
        elif RANK[n["status"]] > RANK[b["status"]]:
            notes.append(f"{c}: status {b['status']} -> {n['status']} (better)")
        if n["status"] == "ok" and n["bad"]:
            fails.append(f"{c}: 'ok' with an interval off by more than {BAD_MS:g} ms")
        for k in INTERVALS:
            if is_bad(n, k) and not is_bad(b, k) and b["status"] != "rejected":
                fails.append(f"{c}: {k} newly bad")
            elif is_bad(b, k) and not is_bad(n, k):
                notes.append(f"{c}: {k} no longer bad (better)")
    for sl in sorted({r["slice"] for r in new.values()}):
        rb = [r["r"] for r in base.values() if r["slice"] == sl and r["r"] is not None]
        rn = [r["r"] for r in new.values() if r["slice"] == sl and r["r"] is not None]
        if rb and rn and statistics.median(rn) < statistics.median(rb) - R_DROP:
            fails.append(f"{sl}: median r {statistics.median(rb):.3f} -> {statistics.median(rn):.3f}")
        elif rb and rn and statistics.median(rn) > statistics.median(rb) + R_DROP:
            notes.append(f"{sl}: median r {statistics.median(rb):.3f} -> {statistics.median(rn):.3f} (better)")
    if not slices or "photo_clean" in slices:
        for k in INTERVALS:
            a, b = mae(base, "photo_clean", k), mae(new, "photo_clean", k)
            if a is not None and b is not None and b > a + MAE_RISE_MS:
                fails.append(f"photo_clean: {k} MAE {a:.2f} -> {b:.2f} ms")
    secs = [r["seconds"] for r in new.values() if r["seconds"] is not None]
    if secs and statistics.median(secs) > TIME_WARN_S:
        notes.append(f"median time {statistics.median(secs):.1f} s is over {TIME_WARN_S:g} s (a warning: it depends on the load)")
    return fails, notes


def report(fails: list[str], notes: list[str], n: int) -> str:
    out = [f"# Acceptance gate (SD-174): {n} sheets, " + ("FAILED" if fails else "passed")]
    if fails:
        out += ["", "## Worse than the baseline", *(f"- {f}" for f in fails)]
    if notes:
        out += ["", "## Notes", *(f"- {x}" for x in notes)]
    return "\n".join(out) + "\n"


def run_bench(out_dir: Path, slices: list[str] | None) -> Path:
    cmd = [sys.executable, "-m", "ecgscan", "bench", "--suite", "standard", "--out", str(out_dir), "--digitizers", "ecgscan"]
    if slices:
        cmd += ["--slices", *slices]
    env_note = "set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 for the times to mean anything"
    print(env_note, file=sys.stderr)
    subprocess.run(cmd, check=True, cwd=ROOT)
    return out_dir / "cases.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--slices", nargs="*")
    r.add_argument("--rows", type=Path)
    r.add_argument("--baseline", type=Path, default=BASELINE)
    r.add_argument("--report", type=Path)
    u = sub.add_parser("update")
    u.add_argument("--rows", type=Path, required=True)
    u.add_argument("--baseline", type=Path, default=BASELINE)
    u.add_argument("--accept", required=True, help="why the baseline moves (kept in the file)")
    a = ap.parse_args(argv)
    if a.cmd == "update":
        rows = load_rows(a.rows)
        a.baseline.parent.mkdir(parents=True, exist_ok=True)
        a.baseline.write_text(json.dumps({"reason": a.accept, "sheets": rows}, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                              encoding="utf-8")
        print(f"baseline written: {len(rows)} sheets")
        return 0
    base = json.loads(a.baseline.read_text(encoding="utf-8"))["sheets"]
    if a.rows:
        new = load_rows(a.rows)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            new = load_rows(run_bench(Path(tmp), a.slices))
    fails, notes = compare(base, new, slices=a.slices)
    text = report(fails, notes, len(new))
    print(text)
    if a.report:
        a.report.write_text(text, encoding="utf-8")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
