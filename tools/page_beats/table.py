"""D421: the table of run.py's lines, by the PTB-XL labels.    python tools/page_beats/table.py <ptbxl_database.csv> <out.jsonl> ..."""
import ast
import csv
import json
import sys
from pathlib import Path

V = {"ventricular_ectopy", "ventricular_bigeminy", "ventricular_trigeminy", "ventricular_tachycardia"}
S = {"supraventricular_ectopy", "atrial_bigeminy", "atrial_trigeminy"}
AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}
VT = {"ventricular_tachycardia"}
UNREAD = {"photo_unreliable", "no_ecg_signal", "low_signal_quality", "poor_quality_signal"}


def of(part: list, whole: list) -> str:
    return f"{len(part)}/{len(whole)} ({100 * len(part) / max(1, len(whole)):.1f}%)"


def main() -> None:
    label = {int(r["ecg_id"]): set(ast.literal_eval(r["scp_codes"])) for r in csv.DictReader(Path(sys.argv[1]).read_text().splitlines())}
    rows = [json.loads(line) for f in sys.argv[2:] for line in Path(f).read_text().splitlines()]
    is_v = lambda r: bool(label[int(r["id"][:5])] & {"PVC", "BIGU", "TRIGU"})
    is_af = lambda r: bool(label[int(r["id"][:5])] & {"AFIB", "AFLT"})
    has = lambda r, k, codes: bool(set(r[k]) & codes)
    keys = [k for k in rows[0] if k not in ("id", "pattern")]
    if "old full" in keys:
        print("full record or strip: old = new in", of([r for r in rows if r["old full"] == r["new full"]], rows))
    for k in sorted((k for k in keys if not k.endswith(" full")), key=lambda k: k.split()[::-1]):
        shown = [r for r in rows if not has(r, k, UNREAD)]
        for family in sorted({(r["pattern"] or "").split("@")[0] for r in rows}):
            q = [r for r in shown if (r["pattern"] or "").split("@")[0] == family]
            f = "new full"
            true = [r for r in q if has(r, f, V) and (family or is_v(r))]
            vt = [r for r in q if has(r, f, VT)]
            text = (f"ventricular lost {of([r for r in true if not has(r, k, V)], true)}, of them named supraventricular "
                    f"{of([r for r in true if not has(r, k, V) and has(r, k, S)], true)}; VT kept {of([r for r in vt if has(r, k, VT)], vt)}")
            if not family or family == "early":
                clean = [r for r in q if not has(r, f, V) and (family or not is_v(r))]
                early = [r for r in q if has(r, f, S)]
                text += (f"; false ventricular {of([r for r in clean if has(r, k, V)], clean)}; supraventricular found "
                         f"{of([r for r in early if has(r, k, S)], early)}, false {sum(has(r, k, S) and not has(r, f, S) for r in q)}")
            text += f"; VT not on the full {sum(has(r, k, VT) and not has(r, f, VT) for r in q)}"
            if not family:
                calm = [r for r in q if not is_af(r) and not has(r, f, AF)]
                text += f"; false AF {of([r for r in calm if has(r, k, AF)], calm)}"
            print(f"{k:12} {family:10} {text}")


if __name__ == "__main__":
    main()
