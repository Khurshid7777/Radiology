"""D381: MIMIC-IV-ECG tuning sets for AV block II, EVEN subject_id only (odd ones are never fetched). Labels are the
machine's statements, not a doctor's — tuning only, never acceptance. Signals git-ignored (data/mimic-iv-ecg/).

    python tools/avb_bench/fetch_d381.py [--out data/mimic-iv-ecg/d381]

Sets: avb2 — second-degree AV block / Mobitz / 2:1 in sinus rhythm (no flutter, AF, pacing), up to 400;
sb — sinus bradycardia and nothing rhythm- or conduction-related besides, 600; norm — "normal ECG", 600 (seed 381);
af (D382) — atrial fibrillation without flutter or pacing, 600.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://physionet.org/files/mimic-iv-ecg/1.0/"
AVB2 = re.compile(r"2nd degree|second degree|mobitz|wenckebach|2:1 a-?v|2:1 block")
NOT_SINUS = re.compile(r"flutter|fibrillation|pac(ed|ing|emaker)|\bpaced\b|electronic")
OTHER_RHYTHM = re.compile(r"block|a-?v |fibrillation|flutter|pac(ed|ing|emaker)|premature|pvc|\bpac\b|ectopic|junctional|"
                          r"escape|bigemin|trigemin|dissociation|tachycardia|arrhythmia|pause|wandering|rhythm uncertain|"
                          r"undetermined|artifact|baseline|missing|ventricular|atrial|prolonged pr|first degree|1st degree")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/mimic-iv-ecg/d381")
    ap.add_argument("--n-avb", type=int, default=400)
    ap.add_argument("--n-ctl", type=int, default=600)
    a = ap.parse_args()
    avb, sb, norm, af = [], [], [], []
    with (ROOT / "data/mimic-iv-ecg/machine_measurements.csv").open(newline="") as fh:
        r = csv.reader(fh)
        h = next(r)
        rep = [i for i, x in enumerate(h) if x.startswith("report_")]
        for row in r:
            sid = int(row[0])
            if sid % 2:
                continue
            t = " | ".join(row[i] for i in rep if row[i]).lower()
            if not t:
                continue
            item = (row[0], row[1])
            if AVB2.search(t) and not NOT_SINUS.search(t):
                avb.append(item)
            elif "atrial fibrillation" in t and not re.search(r"flutter|pac(ed|ing|emaker)|\bpaced\b|a-?v block|av block", t):
                af.append(item)
            elif "sinus bradycardia" in t and not OTHER_RHYTHM.search(t.replace("sinus bradycardia", "")):
                sb.append(item)
            elif "normal ecg" in t and "abnormal" not in t and "borderline" not in t and not OTHER_RHYTHM.search(t):
                norm.append(item)
    rng = random.Random(381)

    def pick(xs, n):        # one ECG per patient
        seen, out = set(), []
        for s, st in rng.sample(xs, len(xs)):
            if s not in seen:
                seen.add(s)
                out.append((s, st))
        return out[:n]
    sets = {"avb2": pick(avb, a.n_avb), "sb": pick(sb, a.n_ctl), "norm": pick(norm, a.n_ctl),
            "af": pick(af, a.n_ctl)}   # D382; drawn after the D381 sets, which stay the same
    recs = [{"id": f"{s}_{st}", "set": k, "path": f"files/p{s[:4]}/p{s}/s{st}/{st}"} for k, v in sets.items() for s, st in v]

    def dl(rec: dict) -> None:
        dest = a.out / rec["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".hea", ".dat"):
            f = dest.with_suffix(ext)
            if not f.exists():
                with urllib.request.urlopen(BASE + rec["path"] + ext, timeout=60) as resp:
                    f.write_bytes(resp.read())

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(dl, recs))
    (a.out / "manifest.json").write_text(json.dumps({"source": BASE, "parity": "even subject_id", "records": recs}))
    print(f"[d381] candidates avb2 {len(avb)} sb {len(sb)} norm {len(norm)} af {len(af)}; fetched "
          + ", ".join(f"{k} {len(v)}" for k, v in sets.items()), file=sys.stderr)


if __name__ == "__main__":
    main()
