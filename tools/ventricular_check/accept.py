"""D454, acceptance: a version with the ventricular rules against the one before them, on records the rules were not tuned on.

    python accept.py lists  <dir> <headers.json> <sph metadata.csv> <names already here, one per line>
    python accept.py fetch  <dir> [workers]
    python accept.py run    <dir> <old|new> k/n          # with PYTHONPATH of that version
    python accept.py score  <dir>

Data stay outside git. The lists are fixed by their seeds before a signal is read; DECISIONS, D454, says what passes."""
from __future__ import annotations

import csv
import io
import json
import random
import sys
import tarfile
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

CHAPMAN = "https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/1.0.0/"
SPH = "https://ndownloader.figshare.com/files/32630684"
DANGER = {"425856008", "164896001", "111288001"}
HARD = {"164889003", "164890007", "59118001", "713427006", "164909002", "733534002", "6374002", "10370003"}
SPH_HARD = {"50", "51", "104", "105", "106"}
SEEDS = {"chapman": 20274541, "sph": 20274542, "hard": 20274543}
N = {"chapman": 3000, "sph": 2000, "hard": 300}
VT_VF = {"ventricular_tachycardia", "wide_complex_tachycardia", "ventricular_fibrillation"}
AF = {"atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter", "possible_af_flutter"}
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _adult(age: str) -> bool:
    return (age or "").replace(".", "").isdigit() and float(age) >= 15


def lists(d: Path, headers: str, meta: str, here: str) -> None:
    seen = set(Path(here).read_text().split())
    every = [h for h in json.loads(Path(headers).read_text()) if h["name"] not in seen and _adult(h["age"])]
    danger = sorted((h for h in every if DANGER & set(h["dx"])), key=lambda h: h["name"])
    plain = sorted((h for h in every if not DANGER & set(h["dx"])), key=lambda h: h["name"])
    rows = sorted((r for r in csv.DictReader(Path(meta).read_text().splitlines()) if r["ECG_ID"] not in seen and _adult(r["Age"])), key=lambda r: r["ECG_ID"])
    a = random.Random(SEEDS["chapman"]).sample(plain, N["chapman"])
    b = random.Random(SEEDS["sph"]).sample(rows, N["sph"])
    taken = {h["name"] for h in a} | {r["ECG_ID"] for r in b}
    hard = [dict(h, set="hard") for h in plain if HARD & set(h["dx"]) and h["name"] not in taken]
    hard_sph = [r for r in rows if SPH_HARD & set(r["AHA_Code"].replace("+", ";").split(";")) and r["ECG_ID"] not in taken]
    rng = random.Random(SEEDS["hard"])
    rng.shuffle(hard)
    rng.shuffle(hard_sph)
    sph = lambda r, s: dict(name=r["ECG_ID"], age=r["Age"], sex=r["Sex"], dx=[f"sph{c}" for c in r["AHA_Code"].split(";")], set=s)
    out = ([dict(h, set="danger") for h in danger] + [dict(h, set="chapman") for h in a] + [sph(r, "sph") for r in b]
           + hard + [sph(r, "hard") for r in hard_sph])
    (d / "list.json").write_text(json.dumps(out))
    print({s: sum(r["set"] == s for r in out) for s in ("danger", "chapman", "sph", "hard")})


def fetch(d: Path, workers: int) -> None:
    rows = json.loads((d / "list.json").read_text())
    (d / "rec").mkdir(exist_ok=True)

    def one(r: dict) -> None:
        for e in (".hea", ".mat"):
            f = d / "rec" / (r["name"] + e)
            for _ in range(8):
                if f.exists():
                    break
                try:
                    with urllib.request.urlopen(CHAPMAN + r["folder"] + r["name"] + e, timeout=60) as resp:
                        body = resp.read()
                except (OSError, HTTPException):        # a connection cut short is asked again; no half of a file is kept
                    time.sleep(1.5)
                    continue
                f.write_bytes(body)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [r for r in rows if "folder" in r]))
    want = {r["name"] for r in rows if "folder" not in r and not (d / "rec" / f"{r['name']}.npz").exists()}
    if want:
        import h5py
        import numpy as np

        with urllib.request.urlopen(SPH, timeout=120) as resp, tarfile.open(fileobj=resp, mode="r|*") as tar:
            for m in tar:
                name = Path(m.name).stem
                if m.isfile() and name in want and m.name.endswith(".h5"):
                    with h5py.File(io.BytesIO(tar.extractfile(m).read())) as h:
                        np.savez_compressed(d / "rec" / name, x=np.round(np.asarray(h["ecg"]) * 1000).astype("int16"))
    here = {f.stem for f in (d / "rec").iterdir() if f.suffix in (".mat", ".npz")}
    print("missing", sorted(r["name"] for r in rows if r["name"] not in here)[:20], "here", len(here), "of", len(rows))


def _load(d: Path, r: dict):
    if "folder" in r:
        from cardiolens.layer1_ingestion import load_wfdb

        sig = load_wfdb(str(d / "rec" / r["name"]))
    else:
        import numpy as np

        from cardiolens.contracts.signal import Patient, Provenance, SignalRepresentation

        x = np.load(d / "rec" / f"{r['name']}.npz")["x"].astype("float32")
        sig = SignalRepresentation(signal=x, sampling_rate_hz=500.0, lead_names=LEADS, duration_s=x.shape[1] / 500.0, source="wfdb",
                                   patient=Patient(), provenance=Provenance(digitized=False, confidence=1.0))
    sig.patient.age_years = float(r["age"]) if _adult(r["age"]) else None
    return sig


def run(d: Path, side: str, part: str) -> None:
    warnings.filterwarnings("ignore")
    from cardiolens.pipeline import run_pipeline

    k, n = map(int, part.split("/"))
    with open(d / f"{side}.{k}.jsonl", "w") as o:
        for r in json.loads((d / "list.json").read_text())[k::n]:
            q = dict(name=r["name"], set=r["set"])
            try:
                x = run_pipeline(_load(d, r), mode="A")
                m = x.measurements
                q.update(codes=sorted(x.findings.codes()), al=sorted({a.code for a in x.safety.alerts}), hr=m.heart_rate_bpm,
                         qrs=m.intervals.qrs_ms, label=[f.label_ru for f in x.findings.findings if f.code in VT_VF])
            except Exception as e:
                q["error"] = f"{type(e).__name__}: {str(e)[:90]}"
            o.write(json.dumps(q, ensure_ascii=False) + "\n")
            o.flush()


def score(d: Path) -> bool:
    rows = json.loads((d / "list.json").read_text())
    old, new = ({r["name"]: r for f in sorted(d.glob(f"{s}.*.jsonl")) for r in map(json.loads, f.read_text().splitlines())} for s in ("old", "new"))
    missing = [r["name"] for r in rows if r["name"] not in old or r["name"] not in new]
    errors = [n for n in new if "error" in new[n] or "error" in old.get(n, {})]
    good = [r for r in rows if r["name"] not in missing and r["name"] not in errors]
    red = lambda r: not old[r["name"]]["al"] and bool(new[r["name"]]["al"])
    wide = lambda o: (o["qrs"] or 0) >= 120 and (o["hr"] or 0) >= 100
    hard = [r for r in good if r["set"] == "hard" and wide(old[r["name"]]) and not old[r["name"]]["al"]][:N["hard"]]
    say = lambda r: f"    {r['name']} {r['dx']} {old[r['name']]['al']} -> {new[r['name']]['al']} {new[r['name']].get('label')}"
    ok = not missing and not errors
    print(f"records {len(rows)}, missing {len(missing)}, errors {errors[:10]}")
    danger = [r for r in good if r["set"] == "danger"]
    for what, side in (("without", old), ("with", new)):
        print(f"report, {len(danger)} dangerous, {what} D454: VT/VF named {sum(bool(VT_VF & set(side[r['name']]['codes'])) for r in danger)}, "
              f"any alert {sum(bool(side[r['name']]['al']) for r in danger)}")
    for s in ("chapman", "sph"):
        v = [r for r in good if r["set"] == s]
        hit, limit = [r for r in v if red(r)], len(v) // 1000
        ok &= len(v) >= N[s] and len(hit) <= limit
        print(f"2a {s}: {len(v)} records, new red {len(hit)} (at most {limit})", *map(say, hit), sep="\n")
    hit, limit = [r for r in hard if red(r)], len(hard) // 100
    af = [r for r in hard if AF & set(old[r["name"]]["codes"]) and not VT_VF & set(old[r["name"]]["codes"]) and VT_VF & set(new[r["name"]]["codes"])]
    ok &= len(hard) >= 150 and len(hit) <= limit and len(af) <= 2
    print(f"2b hard: {len(hard)} records, new red {len(hit)} (at most {limit}); AF with a wide QRS named VT/VF {len(af)} (at most 2)",
          *map(say, hit), sep="\n")
    beside = [r for r in good if old[r["name"]]["al"] and VT_VF & (set(new[r["name"]]["codes"]) - set(old[r["name"]]["codes"]))]
    print(f"2c a new name beside an earlier alert: {len(beside)}", *map(say, beside), sep="\n")
    ours = {"ventricular_tachycardia", "ventricular_fibrillation", "wide_complex_tachycardia", "wide_qrs_tachycardia"}
    other = [r["name"] for r in good if (old[r["name"]]["codes"], old[r["name"]]["al"]) != (new[r["name"]]["codes"], new[r["name"]]["al"])
             and not ours & (set(new[r["name"]]["codes"]) - set(old[r["name"]]["codes"]))]
    ok &= not other
    print(f"3 changed where no rule fired: {len(other)} {other[:10]}")
    print("PASSED" if ok else "NOT PASSED")
    return ok


if __name__ == "__main__":
    what, where = sys.argv[1], Path(sys.argv[2])
    if what == "lists":
        lists(where, *sys.argv[3:6])
    elif what == "fetch":
        fetch(where, int(sys.argv[3]) if len(sys.argv) > 3 else 24)
    elif what == "run":
        run(where, sys.argv[3], sys.argv[4])
    else:
        score(where)
