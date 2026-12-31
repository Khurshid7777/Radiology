"""D401: the core on each record's rendered sheet (photo route) and on its signal; one JSON line per record.

    python tools/q_photo_d401/run.py data/ptbxl RECORDS.json WORK_DIR OUT.jsonl
The sheet (as D400) and its digitised signal are cached in WORK_DIR, so a before/after pair (the same command
from two checkouts via PYTHONPATH) reads the very same digitised signal.
"""
import json
import pickle
import sys
from pathlib import Path


def main(root: Path, records: Path, work: Path, out: Path) -> None:
    from cardiolens.contracts.signal import Patient
    from cardiolens.layer1_ingestion.digitize import render_ecg_page
    from cardiolens.layer1_ingestion.ptbxl import load_ptbxl_record
    from cardiolens.layer6_interpret.stub import StubProvider
    from cardiolens.pipeline import run_pipeline
    from cardiolens.telegram.analyze import digitize_photos
    from cardiolens.trial import summary

    work.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["ecg_id"] for x in out.read_text().splitlines()} if out.exists() else set()
    for r in json.load(records.open()):
        if r["ecg_id"] in done:
            continue
        pat = Patient(age_years=float(r["age"]) if r["age"] else None, sex="male" if r["sex"] == "0" else "female")
        sig = load_ptbxl_record(root / r["file"])
        png, pk = work / f"{r['ecg_id']}.png", work / f"{r['ecg_id']}.pkl"
        if not png.exists():
            render_ecg_page(sig, png, px_per_mm=8)
        if not pk.exists():
            pk.write_bytes(pickle.dumps(digitize_photos([png])))
        ph = pickle.loads(pk.read_bytes())
        ph.patient, sig.patient = pat.model_copy(), pat.model_copy()
        row = {"ecg_id": r["ecg_id"], "group": r["group"],
               "photo": summary(run_pipeline(ph, mode="A", provider=StubProvider())),
               "signal": summary(run_pipeline(sig, mode="A", provider=StubProvider()))}
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(r["ecg_id"], flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]))
