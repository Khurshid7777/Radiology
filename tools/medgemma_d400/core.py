"""D400: the core on the same rendered sheet (the site's photo route) and on the PTB-XL signal; one JSON line per record.

    python tools/medgemma_d400/core.py data/ptbxl PNG_DIR OUT.jsonl
Age and sex from PTB-XL go to both runs, as the trial gives the table's age and sex (D398).
"""
import json
import sys
import time
from pathlib import Path

from cardiolens.trial import summary

CODES = {"AF": {"atrial_fibrillation", "atrial_flutter", "possible_atrial_fibrillation"}, "AVB1": {"first_degree_av_block"},
         "LBBB": {"lbbb"}, "RBBB": {"rbbb"}, "LVH": {"lvh", "lvh_probable"}, "PACED": {"paced_rhythm"},
         "MI": {"pathological_q_waves"}}


def cats(s: dict | None) -> dict | None:
    if s is None:
        return None
    if s["gated"]:                       # the site calls such a photo unreadable: nothing is found
        return {c: False for c in CODES}
    return {c: bool(set(s["codes"]) & k) for c, k in CODES.items()}


def main(root: Path, png: Path, out: Path) -> None:
    from cardiolens.contracts.signal import Patient
    from cardiolens.layer1_ingestion.ptbxl import load_ptbxl_record
    from cardiolens.layer6_interpret.stub import StubProvider
    from cardiolens.pipeline import run_pipeline
    from cardiolens.telegram.analyze import digitize_photos

    done = {json.loads(x)["ecg_id"] for x in out.read_text().splitlines()} if out.exists() else set()
    for r in json.load((root / "d400_records.json").open()):
        if r["ecg_id"] in done:
            continue
        pat = Patient(age_years=float(r["age"]) if r["age"] else None, sex="male" if r["sex"] == "0" else "female")
        row = {"ecg_id": r["ecg_id"], "split": r["split"]}
        t = time.monotonic()
        try:
            sig = digitize_photos([png / f"{r['ecg_id']}.png"])
            sig.patient = pat.model_copy()
            row["photo"] = summary(run_pipeline(sig, mode="A", provider=StubProvider()))
        except Exception as e:           # a refusal is "nothing found" in the comparison
            row["refused"] = f"{type(e).__name__}: {str(e)[:80]}"
        row["sec"] = round(time.monotonic() - t, 1)
        sig = load_ptbxl_record(root / r["file"])
        sig.patient = pat.model_copy()
        row["signal"] = summary(run_pipeline(sig, mode="A", provider=StubProvider()))
        row["photo_cats"], row["signal_cats"] = cats(row.get("photo")), cats(row["signal"])
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(r["ecg_id"], row["sec"], row.get("refused", ""), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
