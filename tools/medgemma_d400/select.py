"""D400: pick PTB-XL records for the MedGemma comparison. Fold 9 -> prompt tuning (tune), fold 10 -> acceptance (check).

    python tools/medgemma_d400/select.py data/ptbxl > data/ptbxl/d400_records.json

Only records validated by a human (``validated_by_human``). A record goes to each category it carries (any likelihood);
NORM records with no category code are the negatives. Seeded shuffle, first N per category.
"""
import ast
import csv
import json
import random
import sys
from pathlib import Path

CATS = {"AF": {"AFIB", "AFLT"}, "AVB1": {"1AVB"}, "LBBB": {"CLBBB"}, "RBBB": {"CRBBB"}, "LVH": {"LVH"},
        "PACED": {"PACE"}, "MI": {"ASMI", "IMI", "AMI", "ALMI", "ILMI", "LMI", "IPLMI", "IPMI", "PMI"}}
N = {"tune": (3, 6), "check": (25, 40)}          # per category, NORM negatives


def cats_of(scp: dict) -> list[str]:
    return sorted(c for c, codes in CATS.items() if codes & set(scp))


def main(root: Path) -> None:
    rows = list(csv.DictReader((root / "ptbxl_database.csv").open()))
    out = []
    for split, fold in (("tune", "9"), ("check", "10")):
        pool = [r for r in rows if r["strat_fold"] == fold and r["validated_by_human"] == "True"]
        random.Random(400).shuffle(pool)
        n_cat, n_norm = N[split]
        taken, count = {}, {c: 0 for c in CATS}
        for c in CATS:
            for r in pool:
                if count[c] >= n_cat:
                    break
                scp = ast.literal_eval(r["scp_codes"])
                if c in cats_of(scp) and r["ecg_id"] not in taken:
                    taken[r["ecg_id"]] = r
                    for k in cats_of(scp):
                        count[k] += 1
        norm = [r for r in pool if r["ecg_id"] not in taken and not cats_of(ast.literal_eval(r["scp_codes"]))
                and "NORM" in ast.literal_eval(r["scp_codes"])][:n_norm]
        for r in list(taken.values()) + norm:
            scp = ast.literal_eval(r["scp_codes"])
            out.append({"ecg_id": int(r["ecg_id"]), "split": split, "file": r["filename_hr"], "cats": cats_of(scp),
                        "norm": "NORM" in scp, "age": r["age"], "sex": r["sex"]})
        print(split, len(taken) + len(norm), count, file=sys.stderr)
    json.dump(out, sys.stdout, indent=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
