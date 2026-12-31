"""D401: fresh PTB-XL records for the photo Q-wave acceptance (fold 10, validated, not in D400).

    python tools/q_photo_d401/select.py data/ptbxl > data/ptbxl/d401_records.json
60 with an old-infarct code (as D400 MI), 60 NORM with no D400 category, 60 others without an infarct code.
"""
import ast
import csv
import json
import random
import sys
from pathlib import Path

MI = {"ASMI", "IMI", "AMI", "ALMI", "ILMI", "LMI", "IPLMI", "IPMI", "PMI"}
D400_CODES = {"AFIB", "AFLT", "1AVB", "CLBBB", "CRBBB", "LVH", "PACE"} | MI


def main(root: Path) -> None:
    seen = {r["ecg_id"] for r in json.load((root / "d400_records.json").open())}
    pool = [r for r in csv.DictReader((root / "ptbxl_database.csv").open())
            if r["strat_fold"] == "10" and r["validated_by_human"] == "True" and int(r["ecg_id"]) not in seen]
    random.Random(401).shuffle(pool)
    groups = {"mi": [], "norm": [], "other": []}
    for r in pool:
        scp = set(ast.literal_eval(r["scp_codes"]))
        g = "mi" if scp & MI else "norm" if "NORM" in scp and not scp & D400_CODES else "other"
        if len(groups[g]) < 60:
            groups[g].append({"ecg_id": int(r["ecg_id"]), "group": g, "file": r["filename_hr"],
                              "scp": sorted(scp), "age": r["age"], "sex": r["sex"]})
    json.dump([x for g in groups.values() for x in g], sys.stdout, indent=0)
    print({g: len(v) for g, v in groups.items()}, file=sys.stderr)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
