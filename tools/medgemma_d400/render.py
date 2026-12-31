"""D400: render each selected PTB-XL record as a 3x4 + rhythm II sheet (the same PNG for MedGemma and the core).

    python tools/medgemma_d400/render.py data/ptbxl OUT_DIR
"""
import json
import sys
from pathlib import Path

from cardiolens.layer1_ingestion.digitize import render_ecg_page
from cardiolens.layer1_ingestion.ptbxl import load_ptbxl_record


def main(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for r in json.load((root / "d400_records.json").open()):
        png = out / f"{r['ecg_id']}.png"
        if not png.exists():
            render_ecg_page(load_ptbxl_record(root / r["file"]), png, px_per_mm=8)
    print("ok", len(list(out.glob("*.png"))))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
