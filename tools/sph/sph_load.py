"""Load an SPH record converted by to_npy.py as the core's signal (12 leads, 500 Hz, mV -> uV; age from metadata)."""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from cardiolens.contracts.signal import Provenance, SignalRepresentation
from cardiolens.layer1_ingestion.parsers import patient_from_wfdb_comments

ROOT = Path(__file__).resolve().parents[2]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500.0


@lru_cache(1)
def _meta() -> dict:
    return {r["ECG_ID"]: r for r in csv.DictReader((ROOT / "data/sph/metadata.csv").open())}


def load_sph(path: Path) -> SignalRepresentation:
    path = Path(path)
    x = np.load(ROOT / "data/sph/npy" / f"{path.stem}.npy").astype(np.float32) * 1000.0
    m = _meta().get(path.stem, {})
    patient = patient_from_wfdb_comments([f"Age: {m.get('Age', '')}", f"Sex: {m.get('Sex', '')}"])
    return SignalRepresentation(signal=x, sampling_rate_hz=FS, lead_names=LEADS, duration_s=x.shape[1] / FS,
                                source="wfdb", patient=patient, provenance=Provenance(digitized=False, confidence=1.0))
