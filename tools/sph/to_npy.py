"""SPH .h5 (dataset 'ecg', 12 x N float16 mV, 500 Hz) -> .npy float32, so the project venv needs no h5py.
Run with any Python that has h5py:  python tools/sph/to_npy.py data/sph/records data/sph/npy
"""
import sys
from pathlib import Path

import h5py
import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.h5")):
    out = dst / f"{f.stem}.npy"
    if not out.exists():
        with h5py.File(f) as h:
            np.save(out, np.asarray(h["ecg"][:], np.float32))
